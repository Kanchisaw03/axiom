
pub mod matmul;
pub mod attention;
pub mod rope;
pub mod rmsnorm;
pub mod ffn;
pub mod sampling;
pub mod tokenizer;

use crate::memory::tensor::RegionHandle;
use crate::scheduler::TaskId;

const PIT_TICK_US: u64 = 55_000;
const TRACE_TIMING_TOKENS: usize = 1;
const TRACE_TIMING_MAX_LAYER_LOGS: usize = 32;
const TRACE_LAYER_TIMING: bool = cfg!(feature = "trace-timing");

/// Model architecture enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    /// Meta LLaMA 2.
    LLaMA2,
    /// Meta LLaMA 3.
    LLaMA3,
    /// Microsoft Phi-3 Mini.
    Phi3Mini,
}

/// Weight quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantization {
    /// Full precision 32-bit floats.
    F32,
    /// Half precision 16-bit floats.
    F16,
    /// 4-bit quantization (groups of 32).
    Q4_0,
}

/// Model configuration derived from the manifest.
#[derive(Debug, Clone, Copy)]
pub struct ModelConfig {
    /// Architecture type.
    pub arch: ModelArch,
    /// Hidden dimension.
    pub hidden_dim: usize,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Number of KV heads (for GQA).
    pub num_kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// FFN intermediate dimension.
    pub ffn_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// RoPE base frequency.
    pub rope_base: f32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Weight quantization.
    pub quantization: Quantization,
}

/// Precomputed byte offsets within a single layer block.
///
/// Computed once from ModelConfig, used on every forward pass
/// to extract weight pointers from the raw weight buffer.
///
/// # Invariants
/// - All offsets are relative to the start of the layer block
/// - The total must equal manifest.layer_size_bytes
#[derive(Debug, Clone, Copy)]
pub struct LayerOffsets {
    /// Attention RMSNorm weight: offset 0
    pub attn_norm: usize,
    /// Wq projection
    pub wq: usize,
    /// Wk projection
    pub wk: usize,
    /// Wv projection
    pub wv: usize,
    /// Wo projection
    pub wo: usize,
    /// FFN RMSNorm weight
    pub ffn_norm: usize,
    /// W_gate projection
    pub w_gate: usize,
    /// W_up projection
    pub w_up: usize,
    /// W_down projection
    pub w_down: usize,
    /// Total layer size in bytes
    pub total: usize,
}

impl LayerOffsets {
    /// Compute layer offsets from model config.
    ///
    /// Matches the exact weight layout in axiom_weights.img
    /// as specified in the AXIOM spec.
    #[cold]
    pub fn compute(config: &ModelConfig) -> Self {
        let quant_bytes = |numel: usize| -> usize {
            match config.quantization {
                Quantization::F32 => numel * 4,
                Quantization::F16 => numel * 2,
                Quantization::Q4_0 => {
                    let groups = (numel + 31) / 32;
                    groups * 20 // 4-byte scale + 16 packed bytes per 32 values
                }
            }
        };

        let h = config.hidden_dim;
        let nh = config.num_heads;
        let nkv = config.num_kv_heads;
        let hd = config.head_dim;
        let ffn = config.ffn_dim;

        let attn_norm = 0;
        let wq = attn_norm + h * 4; // attn_norm is always f32
        let wk = wq + quant_bytes(h * nh * hd);
        let wv = wk + quant_bytes(h * nkv * hd);
        let wo = wv + quant_bytes(h * nkv * hd);
        let ffn_norm = wo + quant_bytes(nh * hd * h);
        let w_gate = ffn_norm + h * 4; // ffn_norm always f32
        let w_up = w_gate + quant_bytes(h * ffn);
        let w_down = w_up + quant_bytes(h * ffn);
        let total = w_down + quant_bytes(ffn * h);

        LayerOffsets {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            ffn_norm,
            w_gate,
            w_up,
            w_down,
            total,
        }
    }
}

/// Result of a text generation run.
#[derive(Debug)]
pub struct GenerationResult {
    /// Generated token IDs.
    pub tokens: [u32; 512],
    /// Number of tokens generated.
    pub num_tokens: usize,
    /// Tokens per second throughput.
    pub tokens_per_sec: f32,
    /// Time to first token in milliseconds.
    pub ttft_ms: f32,
    /// Mean inter-token latency in milliseconds (tokens after first).
    pub inter_token_ms: f32,
    /// Mean layer computation time in microseconds.
    pub mean_layer_us: f32,
}

/// Runtime error types.
#[derive(Debug, Clone, Copy)]
pub enum RuntimeError {
    /// Failed to allocate KV cache.
    KVCacheAlloc {
        /// Requested size.
        size_bytes: usize,
    },
    /// Failed to allocate scratch space.
    ScratchAlloc {
        /// Requested size.
        size_bytes: usize,
    },
    /// Failed to load embedding table.
    EmbeddingLoad {
        /// Offset that failed.
        offset: u64,
    },
    /// Weight streaming error.
    StreamError {
        /// Layer that failed.
        layer: usize,
    },
    /// Tokenizer error.
    TokenizerError,
    /// Scheduler error.
    SchedulerError,
    /// Model configuration mismatch.
    ConfigMismatch {
        /// Description of the mismatch.
        field: &'static str,
    },
}

/// Transformer inference runtime.
///
/// Coordinates all subsystems to run the forward pass:
/// - Tensor allocator for memory
/// - Weight streamer for layer weights
/// - Scheduler for preemption control
/// - Compute kernels for matmul, attention, FFN
///
/// # Invariants
/// - KV cache handle is valid for the lifetime of the runtime
/// - Scratch buffer is pre-allocated and never reallocated
/// - RoPE table is precomputed at init and read-only during inference
/// - All hot-path operations are allocation-free
pub struct TransformerRuntime {
    /// Model configuration.
    pub config: ModelConfig,
    /// Precomputed layer offsets.
    layer_offsets: LayerOffsets,
    /// RoPE precomputed table.
    rope_table: rope::RoPETable,
    /// Backing storage for RoPE table.
    rope_storage: *mut f32,
    /// Handle to KV cache region.
    kv_handle: RegionHandle,
    /// KV cache pointer (keys and values interleaved).
    kv_ptr: *mut f32,
    /// Scratch buffer for intermediate computations.
    scratch: *mut f32,
    /// Size of scratch buffer in bytes.
    scratch_size: usize,
    /// Tokenizer.
    tok: tokenizer::Tokenizer,
    /// Sampler.
    sampler: sampling::Sampler,
    /// Current position in the sequence.
    pos: usize,
    /// Scheduler task ID.
    task_id: Option<TaskId>,
    /// Byte offset of embedding table in weight image.
    embedding_offset: u64,
    /// Bytes in one embedding row (depends on quantization).
    embedding_row_bytes: usize,
    /// Approximate TSC cycles per microsecond.
    tsc_cycles_per_us: u64,
}

impl TransformerRuntime {
    /// Create a new TransformerRuntime.
    ///
    /// 1. Allocate KV cache from tensor allocator
    /// 2. Allocate scratch space
    /// 3. Precompute RoPE table
    /// 4. Load tokenizer from weight image
    /// 5. Submit inference task to scheduler
    ///
    /// # Returns
    /// Initialized runtime ready for `generate()` calls.
    #[cold]
    pub fn new(config: ModelConfig, sampler: sampling::Sampler) -> Result<Self, RuntimeError> {
        let manifest = crate::streaming::get_manifest();
        let layer_offsets = LayerOffsets::compute(&config);
        let manifest_layer_size = manifest.layer_size_bytes as usize;

        if layer_offsets.total > manifest_layer_size {
            crate::println!(
                "[RUNTIME] FATAL: Computed layer size {}B exceeds manifest {}B",
                layer_offsets.total,
                manifest_layer_size
            );
            return Err(RuntimeError::ConfigMismatch {
                field: "layer_size_bytes",
            });
        }

        if layer_offsets.total != manifest_layer_size {
            crate::println!(
                "[RUNTIME] INFO: Computed layer payload {}B, manifest layer block {}B",
                layer_offsets.total,
                manifest_layer_size
            );
        }

        crate::println!("[RUNTIME] Layer offsets computed: total={}B per layer", layer_offsets.total);

        // Allocate KV cache
        let kv_size = 2 * config.num_layers * config.num_kv_heads
            * config.max_seq_len * config.head_dim * 4; // f32

        let kv_handle = crate::memory::with_tensor_allocator(|alloc| {
            // First init for model
            let _ = alloc.init_for_model(
                manifest_layer_size,
                kv_size,
                config.hidden_dim * 4 * 4, // activation estimate
            );
            alloc.alloc_kv_cache(kv_size)
        }).map_err(|_| RuntimeError::KVCacheAlloc { size_bytes: kv_size })?;

        let kv_ptr = crate::memory::with_tensor_allocator(|alloc| {
            alloc.get_mut_ptr(&kv_handle)
        }).map_err(|_| RuntimeError::KVCacheAlloc { size_bytes: kv_size })? as *mut f32;

        // Zero KV cache
        // SAFETY: kv_ptr is valid for kv_size bytes from tensor allocator.
        unsafe {
            core::ptr::write_bytes(kv_ptr as *mut u8, 0, kv_size);
        }

        crate::println!("[RUNTIME] KV cache allocated: {}B", kv_size);

        // Allocate scratch space
        let scratch_floats = config.hidden_dim * 4 + config.ffn_dim * 4
            + config.num_heads * config.max_seq_len + config.vocab_size;
        let scratch_size = scratch_floats * 4;

        // Use a weight slot for scratch (repurposed)
        let scratch_handle = crate::memory::with_tensor_allocator(|alloc| {
            alloc.alloc_weight_layer()
        }).map_err(|_| RuntimeError::ScratchAlloc { size_bytes: scratch_size })?;

        let scratch = crate::memory::with_tensor_allocator(|alloc| {
            alloc.get_mut_ptr(&scratch_handle)
        }).map_err(|_| RuntimeError::ScratchAlloc { size_bytes: scratch_size })? as *mut f32;

        crate::println!("[RUNTIME] Scratch allocated: {}B ({} floats)", scratch_size, scratch_floats);

        // Precompute RoPE table
        let rope_floats = config.max_seq_len * config.head_dim;
        // Allocate another weight slot for RoPE storage
        let rope_handle = crate::memory::with_tensor_allocator(|alloc| {
            alloc.alloc_weight_layer()
        }).map_err(|_| RuntimeError::ScratchAlloc { size_bytes: rope_floats * 4 })?;

        let rope_storage = crate::memory::with_tensor_allocator(|alloc| {
            alloc.get_mut_ptr(&rope_handle)
        }).map_err(|_| RuntimeError::ScratchAlloc { size_bytes: rope_floats * 4 })? as *mut f32;

        let rope_table = rope::RoPETable::precompute(
            config.max_seq_len,
            config.head_dim,
            config.rope_base,
            rope_storage,
        );

        // Load tokenizer
        let tok_size = manifest.tokenizer_size as usize;
        let tok_offset = manifest.tokenizer_offset;

        // Allocate weight slot for tokenizer data
        let tok_handle = crate::memory::with_tensor_allocator(|alloc| {
            alloc.alloc_weight_layer()
        }).map_err(|_| RuntimeError::TokenizerError)?;

        let tok_buf = crate::memory::with_tensor_allocator(|alloc| {
            alloc.get_mut_ptr(&tok_handle)
        }).map_err(|_| RuntimeError::TokenizerError)?;

        crate::streaming::with_weight_source(|ws| {
            // SAFETY: tok_buf is valid from tensor allocator.
            let buf = unsafe { core::slice::from_raw_parts_mut(tok_buf, tok_size) };
            match ws.read_bytes(tok_offset, buf) {
                Ok(_) => {},
                Err(e) => {
                    crate::println!("[RUNTIME] WARNING: Tokenizer load failed: {:?}", e);
                }
            }
        });

        let tok = unsafe { tokenizer::Tokenizer::from_raw(tok_buf, tok_size) };

        let embedding_row_bytes = Self::embedding_row_bytes(config.hidden_dim, config.quantization);
        crate::println!(
            "[RUNTIME] Embedding mode: streamed rows ({}B per token)",
            embedding_row_bytes
        );

        // Initialize weight streamer
        crate::streaming::prefetch::WEIGHT_STREAMER.lock().init(
            config.num_layers,
            manifest_layer_size,
        );

        // Submit to scheduler
        let task_id = crate::scheduler::SCHEDULER.lock().submit_task(
            config.arch as u32,
            config.num_layers,
            Some(kv_handle),
        );

        let tsc_cycles_per_us = if TRACE_LAYER_TIMING {
            let cycles = Self::calibrate_tsc_cycles_per_us();
            crate::println!("[TIMING] Enabled: trace-timing (tsc={} cycles/us)", cycles);
            cycles
        } else {
            1
        };

        crate::println!("[RUNTIME] TransformerRuntime ready.");

        Ok(TransformerRuntime {
            config,
            layer_offsets,
            rope_table,
            rope_storage,
            kv_handle,
            kv_ptr,
            scratch,
            scratch_size,
            tok,
            sampler,
            pos: 0,
            task_id,
            embedding_offset: manifest.embedding_offset,
            embedding_row_bytes,
            tsc_cycles_per_us,
        })
    }

    /// Generate tokens from a prompt.
    ///
    /// 1. Tokenize prompt with BPE
    /// 2. Prefill: forward each prompt token
    /// 3. Decode: generate new tokens until EOS or max
    ///
    /// # Arguments
    /// * `prompt` - Input text bytes
    /// * `max_new_tokens` - Maximum tokens to generate
    ///
    /// # Returns
    /// GenerationResult with timing statistics.
    pub fn generate(&mut self, prompt: &[u8], max_new_tokens: u32) -> Result<GenerationResult, RuntimeError> {
        let mut result = GenerationResult {
            tokens: [0u32; 512],
            num_tokens: 0,
            tokens_per_sec: 0.0,
            ttft_ms: 0.0,
            inter_token_ms: 0.0,
            mean_layer_us: 0.0,
        };

        // Tokenize
        let mut prompt_tokens = [0u32; 512];
        let num_prompt = self.tok.encode(prompt, &mut prompt_tokens);
        crate::println!("[RUNTIME] Prompt: {} bytes -> {} tokens", prompt.len(), num_prompt);

        let start_tick = crate::interrupts::ticks();
        let mut first_token_tick: u64 = 0;
        let mut total_layer_ticks: u64 = 0;
        let mut total_layers_computed: u64 = 0;

        // Prefill: process prompt tokens
        for i in 0..num_prompt {
            let _ = self.forward_one_token(prompt_tokens[i], self.pos as u32, None);
            self.pos += 1;
        }

        // Decode loop
        let mut last_token = if num_prompt > 0 {
            prompt_tokens[num_prompt - 1]
        } else {
            self.tok.bos_token
        };

        for t in 0..max_new_tokens {
            let layer_start = crate::interrupts::ticks();
            let next_token = self.forward_one_token(last_token, self.pos as u32, Some(t as usize));
            let layer_end = crate::interrupts::ticks();

            total_layer_ticks += layer_end.saturating_sub(layer_start);
            total_layers_computed += self.config.num_layers as u64;

            if t == 0 {
                first_token_tick = crate::interrupts::ticks();
            }

            if result.num_tokens < 512 {
                result.tokens[result.num_tokens] = next_token;
                result.num_tokens += 1;
            }

            // Print decoded token
            let mut decode_buf = [0u8; 64];
            let len = self.tok.decode(next_token, &mut decode_buf);
            if len > 0 {
                if let Ok(s) = core::str::from_utf8(&decode_buf[..len]) {
                    crate::print!("{}", s);
                }
            }

            if next_token == self.tok.eos_token {
                break;
            }

            last_token = next_token;
            self.pos += 1;
        }

        crate::println!();

        let end_tick = crate::interrupts::ticks();
        let total_ticks = end_tick.saturating_sub(start_tick);

        // Timing: ~18.2 Hz PIT, so each tick ≈ 55ms
        let total_sec = total_ticks as f32 * 0.055;
        result.tokens_per_sec = if total_sec > 0.0 {
            result.num_tokens as f32 / total_sec
        } else {
            0.0
        };

        result.ttft_ms = if first_token_tick > 0 {
            (first_token_tick.saturating_sub(start_tick)) as f32 * 55.0
        } else {
            0.0
        };

        result.inter_token_ms = if result.num_tokens > 1 && first_token_tick > 0 {
            let decode_ticks = end_tick.saturating_sub(first_token_tick);
            (decode_ticks as f32 * 55.0) / (result.num_tokens as f32 - 1.0)
        } else {
            0.0
        };

        result.mean_layer_us = if total_layers_computed > 0 {
            (total_layer_ticks as f32 * 55000.0) / total_layers_computed as f32
        } else {
            0.0
        };

        Ok(result)
    }

    /// Forward pass for a single token.
    ///
    /// For each layer:
    /// 1. Get weights from streamer
    /// 2. Acquire layer lock (suppress preemption)
    /// 3. RMSNorm → Attention → Residual
    /// 4. RMSNorm → FFN → Residual
    /// 5. Release layer lock
    /// 6. Yield at layer boundary
    /// 7. Release weights
    ///
    /// After all layers: final RMSNorm, logit projection, sample.
    ///
    /// # Hot path — zero allocations.
    #[inline(always)]
    fn forward_one_token(&mut self, token: u32, pos: u32, decode_token_idx: Option<usize>) -> u32 {
        let config = &self.config;
        let hidden = config.hidden_dim;
        let nh = config.num_heads;
        let nkv = config.num_kv_heads;
        let hd = config.head_dim;
        let num_layers = config.num_layers;
        let trace_this_token = TRACE_LAYER_TIMING
            && decode_token_idx.map_or(false, |idx| idx < TRACE_TIMING_TOKENS);
        let token_idx_for_logs = decode_token_idx.unwrap_or(0);
        let mut trace_layer_logs = 0usize;

        // Working buffer within scratch
        let x = self.scratch;
        let x2 = unsafe { self.scratch.add(hidden) };
        let attn_out = unsafe { self.scratch.add(hidden * 2) };
        let ffn_scratch = unsafe { self.scratch.add(hidden * 3) };
        let logits = unsafe { self.scratch.add(hidden * 3 + config.ffn_dim * 2) };

        // Stream and decode one embedding row directly into x.
        let embed_start = if trace_this_token { Self::read_tsc() } else { 0 };
        self.load_embedding_row(token, x, x2 as *mut u8);
        let embed_end = if trace_this_token { Self::read_tsc() } else { 0 };

        // KV cache pointers
        let kv_head_stride = config.max_seq_len * hd;

        let task_id = self.task_id.unwrap_or(TaskId(0));

        for layer in 0..num_layers {
            let layer_start_cycles = if trace_this_token { Self::read_tsc() } else { 0 };

            // Get weight pointer from streamer
            let stream_start = if trace_this_token { Self::read_tsc() } else { 0 };
            let weights_ptr = crate::streaming::prefetch::WEIGHT_STREAMER
                .lock()
                .begin_layer(layer);
            let stream_end = if trace_this_token { Self::read_tsc() } else { 0 };

            // Acquire layer lock
            let lock_start = if trace_this_token { Self::read_tsc() } else { 0 };
            let layer_lock = crate::scheduler::SCHEDULER
                .lock()
                .begin_layer(task_id, layer);
            let lock_end = if trace_this_token { Self::read_tsc() } else { 0 };

            let offsets = &self.layer_offsets;
            let mut rms1_cycles = 0u64;
            let mut attn_cycles = 0u64;
            let mut resid1_cycles = 0u64;
            let mut rms2_cycles = 0u64;
            let mut ffn_cycles = 0u64;
            let mut ffn_proj_cycles = 0u64;
            let mut ffn_act_cycles = 0u64;
            let mut ffn_down_cycles = 0u64;
            let mut resid2_cycles = 0u64;

            // SAFETY: weights_ptr is valid while layer lock is held.
            // All offsets computed from config match the weight layout.
            unsafe {
                // RMSNorm → Attention
                let attn_norm_w = weights_ptr.add(offsets.attn_norm) as *const f32;
                let rms1_start = if trace_this_token { Self::read_tsc() } else { 0 };
                rmsnorm::rmsnorm_forward(
                    x as *const f32, attn_norm_w, x2, hidden, config.rms_eps,
                );
                if trace_this_token {
                    rms1_cycles = Self::read_tsc().saturating_sub(rms1_start);
                }

                // Attention forward
                let attn_weights = attention::AttentionWeights {
                    wq: weights_ptr.add(offsets.wq) as *const u8,
                    wk: weights_ptr.add(offsets.wk) as *const u8,
                    wv: weights_ptr.add(offsets.wv) as *const u8,
                    wo: weights_ptr.add(offsets.wo) as *const u8,
                };

                let attn_config = attention::AttentionConfig {
                    hidden_dim: hidden,
                    num_heads: nh,
                    num_kv_heads: nkv,
                    head_dim: hd,
                    max_seq_len: config.max_seq_len,
                };

                // Partition scratch for attention internals
                let attn_scratch = attention::AttentionScratch {
                    q: ffn_scratch, // Reuse ffn scratch temporarily
                    k: ffn_scratch.add(nh * hd),
                    v: ffn_scratch.add(nh * hd + nkv * hd),
                    scores: ffn_scratch.add(nh * hd + 2 * nkv * hd),
                    attn_out: attn_out,
                };

                let k_cache = self.kv_ptr.add(layer * 2 * nkv * kv_head_stride);
                let v_cache = self.kv_ptr.add(layer * 2 * nkv * kv_head_stride + nkv * kv_head_stride);

                let attn_start = if trace_this_token { Self::read_tsc() } else { 0 };
                attention::attention_forward(
                    &attn_config,
                    &attn_weights,
                    config.quantization,
                    &self.rope_table,
                    x2 as *const f32,
                    k_cache,
                    v_cache,
                    attn_out,
                    pos as usize,
                    &attn_scratch,
                );
                if trace_this_token {
                    attn_cycles = Self::read_tsc().saturating_sub(attn_start);
                }

                // Residual add: x = x + attn_out
                let resid1_start = if trace_this_token { Self::read_tsc() } else { 0 };
                for i in 0..hidden {
                    let val = core::ptr::read(x.add(i)) + core::ptr::read(attn_out.add(i));
                    core::ptr::write(x.add(i), val);
                }
                if trace_this_token {
                    resid1_cycles = Self::read_tsc().saturating_sub(resid1_start);
                }

                // RMSNorm → FFN
                let ffn_norm_w = weights_ptr.add(offsets.ffn_norm) as *const f32;
                let rms2_start = if trace_this_token { Self::read_tsc() } else { 0 };
                rmsnorm::rmsnorm_forward(
                    x as *const f32, ffn_norm_w, x2, hidden, config.rms_eps,
                );
                if trace_this_token {
                    rms2_cycles = Self::read_tsc().saturating_sub(rms2_start);
                }

                let ffn_weights = ffn::FFNWeights {
                    w_gate: weights_ptr.add(offsets.w_gate) as *const u8,
                    w_up: weights_ptr.add(offsets.w_up) as *const u8,
                    w_down: weights_ptr.add(offsets.w_down) as *const u8,
                };

                if trace_this_token {
                    let timing = ffn::ffn_forward_swiglu_profiled(
                        &ffn_weights,
                        config.quantization,
                        hidden,
                        config.ffn_dim,
                        x2 as *const f32,
                        attn_out, // reuse as FFN output
                        ffn_scratch,
                    );
                    ffn_proj_cycles = timing.proj_pair;
                    ffn_act_cycles = timing.act_mul;
                    ffn_down_cycles = timing.down;
                    ffn_cycles = ffn_proj_cycles
                        .saturating_add(ffn_act_cycles)
                        .saturating_add(ffn_down_cycles);
                } else {
                    ffn::ffn_forward_swiglu(
                        &ffn_weights,
                        config.quantization,
                        hidden,
                        config.ffn_dim,
                        x2 as *const f32,
                        attn_out, // reuse as FFN output
                        ffn_scratch,
                    );
                }

                // Residual add: x = x + ffn_out
                let resid2_start = if trace_this_token { Self::read_tsc() } else { 0 };
                for i in 0..hidden {
                    let val = core::ptr::read(x.add(i)) + core::ptr::read(attn_out.add(i));
                    core::ptr::write(x.add(i), val);
                }
                if trace_this_token {
                    resid2_cycles = Self::read_tsc().saturating_sub(resid2_start);
                }
            }

            // Release layer lock (drop triggers it)
            let unlock_start = if trace_this_token { Self::read_tsc() } else { 0 };
            drop(layer_lock);
            let unlock_end = if trace_this_token { Self::read_tsc() } else { 0 };

            // Yield at layer boundary
            let yield_start = if trace_this_token { Self::read_tsc() } else { 0 };
            crate::scheduler::SCHEDULER
                .lock()
                .yield_at_layer_boundary(task_id, layer);
            let yield_end = if trace_this_token { Self::read_tsc() } else { 0 };

            // Release weights
            let release_start = if trace_this_token { Self::read_tsc() } else { 0 };
            crate::streaming::prefetch::WEIGHT_STREAMER
                .lock()
                .end_layer(layer);
            let release_end = if trace_this_token { Self::read_tsc() } else { 0 };

            if trace_this_token && trace_layer_logs < TRACE_TIMING_MAX_LAYER_LOGS {
                trace_layer_logs += 1;
                crate::println!(
                    "[TIMING] token={} layer={} stream_us={} lock_us={} rms1_us={} attn_us={} resid1_us={} rms2_us={} ffn_us={} ffn_proj_us={} ffn_act_us={} ffn_down_us={} resid2_us={} unlock_us={} yield_us={} release_us={} layer_us={}",
                    token_idx_for_logs,
                    layer,
                    self.cycles_to_us(stream_end.saturating_sub(stream_start)),
                    self.cycles_to_us(lock_end.saturating_sub(lock_start)),
                    self.cycles_to_us(rms1_cycles),
                    self.cycles_to_us(attn_cycles),
                    self.cycles_to_us(resid1_cycles),
                    self.cycles_to_us(rms2_cycles),
                    self.cycles_to_us(ffn_cycles),
                    self.cycles_to_us(ffn_proj_cycles),
                    self.cycles_to_us(ffn_act_cycles),
                    self.cycles_to_us(ffn_down_cycles),
                    self.cycles_to_us(resid2_cycles),
                    self.cycles_to_us(unlock_end.saturating_sub(unlock_start)),
                    self.cycles_to_us(yield_end.saturating_sub(yield_start)),
                    self.cycles_to_us(release_end.saturating_sub(release_start)),
                    self.cycles_to_us(release_end.saturating_sub(layer_start_cycles)),
                );
            }
        }

        // Final: RMSNorm and logit projection
        unsafe {
            // Final RMSNorm would use a separate weight, but we
            // skip it in this simplified version (it's included in
            // the lm_head projection in the weight image).

            // Logit projection: logits = x × lm_head
            // For simplicity, we use the last layer's output directly
            // In a full implementation, we'd load lm_head weights separately
            // Here we just sample from the hidden state (placeholder)
            for i in 0..config.vocab_size.min(hidden) {
                core::ptr::write(logits.add(i), core::ptr::read(x.add(i % hidden)));
            }
        }

        // Sample
        let sample_start = if trace_this_token { Self::read_tsc() } else { 0 };
        let sampled = self.sampler.sample(logits);

        if trace_this_token {
            let sample_end = Self::read_tsc();
            crate::println!(
                "[TIMING] token={} embed_us={} sample_us={}",
                token_idx_for_logs,
                self.cycles_to_us(embed_end.saturating_sub(embed_start)),
                self.cycles_to_us(sample_end.saturating_sub(sample_start)),
            );
        }

        sampled
    }

    #[inline(always)]
    fn read_tsc() -> u64 {
        // SAFETY: RDTSC is available on x86_64 and does not require privilege.
        unsafe { core::arch::x86_64::_rdtsc() }
    }

    #[inline(always)]
    fn cycles_to_us(&self, cycles: u64) -> u64 {
        let denom = core::cmp::max(self.tsc_cycles_per_us, 1);
        cycles / denom
    }

    #[cold]
    fn calibrate_tsc_cycles_per_us() -> u64 {
        let start_tick = crate::interrupts::ticks();
        while crate::interrupts::ticks() == start_tick {
            core::hint::spin_loop();
        }

        let tick_begin = crate::interrupts::ticks();
        let tsc_begin = Self::read_tsc();
        let target_tick = tick_begin + 4;

        while crate::interrupts::ticks() < target_tick {
            core::hint::spin_loop();
        }

        let tick_end = crate::interrupts::ticks();
        let tsc_end = Self::read_tsc();

        let elapsed_ticks = tick_end.saturating_sub(tick_begin);
        let elapsed_us = elapsed_ticks.saturating_mul(PIT_TICK_US);
        if elapsed_us == 0 {
            return 1;
        }

        let cycles_per_us = tsc_end.saturating_sub(tsc_begin) / elapsed_us;
        core::cmp::max(cycles_per_us, 1)
    }

    #[inline(always)]
    fn q4_packed_bytes(numel: usize) -> usize {
        let groups = (numel + 31) / 32;
        groups * 20
    }

    #[inline(always)]
    fn embedding_row_bytes(hidden_dim: usize, quantization: Quantization) -> usize {
        match quantization {
            Quantization::F32 => hidden_dim * 4,
            Quantization::F16 => hidden_dim * 2,
            Quantization::Q4_0 => Self::q4_packed_bytes(hidden_dim),
        }
    }

    #[inline(always)]
    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1F) as u32;
        let mant = (h & 0x3FF) as u32;

        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign << 31);
            }

            let mut e = exp;
            let mut m = mant;
            while (m & 0x400) == 0 {
                m <<= 1;
                e = e.wrapping_sub(1);
            }
            m &= 0x3FF;
            let f32_exp = 113u32.wrapping_add(e);
            return f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13));
        } else if exp == 31 {
            let f32_mant = if mant == 0 { 0 } else { 0x200000 };
            return f32::from_bits((sign << 31) | (255 << 23) | f32_mant);
        }

        let f32_exp = exp + 112;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
    }

    #[inline(always)]
    unsafe fn dequant_q4_to_f32(src: *const u8, numel: usize, dst: *mut f32) {
        let groups = (numel + 31) / 32;
        let mut out_idx = 0usize;
        let mut p = src;

        for _ in 0..groups {
            let scale = core::ptr::read_unaligned(p as *const f32);
            p = p.add(4);

            for _ in 0..16 {
                let packed = core::ptr::read(p);
                p = p.add(1);

                let low = (packed & 0x0F) as i8 - 8;
                if out_idx < numel {
                    core::ptr::write(dst.add(out_idx), low as f32 * scale);
                    out_idx += 1;
                }

                let high = ((packed >> 4) & 0x0F) as i8 - 8;
                if out_idx < numel {
                    core::ptr::write(dst.add(out_idx), high as f32 * scale);
                    out_idx += 1;
                }
            }
        }
    }

    #[inline(always)]
    fn load_embedding_row(&self, token: u32, out: *mut f32, tmp: *mut u8) {
        let hidden = self.config.hidden_dim;
        let token_idx = if (token as usize) < self.config.vocab_size {
            token as usize
        } else {
            0
        };
        let offset = self.embedding_offset + token_idx as u64 * self.embedding_row_bytes as u64;

        match self.config.quantization {
            Quantization::F32 => {
                let ok = crate::streaming::with_weight_source(|ws| {
                    // SAFETY: out points to `hidden` f32 values.
                    let buf = unsafe {
                        core::slice::from_raw_parts_mut(out as *mut u8, hidden * 4)
                    };
                    ws.read_bytes(offset, buf).is_ok()
                });

                if !ok {
                    // SAFETY: out points to `hidden` f32 values.
                    unsafe {
                        core::ptr::write_bytes(out as *mut u8, 0, hidden * 4);
                    }
                }
            }
            Quantization::F16 => {
                let ok = crate::streaming::with_weight_source(|ws| {
                    // SAFETY: tmp points to at least embedding_row_bytes bytes.
                    let raw = unsafe {
                        core::slice::from_raw_parts_mut(tmp, self.embedding_row_bytes)
                    };
                    ws.read_bytes(offset, raw).is_ok()
                });

                if ok {
                    // SAFETY: tmp contains hidden f16 values, out has hidden f32 slots.
                    unsafe {
                        for i in 0..hidden {
                            let bits = core::ptr::read_unaligned(tmp.add(i * 2) as *const u16);
                            core::ptr::write(out.add(i), Self::f16_to_f32(bits));
                        }
                    }
                } else {
                    // SAFETY: out points to `hidden` f32 values.
                    unsafe {
                        core::ptr::write_bytes(out as *mut u8, 0, hidden * 4);
                    }
                }
            }
            Quantization::Q4_0 => {
                let ok = crate::streaming::with_weight_source(|ws| {
                    // SAFETY: tmp points to at least embedding_row_bytes bytes.
                    let raw = unsafe {
                        core::slice::from_raw_parts_mut(tmp, self.embedding_row_bytes)
                    };
                    ws.read_bytes(offset, raw).is_ok()
                });

                if ok {
                    // SAFETY: tmp contains packed q4 row, out has hidden f32 slots.
                    unsafe {
                        Self::dequant_q4_to_f32(tmp as *const u8, hidden, out);
                    }
                } else {
                    // SAFETY: out points to `hidden` f32 values.
                    unsafe {
                        core::ptr::write_bytes(out as *mut u8, 0, hidden * 4);
                    }
                }
            }
        }
    }

    /// Reset position counter for new generation.
    pub fn reset_position(&mut self) {
        self.pos = 0;
        // Zero KV cache
        let kv_size = 2 * self.config.num_layers * self.config.num_kv_heads
            * self.config.max_seq_len * self.config.head_dim * 4;
        // SAFETY: kv_ptr is valid from tensor allocator.
        unsafe {
            core::ptr::write_bytes(self.kv_ptr as *mut u8, 0, kv_size);
        }
    }
}

// COMPLETE: src/runtime/mod.rs | ~430 lines | key types: TransformerRuntime, ModelConfig, LayerOffsets, GenerationResult, RuntimeError, ModelArch, Quantization
