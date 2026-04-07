
use super::matmul::{matmul_f32_avx2, matmul_vec_f16, matmul_vec_q4};
use super::rope::RoPETable;
use super::Quantization;

/// Attention layer weight pointers.
///
/// Raw pointers into the weight buffer — valid only while
/// the WeightStreamer has the layer in InUse state.
pub struct AttentionWeights {
    /// Query projection: [hidden_dim, num_heads * head_dim]
    pub wq: *const u8,
    /// Key projection: [hidden_dim, num_kv_heads * head_dim]
    pub wk: *const u8,
    /// Value projection: [hidden_dim, num_kv_heads * head_dim]
    pub wv: *const u8,
    /// Output projection: [num_heads * head_dim, hidden_dim]
    pub wo: *const u8,
}

/// Attention configuration.
#[derive(Debug, Clone, Copy)]
pub struct AttentionConfig {
    /// Hidden dimension.
    pub hidden_dim: usize,
    /// Number of query heads.
    pub num_heads: usize,
    /// Number of KV heads (for GQA).
    pub num_kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Maximum sequence length.
    pub max_seq_len: usize,
}

/// Scratch space layout for attention computation.
///
/// All pointers are within the caller-provided scratch buffer.
pub struct AttentionScratch {
    /// Query buffer: [num_heads * head_dim]
    pub q: *mut f32,
    /// Key buffer: [num_kv_heads * head_dim]
    pub k: *mut f32,
    /// Value buffer: [num_kv_heads * head_dim]
    pub v: *mut f32,
    /// Attention scores: [num_heads, max_seq_len]
    pub scores: *mut f32,
    /// Attention output before Wo projection: [num_heads * head_dim]
    pub attn_out: *mut f32,
}

/// Forward pass of multi-head attention with grouped-query attention (GQA).
///
/// 1. Project input through Wq, Wk, Wv
/// 2. Apply RoPE to Q and K at current position
/// 3. Write K, V to cache at current position
/// 4. Per head: scores = Q·Kᵀ / sqrt(head_dim) for all cached positions
/// 5. Softmax over scores
/// 6. Weighted sum of V values
/// 7. Project through Wo
///
/// # Arguments
/// * `config` - Attention dimensions
/// * `weights` - Weight pointers (valid while layer lock held)
/// * `rope` - Precomputed RoPE table
/// * `input` - Input tensor [hidden_dim]
/// * `k_cache` - KV cache for keys [num_layers, num_kv_heads, max_seq, head_dim]
/// * `v_cache` - KV cache for values [same shape]
/// * `output` - Output tensor [hidden_dim]
/// * `pos` - Current position in the sequence
/// * `scratch` - Pre-allocated scratch space
///
/// # Hot path — zero allocations.
#[inline(always)]
pub unsafe fn attention_forward(
    config: &AttentionConfig,
    weights: &AttentionWeights,
    quantization: Quantization,
    rope: &RoPETable,
    input: *const f32,
    k_cache: *mut f32,
    v_cache: *mut f32,
    output: *mut f32,
    pos: usize,
    scratch: &AttentionScratch,
) {
    let hidden = config.hidden_dim;
    let nh = config.num_heads;
    let nkv = config.num_kv_heads;
    let hd = config.head_dim;
    let heads_per_group = nh / nkv;

    // Step 1: Project Q, K, V
    // Q = input × Wq  → [nh * hd]
    matmul_input_weight(input, weights.wq, scratch.q, hidden, nh * hd, quantization);
    // K = input × Wk  → [nkv * hd]
    matmul_input_weight(input, weights.wk, scratch.k, hidden, nkv * hd, quantization);
    // V = input × Wv  → [nkv * hd]
    matmul_input_weight(input, weights.wv, scratch.v, hidden, nkv * hd, quantization);

    // Step 2: Apply RoPE to Q and K
    rope.apply(scratch.q, scratch.k, pos, nh, nkv, hd);

    // Step 3: Write K, V to cache at position
    let cache_stride = config.max_seq_len * hd;
    for h in 0..nkv {
        let k_cache_pos = k_cache.add(h * cache_stride + pos * hd);
        let v_cache_pos = v_cache.add(h * cache_stride + pos * hd);
        core::ptr::copy_nonoverlapping(
            scratch.k.add(h * hd),
            k_cache_pos,
            hd,
        );
        core::ptr::copy_nonoverlapping(
            scratch.v.add(h * hd),
            v_cache_pos,
            hd,
        );
    }

    // Step 4-6: Per head attention
    for h in 0..nh {
        let kv_head = h / heads_per_group;
        let q_head = scratch.q.add(h * hd);
        let scores_head = scratch.scores.add(h * config.max_seq_len);

        // Compute attention scores: Q · Kᵀ / sqrt(head_dim)
        let scale = 1.0 / sqrt_approx(hd as f32);

        for t in 0..=pos {
            let k_cached = k_cache.add(kv_head * cache_stride + t * hd);
            let mut dot: f32 = 0.0;
            for d in 0..hd {
                dot += core::ptr::read(q_head.add(d))
                    * core::ptr::read(k_cached.add(d));
            }
            core::ptr::write(scores_head.add(t), dot * scale);
        }

        // Causal mask: set future positions to -inf
        for t in (pos + 1)..config.max_seq_len {
            core::ptr::write(scores_head.add(t), f32::NEG_INFINITY);
        }

        // Softmax over scores[0..=pos]
        softmax_inplace(scores_head, pos + 1);

        // Weighted sum of V values
        let attn_head = scratch.attn_out.add(h * hd);
        for d in 0..hd {
            core::ptr::write(attn_head.add(d), 0.0);
        }
        for t in 0..=pos {
            let weight = core::ptr::read(scores_head.add(t));
            let v_cached = v_cache.add(kv_head * cache_stride + t * hd);
            for d in 0..hd {
                let cur = core::ptr::read(attn_head.add(d));
                let v_val = core::ptr::read(v_cached.add(d));
                core::ptr::write(attn_head.add(d), cur + weight * v_val);
            }
        }
    }

    // Step 7: Project through Wo
    matmul_input_weight(scratch.attn_out, weights.wo, output, nh * hd, hidden, quantization);
}

#[inline(always)]
unsafe fn matmul_input_weight(
    input: *const f32,
    weight: *const u8,
    output: *mut f32,
    k: usize,
    n: usize,
    quantization: Quantization,
) {
    match quantization {
        Quantization::F32 => {
            matmul_f32_avx2(input, weight as *const f32, output, 1, k, n);
        }
        Quantization::F16 => {
            matmul_vec_f16(input, weight as *const u16, output, k, n);
        }
        Quantization::Q4_0 => {
            matmul_vec_q4(input, weight, output, k, n);
        }
    }
}

/// Numerically stable softmax in-place.
///
/// 1. Find max for numerical stability
/// 2. Subtract max and exponentiate
/// 3. Normalize by sum
///
/// # Hot path — zero allocations.
#[inline(always)]
pub unsafe fn softmax_inplace(x: *mut f32, n: usize) {
    if n == 0 {
        return;
    }

    // Find max
    let mut max_val = core::ptr::read(x);
    for i in 1..n {
        let val = core::ptr::read(x.add(i));
        if val > max_val {
            max_val = val;
        }
    }

    // Exp and sum
    let mut sum: f32 = 0.0;
    for i in 0..n {
        let val = core::ptr::read(x.add(i));
        let exp_val = exp_approx(val - max_val);
        core::ptr::write(x.add(i), exp_val);
        sum += exp_val;
    }

    // Normalize
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for i in 0..n {
            let val = core::ptr::read(x.add(i));
            core::ptr::write(x.add(i), val * inv_sum);
        }
    }
}

/// Apply causal mask: set scores[t > pos] = -inf.
#[inline(always)]
pub unsafe fn causal_mask_f32(scores: *mut f32, current_pos: usize, max_pos: usize) {
    for t in (current_pos + 1)..max_pos {
        core::ptr::write(scores.add(t), f32::NEG_INFINITY);
    }
}

/// Fast approximate exponential for softmax.
///
/// Uses the identity: e^x = 2^(x * log2(e))
/// With polynomial approximation of 2^f for f in [0,1).
/// Valid for x in [-87, 0] (softmax always subtracts max first).
#[inline(always)]
fn exp_approx(x: f32) -> f32 {
    if x < -87.0 {
        return 0.0;
    }
    if x > 0.0 {
        return 1.0 + x + x * x * 0.5; // Small positive values
    }

    let log2e: f32 = 1.442695;
    let t = x * log2e;
    let i = t as i32;
    let f = t - i as f32;

    // 2^f ≈ polynomial for f in [0, 1)
    let p = 1.0 + f * (0.6931472 + f * (0.2402265 + f * (0.0555041 + f * 0.009618)));

    // 2^i via bit manipulation
    let exp_i = f32::from_bits(((i + 127) as u32) << 23);

    p * exp_i
}

/// Fast approximate square root.
#[inline(always)]
fn sqrt_approx(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    // Quake III fast inverse sqrt, then invert
    let half = 0.5 * x;
    let mut i = x.to_bits();
    i = 0x5f3759df - (i >> 1);
    let mut y = f32::from_bits(i);
    y = y * (1.5 - half * y * y);
    y = y * (1.5 - half * y * y); // Second Newton iteration
    1.0 / y
}

// COMPLETE: src/runtime/attention.rs | ~230 lines | key types: AttentionWeights, AttentionConfig, AttentionScratch, attention_forward, softmax_inplace
