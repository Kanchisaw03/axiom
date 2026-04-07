
use lazy_static::lazy_static;
use spin::Mutex;

use crate::memory::tensor::{RegionHandle, RegionKind};

/// State of a stream buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferState {
    /// Buffer is free and available.
    Free,
    /// Buffer is being loaded via DMA.
    Loading {
        /// Async read handle for polling.
        handle: super::AsyncReadHandle,
    },
    /// Buffer has valid weights loaded.
    Ready {
        /// Which layer's weights are in this buffer.
        layer: usize,
    },
    /// Buffer is currently being read by the compute kernel.
    InUse {
        /// Which layer's weights are being computed.
        layer: usize,
    },
}

/// A single stream buffer backed by the tensor allocator's weight pool.
pub struct StreamBuffer {
    /// Handle to the weight pool region.
    pub region_handle: RegionHandle,
    /// Virtual pointer to the buffer's memory.
    pub virt_ptr: *mut u8,
    /// Physical address (for DMA).
    pub phys_addr: u64,
    /// Which layer is stored.
    pub layer_idx: Option<usize>,
    /// Current state.
    pub state: BufferState,
}

/// Streaming statistics.
#[derive(Debug, Clone, Copy)]
pub struct StreamerStats {
    /// Number of times the next buffer was already ready.
    pub hits: u64,
    /// Number of times we had to wait for the next buffer.
    pub stalls: u64,
    /// Hit efficiency (hits / (hits + stalls)).
    pub efficiency: f32,
}

/// Double-buffered weight streamer.
///
/// CORE INNOVATION #3: While layer N's weights are being computed
/// from buffer A, layer N+1's weights are DMA-loading into buffer B.
/// By the time compute finishes layer N, layer N+1 is already resident.
///
/// # Invariants
/// - Exactly 2 buffers (active + background)
/// - Active buffer is in InUse state during computation
/// - Background buffer is Loading or Ready
/// - Prefetch of next layer starts as soon as current layer begins
pub struct WeightStreamer {
    /// Buffer A.
    buffer_a: StreamBuffer,
    /// Buffer B.
    buffer_b: StreamBuffer,
    /// Which buffer (0=A, 1=B) is the active (computing) buffer.
    active_idx: usize,
    /// Total number of layers in the model.
    total_layers: usize,
    /// Size of each layer in bytes.
    layer_size: usize,
    /// Number of cache hits (buffer was ready).
    hits: u64,
    /// Number of stalls (had to wait for buffer).
    stalls: u64,
    /// Whether the streamer has been initialized.
    initialized: bool,
}

// SAFETY: WeightStreamer is globally shared only through spin::Mutex.
// Internal raw pointers reference tensor allocator buffers and access is lock-serialized.
unsafe impl Send for WeightStreamer {}

lazy_static! {
    /// Global weight streamer instance.
    pub static ref WEIGHT_STREAMER: Mutex<WeightStreamer> = {
        Mutex::new(WeightStreamer::new_uninit())
    };
}

impl WeightStreamer {
    /// Create an uninitialized streamer.
    fn new_uninit() -> Self {
        WeightStreamer {
            buffer_a: StreamBuffer {
                region_handle: RegionHandle { index: 0, generation: 0, kind: RegionKind::Weight },
                virt_ptr: core::ptr::null_mut(),
                phys_addr: 0,
                layer_idx: None,
                state: BufferState::Free,
            },
            buffer_b: StreamBuffer {
                region_handle: RegionHandle { index: 0, generation: 0, kind: RegionKind::Weight },
                virt_ptr: core::ptr::null_mut(),
                phys_addr: 0,
                layer_idx: None,
                state: BufferState::Free,
            },
            active_idx: 0,
            total_layers: 0,
            layer_size: 0,
            hits: 0,
            stalls: 0,
            initialized: false,
        }
    }

    /// Initialize the streamer with model parameters.
    ///
    /// Allocates 2 weight regions from the tensor allocator and
    /// kicks off prefetch of layer 0.
    ///
    /// # Arguments
    /// * `total_layers` - Number of layers in the model
    /// * `layer_size` - Size of each layer block in bytes
    #[cold]
    pub fn init(&mut self, total_layers: usize, layer_size: usize) {
        self.total_layers = total_layers;
        self.layer_size = layer_size;

        // Allocate 2 weight slots from tensor allocator
        crate::memory::with_tensor_allocator(|alloc| {
            match alloc.alloc_weight_layer() {
                Ok(handle) => {
                    match alloc.get_mut_ptr(&handle) {
                        Ok(ptr) => {
                            self.buffer_a.region_handle = handle;
                            self.buffer_a.virt_ptr = ptr;
                            self.buffer_a.state = BufferState::Free;
                        }
                        Err(e) => {
                            crate::println!("[PREFETCH] FATAL: Cannot get ptr for buffer A: {:?}", e);
                        }
                    }
                }
                Err(e) => {
                    crate::println!("[PREFETCH] FATAL: Cannot alloc buffer A: {:?}", e);
                }
            }

            match alloc.alloc_weight_layer() {
                Ok(handle) => {
                    match alloc.get_mut_ptr(&handle) {
                        Ok(ptr) => {
                            self.buffer_b.region_handle = handle;
                            self.buffer_b.virt_ptr = ptr;
                            self.buffer_b.state = BufferState::Free;
                        }
                        Err(e) => {
                            crate::println!("[PREFETCH] FATAL: Cannot get ptr for buffer B: {:?}", e);
                        }
                    }
                }
                Err(e) => {
                    crate::println!("[PREFETCH] FATAL: Cannot alloc buffer B: {:?}", e);
                }
            }
        });

        self.initialized = true;
        self.active_idx = 0;

        // Warm start: ensure layer 0 is resident before first token, then
        // kick layer 1 so decode starts with both pipeline stages primed.
        self.prefetch_layer_into(0, self.active_idx);
        self.wait_until_layer_ready(self.active_idx, 0);

        if total_layers > 1 {
            let background = 1 - self.active_idx;
            self.prefetch_layer_into(1, background);
            self.poll_background_buffer(background);
        }

        crate::println!("[PREFETCH] Initialized: {} layers, {}B each, 2 buffers",
            total_layers, layer_size);
    }

    /// Begin computation of a layer's weights.
    ///
    /// Returns a pointer to the weight data. If the background buffer
    /// isn't ready yet, spins until it is (recording a stall).
    ///
    /// After returning, kicks off prefetch of the next layer into
    /// the background buffer.
    ///
    /// # Arguments
    /// * `layer_idx` - Which layer to begin
    ///
    /// # Returns
    /// Raw pointer to the layer's weight data (read-only during computation).
    ///
    /// # Hot path — zero allocations.
    #[inline(always)]
    pub fn begin_layer(&mut self, layer_idx: usize) -> *const u8 {
        if !self.initialized {
            crate::println!("[PREFETCH] FATAL: Not initialized");
            loop { x86_64::instructions::hlt(); }
        }

        let active = self.active_idx;
        let background = 1 - active;

        // Check if the correct layer is already in the active buffer and ready
        let active_state = self.get_buffer(active).state;
        let active_ptr = self.get_buffer(active).virt_ptr as *const u8;
        match active_state {
            BufferState::Ready { layer } if layer == layer_idx => {
                // Perfect hit — active buffer has what we need
                self.hits += 1;
            let ptr = active_ptr;
                self.get_buffer_mut(active).state = BufferState::InUse { layer: layer_idx };

                // Prefetch next layer into background
                let next_layer = layer_idx + 1;
                if next_layer < self.total_layers {
                    self.prefetch_layer_into(next_layer, background);
                }

                return ptr;
            }
            _ => {}
        }

        // Check background buffer
        let bg_state = self.get_buffer(background).state;
        let bg_ptr = self.get_buffer(background).virt_ptr as *const u8;
        match bg_state {
            BufferState::Ready { layer } if layer == layer_idx => {
                // Swap buffers
                self.active_idx = background;
                self.hits += 1;
            let ptr = bg_ptr;
                self.get_buffer_mut(background).state = BufferState::InUse { layer: layer_idx };

                // Prefetch next layer into the now-background buffer (old active)
                let next_layer = layer_idx + 1;
                if next_layer < self.total_layers {
                    self.prefetch_layer_into(next_layer, active);
                }

                return ptr;
            }
            BufferState::Loading { handle: _ } => {
                // Wait for loading to complete
                let mut spin = 0u64;
                let mut had_to_wait = false;
                loop {
                    self.poll_background_buffer(background);
                    if let BufferState::Ready { layer } = self.get_buffer(background).state {
                        if layer == layer_idx {
                            break;
                        }
                    }
                    had_to_wait = true;
                    spin += 1;
                    if spin > 100_000_000 {
                        crate::println!("[PREFETCH] WARNING: Stall >100M spins for layer {}", layer_idx);
                        break;
                    }
                    core::hint::spin_loop();
                }

                if had_to_wait {
                    self.stalls += 1;
                } else {
                    self.hits += 1;
                }

                self.active_idx = background;
                let ptr = self.get_buffer(background).virt_ptr as *const u8;
                self.get_buffer_mut(background).state = BufferState::InUse { layer: layer_idx };

                let next_layer = layer_idx + 1;
                if next_layer < self.total_layers {
                    self.prefetch_layer_into(next_layer, active);
                }

                return ptr;
            }
            _ => {
                // Neither buffer has the right layer — load synchronously
                self.stalls += 1;
                self.load_layer_sync(layer_idx, active);
                let ptr = self.get_buffer(active).virt_ptr as *const u8;
                self.get_buffer_mut(active).state = BufferState::InUse { layer: layer_idx };

                let next_layer = layer_idx + 1;
                if next_layer < self.total_layers {
                    self.prefetch_layer_into(next_layer, background);
                }

                return ptr;
            }
        }
    }

    /// End computation of a layer.
    ///
    /// Marks the active buffer as Free.
    ///
    /// # Hot path — zero allocations.
    #[inline(always)]
    pub fn end_layer(&mut self, _layer_idx: usize) {
        let active = self.active_idx;
        self.get_buffer_mut(active).state = BufferState::Free;
        self.get_buffer_mut(active).layer_idx = None;
    }

    /// Prefetch a layer into a specific buffer.
    fn prefetch_layer_into(&mut self, layer_idx: usize, buf_idx: usize) {
        if layer_idx >= self.total_layers {
            return;
        }

        let offset = super::layer_byte_offset(layer_idx);
        let size = self.layer_size;
        let ptr = self.get_buffer(buf_idx).virt_ptr;

        if ptr.is_null() {
            return;
        }

        // SAFETY: ptr is a valid buffer from the tensor allocator.
        // size is within the buffer's bounds (weight slot size).
        let buf = unsafe {
            core::slice::from_raw_parts_mut(ptr, size)
        };

        // Read asynchronously (currently falls back to sync)
        super::with_weight_source(|ws| {
            match ws.read_async(offset, buf) {
                Ok(handle) => {
                    self.get_buffer_mut(buf_idx).state = BufferState::Loading { handle };
                    self.get_buffer_mut(buf_idx).layer_idx = Some(layer_idx);
                }
                Err(e) => {
                    crate::println!("[PREFETCH] WARNING: Prefetch layer {} failed: {:?}", layer_idx, e);
                    self.get_buffer_mut(buf_idx).state = BufferState::Free;
                }
            }
        });
    }

    fn wait_until_layer_ready(&mut self, buf_idx: usize, layer_idx: usize) {
        let mut spin = 0u64;
        loop {
            match self.get_buffer(buf_idx).state {
                BufferState::Ready { layer } if layer == layer_idx => {
                    return;
                }
                BufferState::Loading { .. } => {
                    self.poll_background_buffer(buf_idx);
                }
                _ => {
                    self.load_layer_sync(layer_idx, buf_idx);
                    return;
                }
            }

            spin += 1;
            if spin > 100_000_000 {
                crate::println!(
                    "[PREFETCH] WARNING: Warmup timeout for layer {}, forcing sync load",
                    layer_idx
                );
                self.load_layer_sync(layer_idx, buf_idx);
                return;
            }
            core::hint::spin_loop();
        }
    }

    /// Load a layer synchronously into a buffer.
    fn load_layer_sync(&mut self, layer_idx: usize, buf_idx: usize) {
        let offset = super::layer_byte_offset(layer_idx);
        let size = self.layer_size;
        let ptr = self.get_buffer(buf_idx).virt_ptr;

        if ptr.is_null() {
            return;
        }

        // SAFETY: Same as prefetch_layer_into.
        let buf = unsafe {
            core::slice::from_raw_parts_mut(ptr, size)
        };

        super::with_weight_source(|ws| {
            match ws.read_bytes(offset, buf) {
                Ok(_) => {
                    self.get_buffer_mut(buf_idx).state = BufferState::Ready { layer: layer_idx };
                    self.get_buffer_mut(buf_idx).layer_idx = Some(layer_idx);
                }
                Err(e) => {
                    crate::println!("[PREFETCH] WARNING: Sync load layer {} failed: {:?}", layer_idx, e);
                }
            }
        });
    }

    /// Poll the background buffer for completion.
    fn poll_background_buffer(&mut self, buf_idx: usize) {
        if let BufferState::Loading { handle } = self.get_buffer(buf_idx).state {
            let layer = self.get_buffer(buf_idx).layer_idx;
            super::with_weight_source(|ws| {
                match ws.poll_completion(handle) {
                    super::ReadStatus::Complete { .. } => {
                        if let Some(l) = layer {
                            self.get_buffer_mut(buf_idx).state = BufferState::Ready { layer: l };
                        }
                    }
                    super::ReadStatus::Failed { error_code } => {
                        crate::println!("[PREFETCH] Async read failed: error={}", error_code);
                        self.get_buffer_mut(buf_idx).state = BufferState::Free;
                    }
                    super::ReadStatus::Pending => {
                        // Still loading
                    }
                }
            });
        }
    }

    /// Get an immutable reference to a buffer.
    #[inline(always)]
    fn get_buffer(&self, idx: usize) -> &StreamBuffer {
        if idx == 0 { &self.buffer_a } else { &self.buffer_b }
    }

    /// Get a mutable reference to a buffer.
    #[inline(always)]
    fn get_buffer_mut(&mut self, idx: usize) -> &mut StreamBuffer {
        if idx == 0 { &mut self.buffer_a } else { &mut self.buffer_b }
    }

    /// Get streaming statistics.
    pub fn stats(&self) -> StreamerStats {
        let total = self.hits + self.stalls;
        StreamerStats {
            hits: self.hits,
            stalls: self.stalls,
            efficiency: if total > 0 {
                self.hits as f32 / total as f32
            } else {
                1.0
            },
        }
    }
}

// COMPLETE: src/streaming/prefetch.rs | ~320 lines | key types: WeightStreamer, StreamBuffer, BufferState, StreamerStats
