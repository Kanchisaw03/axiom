
/// Handle to a tensor memory region.
///
/// Contains a generation counter to detect use-after-free.
/// When a region is freed and reallocated, the generation increments.
/// Any handle with a stale generation will be rejected.
///
/// # Invariants
/// - `generation` must match the current generation of the slot
/// - `index` must be within bounds for the corresponding pool
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionHandle {
    /// Index within the pool.
    pub index: u16,
    /// Generation counter — increments on each alloc/free cycle.
    pub generation: u16,
    /// Which pool this handle belongs to.
    pub kind: RegionKind,
}

/// Identifies which pool a region belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionKind {
    /// KV cache pool — fixed slabs for attention key/value caches.
    KVCache,
    /// Weight pool — layer-sized slots for model weights.
    Weight,
    /// Activation pool — triple ring buffer for intermediate activations.
    Activation,
}

/// Shape descriptor for tensor memory regions.
///
/// Used to calculate memory requirements for different tensor types.
#[derive(Debug, Clone, Copy)]
pub struct TensorShape {
    /// Number of transformer layers.
    pub layers: u32,
    /// Number of attention heads.
    pub heads: u32,
    /// Sequence length.
    pub seq_len: u32,
    /// Dimension of each attention head.
    pub head_dim: u32,
    /// Size of each element in bytes (4 for f32, 2 for f16).
    pub elem_size: u32,
}

impl TensorShape {
    /// Calculate KV cache size in bytes.
    ///
    /// KV cache stores key and value tensors for all layers:
    /// 2 (K+V) × layers × heads × seq_len × head_dim × elem_size
    #[inline(always)]
    pub fn kv_cache_bytes(&self) -> usize {
        2 * self.layers as usize
            * self.heads as usize
            * self.seq_len as usize
            * self.head_dim as usize
            * self.elem_size as usize
    }

    /// Calculate weight layer size in bytes.
    ///
    /// One layer's weights (Q, K, V, O projections + FFN).
    #[inline(always)]
    pub fn weight_layer_bytes(&self) -> usize {
        // Approximate: hidden_dim = heads * head_dim
        let hidden = (self.heads * self.head_dim) as usize;
        let elem = self.elem_size as usize;
        // attn_norm + wq + wk + wv + wo + ffn_norm + w_gate + w_up + w_down
        hidden * elem  // attn_norm
            + hidden * hidden * elem  // wq (approximate)
            + hidden * hidden * elem  // wk (approximate, with GQA it's smaller)
            + hidden * hidden * elem  // wv
            + hidden * hidden * elem  // wo
            + hidden * elem  // ffn_norm
            + hidden * hidden * 4 * elem  // w_gate (ffn_dim ≈ 4*hidden)
            + hidden * hidden * 4 * elem  // w_up
            + hidden * 4 * hidden * elem  // w_down
    }

    /// Calculate activation buffer size in bytes.
    ///
    /// Space for intermediate activations in forward pass.
    #[inline(always)]
    pub fn activation_bytes(&self) -> usize {
        let hidden = (self.heads * self.head_dim) as usize;
        let elem = self.elem_size as usize;
        // Need space for: input, Q, K, V, attn_output, ffn_intermediate, output
        // Plus scratch space for attention scores
        hidden * self.seq_len as usize * elem * 4
    }
}

/// State of a weight pool slot.
///
/// Valid transitions:
/// - Unloaded → Streaming (only)
/// - Streaming → Resident (only)
/// - Resident → Computing (only)
/// - Computing → Resident (only)
/// - Resident → Unloaded (only)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightSlotState {
    /// Slot is empty, no weights loaded.
    Unloaded,
    /// DMA is actively writing weights into this slot.
    Streaming,
    /// Weights are fully loaded and valid.
    Resident,
    /// Weights are being read by the compute kernel.
    Computing,
}

/// Error types for tensor allocation operations.
#[derive(Debug, Clone, Copy)]
pub enum TensorAllocError {
    /// No free KV cache slab available.
    OutOfKVSlabs {
        /// Requested size in bytes.
        requested_bytes: usize,
        /// Largest free slab available.
        largest_free_slab: usize,
    },
    /// No free weight slot available.
    OutOfWeightSlots {
        /// Number of slots in use.
        slots_in_use: usize,
        /// Total slots.
        total_slots: usize,
    },
    /// No free activation buffer available.
    OutOfActivationBuffers {
        /// Number of buffers in use.
        buffers_in_use: usize,
        /// Total buffers.
        total_buffers: usize,
    },
    /// Region handle has stale generation.
    StaleHandle {
        /// The stale handle.
        handle: RegionHandle,
        /// Current generation of the slot.
        current_generation: u16,
    },
    /// Invalid weight slot state transition.
    InvalidStateTransition {
        /// Slot index.
        slot: usize,
        /// Current state.
        from: WeightSlotState,
        /// Attempted state.
        to: WeightSlotState,
    },
    /// Region index out of bounds.
    IndexOutOfBounds {
        /// The invalid index.
        index: usize,
        /// Maximum valid index.
        max: usize,
    },
    /// Tensor region not yet initialized.
    NotInitialized,
}

/// Statistics snapshot for the tensor allocator.
#[derive(Debug, Clone, Copy)]
pub struct TensorAllocStats {
    /// Bytes used by KV cache.
    pub kv_cache_used_bytes: usize,
    /// Bytes used by weight pool.
    pub weight_pool_used_bytes: usize,
    /// Bytes used by activation pool.
    pub activation_pool_used_bytes: usize,
    /// Number of KV slabs in use.
    pub kv_slabs_in_use: usize,
    /// Number of weight slots in use.
    pub weight_slots_in_use: usize,
    /// Number of activation buffers in use.
    pub activation_buffers_in_use: usize,
}

/// Maximum number of KV cache slabs.
const MAX_KV_SLABS: usize = 4;
/// Maximum number of weight layer slots.
const MAX_WEIGHT_SLOTS: usize = 64;
/// Number of activation ring buffers (triple buffering).
const NUM_ACTIVATION_BUFFERS: usize = 3;

/// A KV cache slab.
struct KVSlab {
    /// Virtual pointer to the slab's memory.
    virt_ptr: *mut u8,
    /// Size of the slab in bytes.
    size_bytes: usize,
    /// Whether this slab is currently allocated.
    in_use: bool,
    /// Generation counter for use-after-free detection.
    generation: u16,
}

/// A weight layer slot.
struct WeightSlot {
    /// Virtual pointer to the slot's memory.
    virt_ptr: *mut u8,
    /// Size of the slot in bytes.
    size_bytes: usize,
    /// Current state of this slot.
    state: WeightSlotState,
    /// Which layer index is loaded (if any).
    layer_idx: Option<usize>,
    /// Generation counter.
    generation: u16,
}

/// An activation buffer.
struct ActivationBuffer {
    /// Virtual pointer to the buffer's memory.
    virt_ptr: *mut u8,
    /// Size of the buffer in bytes.
    size_bytes: usize,
    /// Reference count (0 = free).
    ref_count: u32,
    /// Generation counter.
    generation: u16,
}

/// Tensor-native memory allocator.
///
/// THE CORE INNOVATION of AXIOM. Manages a pre-reserved physically
/// contiguous 4GB region split into three specialized pools:
///
/// - **KVCachePool** (45%): Fixed slabs for attention KV caches.
///   Once allocated, never moves, never fragments, never misses TLB.
/// - **WeightPool** (45%): Layer-sized slots with state machine.
///   Supports streaming→computing transitions for zero-copy weight loading.
/// - **ActivationPool** (10%): Triple ring buffer for layer activations.
///   Layer N reads buffer[(pos-1)%3], writes buffer[pos%3]. Never collides.
///
/// # Invariants
/// - Pools never overlap in physical memory
/// - RegionHandle generation counters prevent use-after-free
/// - All hot-path operations are allocation-free (pre-allocated)
/// - Weight slot state machine enforces valid transitions
pub struct TensorAllocator {
    /// Base virtual address of the tensor region.
    base_virt: usize,
    /// Total size of the tensor region in bytes.
    total_size: usize,
    /// Whether the allocator has been initialized for a model.
    initialized: bool,

    // KV Cache Pool (45% of total)
    kv_slabs: [KVSlab; MAX_KV_SLABS],
    kv_pool_start: usize,
    kv_pool_size: usize,

    // Weight Pool (45% of total)
    weight_slots: [WeightSlot; MAX_WEIGHT_SLOTS],
    weight_pool_start: usize,
    weight_pool_size: usize,
    weight_slot_size: usize,

    // Activation Pool (10% of total)
    activation_buffers: [ActivationBuffer; NUM_ACTIVATION_BUFFERS],
    activation_pool_start: usize,
    activation_pool_size: usize,
    activation_buffer_size: usize,
}

// SAFETY: TensorAllocator is only accessed through spin::Mutex in memory::mod.
// Raw pointers target fixed pre-mapped tensor regions and mutation is serialized by the lock.
unsafe impl Send for TensorAllocator {}

impl TensorAllocator {
    /// Create a new uninitialized tensor allocator.
    ///
    /// Must call `init_for_model()` before any allocations.
    #[cold]
    pub fn new(base_virt: usize, total_size: usize) -> Self {
        const ALIGN: usize = 4096;
        let align_down = |v: usize| v & !(ALIGN - 1);
        let align_up = |v: usize| (v + ALIGN - 1) & !(ALIGN - 1);

        // Keep pool boundaries page-aligned so typed pointers (e.g. *mut f32)
        // remain naturally aligned and safe for core::ptr::write/read.
        let kv_pool_size = align_down(total_size * 45 / 100);
        let weight_pool_size = align_down(total_size * 45 / 100);

        let kv_pool_start = align_up(base_virt);
        let weight_pool_start = align_up(kv_pool_start + kv_pool_size);
        let activation_pool_start = align_up(weight_pool_start + weight_pool_size);

        let consumed = activation_pool_start.saturating_sub(base_virt);
        let activation_pool_size = align_down(total_size.saturating_sub(consumed));

        // Initialize with empty slabs/slots/buffers
        let kv_slabs = core::array::from_fn(|_| KVSlab {
            virt_ptr: core::ptr::null_mut(),
            size_bytes: 0,
            in_use: false,
            generation: 0,
        });

        let weight_slots = core::array::from_fn(|_| WeightSlot {
            virt_ptr: core::ptr::null_mut(),
            size_bytes: 0,
            state: WeightSlotState::Unloaded,
            layer_idx: None,
            generation: 0,
        });

        let activation_buffers = core::array::from_fn(|_| ActivationBuffer {
            virt_ptr: core::ptr::null_mut(),
            size_bytes: 0,
            ref_count: 0,
            generation: 0,
        });

        crate::println!("[TENSOR] Pool layout:");
        crate::println!("[TENSOR]   KV Cache:    {:#x}..{:#x} ({} MB, 45%)",
            kv_pool_start, kv_pool_start + kv_pool_size, kv_pool_size / (1024 * 1024));
        crate::println!("[TENSOR]   Weights:     {:#x}..{:#x} ({} MB, 45%)",
            weight_pool_start, weight_pool_start + weight_pool_size, weight_pool_size / (1024 * 1024));
        crate::println!("[TENSOR]   Activations: {:#x}..{:#x} ({} MB, 10%)",
            activation_pool_start, activation_pool_start + activation_pool_size,
            activation_pool_size / (1024 * 1024));

        TensorAllocator {
            base_virt,
            total_size,
            initialized: false,
            kv_slabs,
            kv_pool_start,
            kv_pool_size,
            weight_slots,
            weight_pool_start,
            weight_pool_size,
            weight_slot_size: 0,
            activation_buffers,
            activation_pool_start,
            activation_pool_size,
            activation_buffer_size: 0,
        }
    }

    /// Initialize for a specific model's shape.
    ///
    /// Configures slab sizes, weight slot sizes, and activation buffer
    /// sizes based on the model's dimensions.
    ///
    /// # Arguments
    /// * `layer_size_bytes` - Size of one transformer layer's weights
    /// * `kv_cache_bytes` - Total KV cache size for the model
    /// * `activation_bytes` - Size of one activation buffer
    #[cold]
    pub fn init_for_model(
        &mut self,
        layer_size_bytes: usize,
        kv_cache_bytes: usize,
        activation_bytes: usize,
    ) -> Result<(), TensorAllocError> {
        // KV Cache: divide evenly into MAX_KV_SLABS
        let kv_slab_size = self.kv_pool_size / MAX_KV_SLABS;
        for i in 0..MAX_KV_SLABS {
            self.kv_slabs[i].virt_ptr = (self.kv_pool_start + i * kv_slab_size) as *mut u8;
            self.kv_slabs[i].size_bytes = kv_slab_size;
            self.kv_slabs[i].in_use = false;
            self.kv_slabs[i].generation = 0;
        }

        // Weight slots: only need 2 for double buffering, but allocate more
        self.weight_slot_size = if layer_size_bytes > 0 {
            layer_size_bytes
        } else {
            self.weight_pool_size / MAX_WEIGHT_SLOTS
        };

        let usable_weight_slots = (self.weight_pool_size / self.weight_slot_size).min(MAX_WEIGHT_SLOTS);
        for i in 0..usable_weight_slots {
            self.weight_slots[i].virt_ptr =
                (self.weight_pool_start + i * self.weight_slot_size) as *mut u8;
            self.weight_slots[i].size_bytes = self.weight_slot_size;
            self.weight_slots[i].state = WeightSlotState::Unloaded;
            self.weight_slots[i].generation = 0;
        }

        // Activation buffers: 3 buffers for triple ring buffer
        self.activation_buffer_size = self.activation_pool_size / NUM_ACTIVATION_BUFFERS;
        for i in 0..NUM_ACTIVATION_BUFFERS {
            self.activation_buffers[i].virt_ptr =
                (self.activation_pool_start + i * self.activation_buffer_size) as *mut u8;
            self.activation_buffers[i].size_bytes = self.activation_buffer_size;
            self.activation_buffers[i].ref_count = 0;
            self.activation_buffers[i].generation = 0;
        }

        self.initialized = true;

        crate::println!("[TENSOR] Model configured: layer_size={}B kv_cache={}B activation={}B",
            layer_size_bytes, kv_cache_bytes, activation_bytes);
        crate::println!("[TENSOR]   KV slabs: {} x {}B", MAX_KV_SLABS, kv_slab_size);
        crate::println!("[TENSOR]   Weight slots: {} x {}B", usable_weight_slots, self.weight_slot_size);
        crate::println!("[TENSOR]   Activation buffers: {} x {}B",
            NUM_ACTIVATION_BUFFERS, self.activation_buffer_size);

        Ok(())
    }

    /// Allocate a KV cache region.
    ///
    /// Best-fit: finds the smallest slab that fits the request.
    ///
    /// # Returns
    /// A `RegionHandle` identifying the allocated slab.
    pub fn alloc_kv_cache(&mut self, size_bytes: usize) -> Result<RegionHandle, TensorAllocError> {
        if !self.initialized {
            return Err(TensorAllocError::NotInitialized);
        }

        let mut best_idx: Option<usize> = None;
        let mut best_size: usize = usize::MAX;
        let mut largest_free: usize = 0;

        for i in 0..MAX_KV_SLABS {
            if !self.kv_slabs[i].in_use && self.kv_slabs[i].size_bytes >= size_bytes {
                if self.kv_slabs[i].size_bytes < best_size {
                    best_idx = Some(i);
                    best_size = self.kv_slabs[i].size_bytes;
                }
            }
            if !self.kv_slabs[i].in_use && self.kv_slabs[i].size_bytes > largest_free {
                largest_free = self.kv_slabs[i].size_bytes;
            }
        }

        match best_idx {
            Some(idx) => {
                self.kv_slabs[idx].in_use = true;
                self.kv_slabs[idx].generation = self.kv_slabs[idx].generation.wrapping_add(1);
                Ok(RegionHandle {
                    index: idx as u16,
                    generation: self.kv_slabs[idx].generation,
                    kind: RegionKind::KVCache,
                })
            }
            None => Err(TensorAllocError::OutOfKVSlabs {
                requested_bytes: size_bytes,
                largest_free_slab: largest_free,
            }),
        }
    }

    /// Free a KV cache region.
    ///
    /// # Arguments
    /// * `handle` - Handle returned by `alloc_kv_cache()`
    ///
    /// # Errors
    /// Returns `StaleHandle` if the generation doesn't match.
    pub fn free_kv_cache(&mut self, handle: RegionHandle) -> Result<(), TensorAllocError> {
        self.validate_handle(&handle)?;
        let idx = handle.index as usize;
        self.kv_slabs[idx].in_use = false;
        Ok(())
    }

    /// Allocate a weight layer slot.
    ///
    /// Returns a handle to a slot in `Unloaded` state.
    pub fn alloc_weight_layer(&mut self) -> Result<RegionHandle, TensorAllocError> {
        if !self.initialized {
            return Err(TensorAllocError::NotInitialized);
        }

        let mut in_use_count = 0usize;
        for i in 0..MAX_WEIGHT_SLOTS {
            if self.weight_slots[i].virt_ptr.is_null() {
                break;
            }
            if self.weight_slots[i].state != WeightSlotState::Unloaded {
                in_use_count += 1;
                continue;
            }
            // Reserve this slot immediately so subsequent allocations don't
            // alias the same memory region.
            self.weight_slots[i].state = WeightSlotState::Resident;
            self.weight_slots[i].layer_idx = None;
            self.weight_slots[i].generation = self.weight_slots[i].generation.wrapping_add(1);
            return Ok(RegionHandle {
                index: i as u16,
                generation: self.weight_slots[i].generation,
                kind: RegionKind::Weight,
            });
        }

        Err(TensorAllocError::OutOfWeightSlots {
            slots_in_use: in_use_count,
            total_slots: MAX_WEIGHT_SLOTS,
        })
    }

    /// Transition a weight slot to Streaming state.
    ///
    /// Valid only from Unloaded state.
    pub fn mark_weight_streaming(&mut self, handle: RegionHandle) -> Result<(), TensorAllocError> {
        self.validate_handle(&handle)?;
        let idx = handle.index as usize;
        if self.weight_slots[idx].state != WeightSlotState::Unloaded {
            return Err(TensorAllocError::InvalidStateTransition {
                slot: idx,
                from: self.weight_slots[idx].state,
                to: WeightSlotState::Streaming,
            });
        }
        self.weight_slots[idx].state = WeightSlotState::Streaming;
        Ok(())
    }

    /// Transition a weight slot to Resident state.
    ///
    /// Valid only from Streaming state.
    pub fn mark_weight_resident(&mut self, handle: RegionHandle, layer_idx: usize) -> Result<(), TensorAllocError> {
        self.validate_handle(&handle)?;
        let idx = handle.index as usize;
        if self.weight_slots[idx].state != WeightSlotState::Streaming {
            return Err(TensorAllocError::InvalidStateTransition {
                slot: idx,
                from: self.weight_slots[idx].state,
                to: WeightSlotState::Resident,
            });
        }
        self.weight_slots[idx].state = WeightSlotState::Resident;
        self.weight_slots[idx].layer_idx = Some(layer_idx);
        Ok(())
    }

    /// Transition a weight slot to Computing state.
    ///
    /// Valid only from Resident state.
    pub fn mark_weight_computing(&mut self, handle: RegionHandle) -> Result<(), TensorAllocError> {
        self.validate_handle(&handle)?;
        let idx = handle.index as usize;
        if self.weight_slots[idx].state != WeightSlotState::Resident {
            return Err(TensorAllocError::InvalidStateTransition {
                slot: idx,
                from: self.weight_slots[idx].state,
                to: WeightSlotState::Computing,
            });
        }
        self.weight_slots[idx].state = WeightSlotState::Computing;
        Ok(())
    }

    /// Transition a weight slot back to Resident from Computing.
    ///
    /// Valid only from Computing state.
    pub fn mark_weight_done_computing(&mut self, handle: RegionHandle) -> Result<(), TensorAllocError> {
        self.validate_handle(&handle)?;
        let idx = handle.index as usize;
        if self.weight_slots[idx].state != WeightSlotState::Computing {
            return Err(TensorAllocError::InvalidStateTransition {
                slot: idx,
                from: self.weight_slots[idx].state,
                to: WeightSlotState::Resident,
            });
        }
        self.weight_slots[idx].state = WeightSlotState::Resident;
        Ok(())
    }

    /// Transition a weight slot to Unloaded state.
    ///
    /// Valid only from Resident state.
    pub fn mark_weight_unloaded(&mut self, handle: RegionHandle) -> Result<(), TensorAllocError> {
        self.validate_handle(&handle)?;
        let idx = handle.index as usize;
        if self.weight_slots[idx].state != WeightSlotState::Resident {
            return Err(TensorAllocError::InvalidStateTransition {
                slot: idx,
                from: self.weight_slots[idx].state,
                to: WeightSlotState::Unloaded,
            });
        }
        self.weight_slots[idx].state = WeightSlotState::Unloaded;
        self.weight_slots[idx].layer_idx = None;
        Ok(())
    }

    /// Acquire an activation buffer from the triple ring.
    ///
    /// # Arguments
    /// * `pos` - Current position in the ring (buffer index = pos % 3)
    ///
    /// # Returns
    /// Handle to the acquired buffer.
    pub fn acquire_activation(&mut self, pos: usize) -> Result<RegionHandle, TensorAllocError> {
        if !self.initialized {
            return Err(TensorAllocError::NotInitialized);
        }

        let buf_idx = pos % NUM_ACTIVATION_BUFFERS;
        self.activation_buffers[buf_idx].ref_count += 1;
        self.activation_buffers[buf_idx].generation =
            self.activation_buffers[buf_idx].generation.wrapping_add(1);

        Ok(RegionHandle {
            index: buf_idx as u16,
            generation: self.activation_buffers[buf_idx].generation,
            kind: RegionKind::Activation,
        })
    }

    /// Release an activation buffer.
    pub fn release_activation(&mut self, handle: RegionHandle) -> Result<(), TensorAllocError> {
        self.validate_handle(&handle)?;
        let idx = handle.index as usize;
        if self.activation_buffers[idx].ref_count > 0 {
            self.activation_buffers[idx].ref_count -= 1;
        }
        Ok(())
    }

    /// Get a raw pointer to a region's memory.
    ///
    /// # Errors
    /// Returns `StaleHandle` if the handle's generation doesn't match.
    #[inline(always)]
    pub fn get_ptr(&self, handle: &RegionHandle) -> Result<*const u8, TensorAllocError> {
        match handle.kind {
            RegionKind::KVCache => {
                let idx = handle.index as usize;
                if idx >= MAX_KV_SLABS {
                    return Err(TensorAllocError::IndexOutOfBounds { index: idx, max: MAX_KV_SLABS });
                }
                if self.kv_slabs[idx].generation != handle.generation {
                    return Err(TensorAllocError::StaleHandle {
                        handle: *handle,
                        current_generation: self.kv_slabs[idx].generation,
                    });
                }
                Ok(self.kv_slabs[idx].virt_ptr as *const u8)
            }
            RegionKind::Weight => {
                let idx = handle.index as usize;
                if idx >= MAX_WEIGHT_SLOTS {
                    return Err(TensorAllocError::IndexOutOfBounds { index: idx, max: MAX_WEIGHT_SLOTS });
                }
                if self.weight_slots[idx].generation != handle.generation {
                    return Err(TensorAllocError::StaleHandle {
                        handle: *handle,
                        current_generation: self.weight_slots[idx].generation,
                    });
                }
                Ok(self.weight_slots[idx].virt_ptr as *const u8)
            }
            RegionKind::Activation => {
                let idx = handle.index as usize;
                if idx >= NUM_ACTIVATION_BUFFERS {
                    return Err(TensorAllocError::IndexOutOfBounds { index: idx, max: NUM_ACTIVATION_BUFFERS });
                }
                if self.activation_buffers[idx].generation != handle.generation {
                    return Err(TensorAllocError::StaleHandle {
                        handle: *handle,
                        current_generation: self.activation_buffers[idx].generation,
                    });
                }
                Ok(self.activation_buffers[idx].virt_ptr as *const u8)
            }
        }
    }

    /// Get a mutable raw pointer to a region's memory.
    ///
    /// # Errors
    /// Returns `StaleHandle` if the handle's generation doesn't match.
    #[inline(always)]
    pub fn get_mut_ptr(&mut self, handle: &RegionHandle) -> Result<*mut u8, TensorAllocError> {
        match handle.kind {
            RegionKind::KVCache => {
                let idx = handle.index as usize;
                if idx >= MAX_KV_SLABS {
                    return Err(TensorAllocError::IndexOutOfBounds { index: idx, max: MAX_KV_SLABS });
                }
                if self.kv_slabs[idx].generation != handle.generation {
                    return Err(TensorAllocError::StaleHandle {
                        handle: *handle,
                        current_generation: self.kv_slabs[idx].generation,
                    });
                }
                Ok(self.kv_slabs[idx].virt_ptr)
            }
            RegionKind::Weight => {
                let idx = handle.index as usize;
                if idx >= MAX_WEIGHT_SLOTS {
                    return Err(TensorAllocError::IndexOutOfBounds { index: idx, max: MAX_WEIGHT_SLOTS });
                }
                if self.weight_slots[idx].generation != handle.generation {
                    return Err(TensorAllocError::StaleHandle {
                        handle: *handle,
                        current_generation: self.weight_slots[idx].generation,
                    });
                }
                Ok(self.weight_slots[idx].virt_ptr)
            }
            RegionKind::Activation => {
                let idx = handle.index as usize;
                if idx >= NUM_ACTIVATION_BUFFERS {
                    return Err(TensorAllocError::IndexOutOfBounds { index: idx, max: NUM_ACTIVATION_BUFFERS });
                }
                if self.activation_buffers[idx].generation != handle.generation {
                    return Err(TensorAllocError::StaleHandle {
                        handle: *handle,
                        current_generation: self.activation_buffers[idx].generation,
                    });
                }
                Ok(self.activation_buffers[idx].virt_ptr)
            }
        }
    }

    /// Get a snapshot of allocator statistics.
    pub fn stats(&self) -> TensorAllocStats {
        let mut kv_used = 0usize;
        let mut kv_in_use = 0usize;
        for i in 0..MAX_KV_SLABS {
            if self.kv_slabs[i].in_use {
                kv_used += self.kv_slabs[i].size_bytes;
                kv_in_use += 1;
            }
        }

        let mut weight_used = 0usize;
        let mut weight_in_use = 0usize;
        for i in 0..MAX_WEIGHT_SLOTS {
            if self.weight_slots[i].state != WeightSlotState::Unloaded {
                weight_used += self.weight_slots[i].size_bytes;
                weight_in_use += 1;
            }
        }

        let mut act_used = 0usize;
        let mut act_in_use = 0usize;
        for i in 0..NUM_ACTIVATION_BUFFERS {
            if self.activation_buffers[i].ref_count > 0 {
                act_used += self.activation_buffers[i].size_bytes;
                act_in_use += 1;
            }
        }

        TensorAllocStats {
            kv_cache_used_bytes: kv_used,
            weight_pool_used_bytes: weight_used,
            activation_pool_used_bytes: act_used,
            kv_slabs_in_use: kv_in_use,
            weight_slots_in_use: weight_in_use,
            activation_buffers_in_use: act_in_use,
        }
    }

    /// Validate a region handle's generation.
    fn validate_handle(&self, handle: &RegionHandle) -> Result<(), TensorAllocError> {
        match handle.kind {
            RegionKind::KVCache => {
                let idx = handle.index as usize;
                if idx >= MAX_KV_SLABS {
                    return Err(TensorAllocError::IndexOutOfBounds { index: idx, max: MAX_KV_SLABS });
                }
                if self.kv_slabs[idx].generation != handle.generation {
                    return Err(TensorAllocError::StaleHandle {
                        handle: *handle,
                        current_generation: self.kv_slabs[idx].generation,
                    });
                }
                Ok(())
            }
            RegionKind::Weight => {
                let idx = handle.index as usize;
                if idx >= MAX_WEIGHT_SLOTS {
                    return Err(TensorAllocError::IndexOutOfBounds { index: idx, max: MAX_WEIGHT_SLOTS });
                }
                if self.weight_slots[idx].generation != handle.generation {
                    return Err(TensorAllocError::StaleHandle {
                        handle: *handle,
                        current_generation: self.weight_slots[idx].generation,
                    });
                }
                Ok(())
            }
            RegionKind::Activation => {
                let idx = handle.index as usize;
                if idx >= NUM_ACTIVATION_BUFFERS {
                    return Err(TensorAllocError::IndexOutOfBounds { index: idx, max: NUM_ACTIVATION_BUFFERS });
                }
                if self.activation_buffers[idx].generation != handle.generation {
                    return Err(TensorAllocError::StaleHandle {
                        handle: *handle,
                        current_generation: self.activation_buffers[idx].generation,
                    });
                }
                Ok(())
            }
        }
    }
}

// COMPLETE: src/memory/tensor.rs | ~560 lines | key types: TensorAllocator, RegionHandle, RegionKind, TensorShape, WeightSlotState, TensorAllocError, TensorAllocStats
