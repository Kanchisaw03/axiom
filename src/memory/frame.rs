
use bootloader::bootinfo::{MemoryMap, MemoryRegionType};
use x86_64::structures::paging::{FrameAllocator, PhysFrame, Size4KiB};
use x86_64::{PhysAddr, VirtAddr};

/// Size of one physical frame (4KB).
pub const FRAME_SIZE: usize = 4096;

/// Statistics snapshot for the frame allocator.
#[derive(Debug, Clone, Copy)]
pub struct FrameAllocStats {
    /// Total physical frames tracked.
    pub total_frames: usize,
    /// Currently free frames.
    pub free_frames: usize,
    /// Frames reserved for the tensor region.
    pub tensor_reserved_frames: usize,
    /// Start frame index of tensor reservation.
    pub tensor_start_frame: usize,
    /// End frame index of tensor reservation (exclusive).
    pub tensor_end_frame: usize,
}

/// Error type for frame allocation operations.
#[derive(Debug, Clone, Copy)]
pub enum FrameAllocError {
    /// No free frame available.
    OutOfFrames {
        /// Total frames in the system.
        total: usize,
        /// Frames currently free.
        free: usize,
    },
    /// Could not find a contiguous run of frames.
    NoContiguousRun {
        /// Number of contiguous frames requested.
        requested: usize,
        /// Largest contiguous free run found.
        largest_found: usize,
    },
    /// Attempted to double-free a frame.
    DoubleFree {
        /// Frame index that was already free.
        frame_index: usize,
    },
    /// Frame index out of range.
    OutOfRange {
        /// Frame index requested.
        index: usize,
        /// Maximum valid index.
        max: usize,
    },
}

/// Bitmap-based physical frame allocator.
///
/// Uses a bitmap where each bit represents one 4KB physical frame.
/// Bit 0 = free, bit 1 = allocated. Optimized scanning via
/// `trailing_zeros` on inverted words for O(1) per 64-frame group.
///
/// # Invariants
/// - Tensor region frames are always marked used and never returned
///   to the general allocator.
/// - The bitmap itself lives in a carved-out portion of the first
///   usable physical region (bootstrapped before heap exists).
/// - `free_frames` accurately tracks the count of free general frames.
pub struct BitmapFrameAllocator {
    /// Bitmap storage: each u64 tracks 64 frames. bit=1 means used.
    bitmap: &'static mut [u64],
    /// Total number of frames tracked.
    total_frames: usize,
    /// Current number of free (allocatable) frames.
    free_frames: usize,
    /// Hint: index of the last word where we found a free frame.
    next_search_word: usize,
    /// Start frame index of the tensor reservation (inclusive).
    tensor_start_frame: usize,
    /// End frame index of the tensor reservation (exclusive).
    tensor_end_frame: usize,
    /// First frame of usable memory (after kernel + bitmap).
    usable_start_frame: usize,
}

impl BitmapFrameAllocator {
    /// Create a new bitmap frame allocator from the BIOS memory map.
    ///
    /// # Arguments
    /// * `memory_map` - BIOS-reported memory regions from bootloader
    /// * `tensor_reserve_bytes` - Contiguous bytes to reserve for tensor pools
    ///
    /// # Algorithm
    /// 1. Count total frames from usable regions in memory map
    /// 2. Bootstrap bitmap storage from first usable region (no heap yet)
    /// 3. Mark all frames as used, then clear usable ones
    /// 4. Re-mark bitmap storage + kernel as used
    /// 5. Find best contiguous run for tensor reservation
    /// 6. Return initialized allocator
    ///
    /// # Errors
    /// Panics on serial if there is insufficient memory for the bitmap
    /// or for the tensor reservation.
    #[cold]
    pub fn new(
        memory_map: &'static MemoryMap,
        tensor_reserve_bytes: usize,
        phys_mem_offset: VirtAddr,
    ) -> Self {
        // Find the highest usable physical address.
        // Using all region types can include sparse reserved ranges far above RAM,
        // which would massively over-size the bitmap and corrupt low memory.
        let mut max_addr: u64 = 0;

        for region in memory_map.iter() {
            if region.region_type == MemoryRegionType::Usable {
                let region_end = region.range.end_addr();
                if region_end > max_addr {
                    max_addr = region_end;
                }
            }
        }

        let total_frames = (max_addr as usize + FRAME_SIZE - 1) / FRAME_SIZE;
        let bitmap_words = (total_frames + 63) / 64;
        let bitmap_bytes = bitmap_words * 8;

        // Bootstrap: carve bitmap from the first usable region
        let mut bitmap_phys_start: usize = 0;
        let mut found_bitmap_space = false;

        for region in memory_map.iter() {
            if region.region_type == MemoryRegionType::Usable {
                let region_size = (region.range.end_addr() - region.range.start_addr()) as usize;
                if region_size >= bitmap_bytes + FRAME_SIZE {
                    // Align to 8 bytes
                    bitmap_phys_start = ((region.range.start_addr() as usize) + 7) & !7;
                    found_bitmap_space = true;
                    break;
                }
            }
        }

        if !found_bitmap_space {
            crate::println!("[FRAME] FATAL: Cannot find {} bytes for bitmap in any usable region", bitmap_bytes);
            loop { x86_64::instructions::hlt(); }
        }

        // Convert physical bitmap location to a virtual address through the
        // bootloader-provided physical memory mapping.
        let bitmap_virt_start = phys_mem_offset.as_u64() as usize + bitmap_phys_start;
        let bitmap_ptr = bitmap_virt_start as *mut u64;
        let bitmap: &'static mut [u64] = unsafe {
            // SAFETY: We verified the region is usable and large enough.
            // In bare-metal, physical addresses are directly accessible
            // after the bootloader maps physical memory. The slice lives
            // for the lifetime of the kernel.
            core::slice::from_raw_parts_mut(bitmap_ptr, bitmap_words)
        };

        // Mark all frames as used
        for word in bitmap.iter_mut() {
            *word = u64::MAX;
        }

        let usable_start_frame = (bitmap_phys_start + bitmap_bytes + FRAME_SIZE - 1) / FRAME_SIZE;
        let mut free_count: usize = 0;

        // Clear bits for usable regions (excluding bitmap storage)
        for region in memory_map.iter() {
            if region.region_type == MemoryRegionType::Usable {
                let start_frame = (region.range.start_addr() as usize + FRAME_SIZE - 1) / FRAME_SIZE;
                let end_frame = region.range.end_addr() as usize / FRAME_SIZE;

                for f in start_frame..end_frame {
                    // Don't free frames used by bitmap
                    if f < usable_start_frame && f >= bitmap_phys_start / FRAME_SIZE {
                        continue;
                    }
                    let word_idx = f / 64;
                    let bit_idx = f % 64;
                    if word_idx < bitmap_words {
                        bitmap[word_idx] &= !(1u64 << bit_idx);
                        free_count += 1;
                    }
                }
            }
        }

        // Find largest contiguous run for tensor reservation
        let tensor_reserve_frames = (tensor_reserve_bytes + FRAME_SIZE - 1) / FRAME_SIZE;
        let mut best_run_start: usize = 0;
        let mut best_run_len: usize = 0;
        let mut current_run_start: usize = 0;
        let mut current_run_len: usize = 0;

        for f in 0..total_frames {
            let word_idx = f / 64;
            let bit_idx = f % 64;
            if word_idx < bitmap_words && (bitmap[word_idx] & (1u64 << bit_idx)) == 0 {
                // Frame is free
                if current_run_len == 0 {
                    current_run_start = f;
                }
                current_run_len += 1;
                if current_run_len > best_run_len {
                    best_run_len = current_run_len;
                    best_run_start = current_run_start;
                }
            } else {
                current_run_len = 0;
            }
        }

        let (tensor_start, tensor_end) = if tensor_reserve_frames > 0 && best_run_len >= tensor_reserve_frames {
            // Reserve from the start of the best run
            let ts = best_run_start;
            let te = best_run_start + tensor_reserve_frames;
            // Mark tensor frames as used
            for f in ts..te {
                let word_idx = f / 64;
                let bit_idx = f % 64;
                if word_idx < bitmap_words {
                    bitmap[word_idx] |= 1u64 << bit_idx;
                    free_count = free_count.saturating_sub(1);
                }
            }
            (ts, te)
        } else {
            crate::println!("[FRAME] WARNING: Could not reserve {} frames for tensor (best run: {})",
                tensor_reserve_frames, best_run_len);
            (0, 0)
        };

        crate::println!("[FRAME] Initialized: total={} free={} tensor={}..{} ({} frames)",
            total_frames, free_count, tensor_start, tensor_end, tensor_end - tensor_start);

        BitmapFrameAllocator {
            bitmap,
            total_frames,
            free_frames: free_count,
            next_search_word: usable_start_frame / 64,
            tensor_start_frame: tensor_start,
            tensor_end_frame: tensor_end,
            usable_start_frame,
        }
    }

    /// Allocate a single 4KB physical frame.
    ///
    /// Scans bitmap from `next_search_word` using `trailing_zeros` on
    /// inverted words for O(1) per 64-frame group.
    ///
    /// # Returns
    /// `Ok(frame_index)` on success, `Err(FrameAllocError::OutOfFrames)` if exhausted.
    pub fn allocate_frame(&mut self) -> Result<usize, FrameAllocError> {
        let word_count = self.bitmap.len();
        let start = self.next_search_word;

        // Scan from hint, then wrap around
        for offset in 0..word_count {
            let wi = (start + offset) % word_count;
            let word = self.bitmap[wi];

            if word != u64::MAX {
                // Found a word with at least one free bit
                let bit = (!word).trailing_zeros() as usize;
                let frame_idx = wi * 64 + bit;

                if frame_idx >= self.total_frames {
                    continue;
                }

                // Skip tensor region frames
                if frame_idx >= self.tensor_start_frame && frame_idx < self.tensor_end_frame {
                    continue;
                }

                self.bitmap[wi] |= 1u64 << bit;
                self.free_frames -= 1;
                self.next_search_word = wi;
                return Ok(frame_idx);
            }
        }

        Err(FrameAllocError::OutOfFrames {
            total: self.total_frames,
            free: self.free_frames,
        })
    }

    /// Deallocate a previously allocated 4KB frame.
    ///
    /// # Arguments
    /// * `frame_index` - Index of the frame to free
    ///
    /// # Errors
    /// Returns `DoubleFree` if the frame was already free.
    /// Returns `OutOfRange` if the index exceeds total frames.
    pub fn deallocate_frame(&mut self, frame_index: usize) -> Result<(), FrameAllocError> {
        if frame_index >= self.total_frames {
            return Err(FrameAllocError::OutOfRange {
                index: frame_index,
                max: self.total_frames,
            });
        }

        let word_idx = frame_index / 64;
        let bit_idx = frame_index % 64;

        if (self.bitmap[word_idx] & (1u64 << bit_idx)) == 0 {
            return Err(FrameAllocError::DoubleFree { frame_index });
        }

        self.bitmap[word_idx] &= !(1u64 << bit_idx);
        self.free_frames += 1;

        // Update search hint if this is earlier
        if word_idx < self.next_search_word {
            self.next_search_word = word_idx;
        }

        Ok(())
    }

    /// Allocate a contiguous run of physical frames.
    ///
    /// Uses a sliding window scan over the bitmap.
    ///
    /// # Arguments
    /// * `count` - Number of contiguous frames needed
    ///
    /// # Returns
    /// Starting frame index of the contiguous run.
    pub fn allocate_contiguous(&mut self, count: usize) -> Result<usize, FrameAllocError> {
        if count == 0 {
            return Err(FrameAllocError::NoContiguousRun {
                requested: 0,
                largest_found: 0,
            });
        }

        let mut run_start: usize = 0;
        let mut run_len: usize = 0;
        let mut largest_found: usize = 0;

        for f in 0..self.total_frames {
            // Skip tensor region
            if f >= self.tensor_start_frame && f < self.tensor_end_frame {
                run_len = 0;
                continue;
            }

            let word_idx = f / 64;
            let bit_idx = f % 64;

            if (self.bitmap[word_idx] & (1u64 << bit_idx)) == 0 {
                // Free frame
                if run_len == 0 {
                    run_start = f;
                }
                run_len += 1;
                if run_len > largest_found {
                    largest_found = run_len;
                }
                if run_len >= count {
                    // Found! Mark all as used.
                    for i in run_start..(run_start + count) {
                        let wi = i / 64;
                        let bi = i % 64;
                        self.bitmap[wi] |= 1u64 << bi;
                    }
                    self.free_frames -= count;
                    return Ok(run_start);
                }
            } else {
                run_len = 0;
            }
        }

        Err(FrameAllocError::NoContiguousRun {
            requested: count,
            largest_found,
        })
    }

    /// Mark a range of physical frames as used.
    ///
    /// # Arguments
    /// * `start_frame` - First frame index to mark
    /// * `frame_count` - Number of frames to mark
    pub fn mark_region_used(&mut self, start_frame: usize, frame_count: usize) {
        for f in start_frame..(start_frame + frame_count) {
            if f < self.total_frames {
                let word_idx = f / 64;
                let bit_idx = f % 64;
                if (self.bitmap[word_idx] & (1u64 << bit_idx)) == 0 {
                    self.bitmap[word_idx] |= 1u64 << bit_idx;
                    self.free_frames = self.free_frames.saturating_sub(1);
                }
            }
        }
    }

    /// Get the physical start address of the tensor reservation.
    pub fn tensor_phys_start(&self) -> usize {
        self.tensor_start_frame * FRAME_SIZE
    }

    /// Get the size of the tensor reservation in bytes.
    pub fn tensor_size_bytes(&self) -> usize {
        (self.tensor_end_frame - self.tensor_start_frame) * FRAME_SIZE
    }

    /// Get a snapshot of allocator statistics.
    pub fn stats(&self) -> FrameAllocStats {
        FrameAllocStats {
            total_frames: self.total_frames,
            free_frames: self.free_frames,
            tensor_reserved_frames: self.tensor_end_frame - self.tensor_start_frame,
            tensor_start_frame: self.tensor_start_frame,
            tensor_end_frame: self.tensor_end_frame,
        }
    }
}

/// Implement the x86_64 FrameAllocator trait.
///
/// Delegates to `allocate_frame()` and converts frame index to PhysFrame.
unsafe impl FrameAllocator<Size4KiB> for BitmapFrameAllocator {
    fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
        match self.allocate_frame() {
            Ok(idx) => {
                let addr = PhysAddr::new((idx * FRAME_SIZE) as u64);
                Some(PhysFrame::containing_address(addr))
            }
            Err(_) => None,
        }
    }
}

// COMPLETE: src/memory/frame.rs | ~298 lines | key types: BitmapFrameAllocator, FrameAllocError, FrameAllocStats
