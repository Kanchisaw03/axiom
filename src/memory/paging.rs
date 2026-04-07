
use x86_64::structures::paging::{
    FrameAllocator, Mapper, OffsetPageTable, Page, PageTable, PageTableFlags,
    PhysFrame, Size2MiB, Size4KiB,
};
use x86_64::{PhysAddr, VirtAddr};

/// Error type for page mapping operations.
#[derive(Debug, Clone, Copy)]
pub enum MapError {
    /// Frame allocator could not provide a frame for a page table.
    FrameAllocationFailed {
        /// Virtual address of the page that failed.
        page_virt_addr: u64,
    },
    /// The page is already mapped to a different frame.
    AlreadyMapped {
        /// Virtual address of the conflicting page.
        page_virt_addr: u64,
        /// Physical address it's already mapped to.
        existing_phys_addr: u64,
    },
    /// The requested virtual address is not aligned.
    MisalignedAddress {
        /// The misaligned address.
        addr: u64,
        /// Required alignment in bytes.
        required_alignment: u64,
    },
}

/// Error type for page unmapping operations.
#[derive(Debug, Clone, Copy)]
pub enum UnmapError {
    /// The page is not currently mapped.
    NotMapped {
        /// Virtual address that is not mapped.
        page_virt_addr: u64,
    },
    /// Huge page encountered when expecting 4KB page.
    UnexpectedHugePage {
        /// Virtual address of the huge page.
        page_virt_addr: u64,
    },
}

/// 4-level page table manager for AXIOM.
///
/// Wraps `x86_64::OffsetPageTable` and provides AXIOM-specific
/// mapping operations including huge page tensor region mapping
/// and uncached MMIO mapping.
///
/// # Invariants
/// - All TLB flushes happen immediately after map/unmap operations
/// - Tensor region uses 2MB huge pages where possible for TLB efficiency
/// - MMIO regions are mapped with NO_CACHE flag
pub struct AxiomMapper {
    /// The underlying offset page table from the x86_64 crate.
    inner: OffsetPageTable<'static>,
    /// Physical memory offset used by the bootloader's identity mapping.
    phys_mem_offset: VirtAddr,
}

impl AxiomMapper {
    /// Create a new AXIOM page table manager.
    ///
    /// # Arguments
    /// * `phys_mem_offset` - The virtual address where physical memory is mapped
    /// * `level_4_table` - Mutable reference to the active level 4 page table
    ///
    /// # Safety
    /// The caller must ensure that:
    /// - `phys_mem_offset` is the correct offset for the bootloader's physical memory mapping
    /// - `level_4_table` is the active level 4 table
    /// - The complete physical memory is mapped at `phys_mem_offset`
    #[cold]
    pub unsafe fn new(phys_mem_offset: VirtAddr, level_4_table: &'static mut PageTable) -> Self {
        // SAFETY: Caller guarantees the offset and table are correct.
        let inner = OffsetPageTable::new(level_4_table, phys_mem_offset);
        AxiomMapper {
            inner,
            phys_mem_offset,
        }
    }

    /// Map a single 4KB page to a physical frame.
    ///
    /// # Arguments
    /// * `page` - The virtual page to map
    /// * `frame` - The physical frame to map it to
    /// * `flags` - Page table flags (PRESENT, WRITABLE, etc.)
    /// * `frame_alloc` - Frame allocator for page table frames
    ///
    /// # Errors
    /// Returns `MapError::FrameAllocationFailed` if page table frames are exhausted.
    pub fn map_page(
        &mut self,
        page: Page<Size4KiB>,
        frame: PhysFrame<Size4KiB>,
        flags: PageTableFlags,
        frame_alloc: &mut impl FrameAllocator<Size4KiB>,
    ) -> Result<(), MapError> {
        // SAFETY: We are mapping valid physical memory in a bare-metal kernel
        // where we own the page tables. The frame allocator provides valid frames.
        let result = unsafe { self.inner.map_to(page, frame, flags, frame_alloc) };
        match result {
            Ok(flush) => {
                flush.flush();
                Ok(())
            }
            Err(_) => Err(MapError::FrameAllocationFailed {
                page_virt_addr: page.start_address().as_u64(),
            }),
        }
    }

    /// Unmap a 4KB page and return the freed physical frame.
    ///
    /// # Arguments
    /// * `page` - The virtual page to unmap
    ///
    /// # Errors
    /// Returns `UnmapError::NotMapped` if the page is not currently mapped.
    pub fn unmap_page(&mut self, page: Page<Size4KiB>) -> Result<PhysFrame<Size4KiB>, UnmapError> {
        match self.inner.unmap(page) {
            Ok((frame, flush)) => {
                flush.flush();
                Ok(frame)
            }
            Err(_) => Err(UnmapError::NotMapped {
                page_virt_addr: page.start_address().as_u64(),
            }),
        }
    }

    /// Translate a virtual address to a physical address.
    ///
    /// # Returns
    /// `Some(PhysAddr)` if the address is mapped, `None` otherwise.
    pub fn translate_addr(&self, virt: VirtAddr) -> Option<PhysAddr> {
        use x86_64::structures::paging::Translate;
        self.inner.translate_addr(virt)
    }

    /// Map the tensor region using 2MB huge pages where possible.
    ///
    /// This is critical for TLB efficiency — the tensor region can be
    /// gigabytes large. Using 2MB pages reduces TLB pressure by 512x
    /// compared to 4KB pages.
    ///
    /// # Arguments
    /// * `phys_start` - Physical start address of the tensor region (must be 2MB aligned)
    /// * `size` - Total size of the tensor region in bytes
    /// * `virt_base` - Virtual address to map the region at
    /// * `frame_alloc` - Frame allocator for page table frames
    ///
    /// # Returns
    /// Number of pages mapped (mix of 2MB and 4KB).
    #[cold]
    pub fn map_tensor_region(
        &mut self,
        phys_start: u64,
        size: usize,
        virt_base: u64,
        frame_alloc: &mut impl FrameAllocator<Size4KiB>,
    ) -> Result<usize, MapError> {
        let huge_page_size: u64 = 2 * 1024 * 1024; // 2MB
        let mut mapped_pages: usize = 0;
        let mut offset: u64 = 0;

        let flags = PageTableFlags::PRESENT
            | PageTableFlags::WRITABLE
            | PageTableFlags::NO_EXECUTE
            | PageTableFlags::HUGE_PAGE;

        let flags_4k = PageTableFlags::PRESENT
            | PageTableFlags::WRITABLE
            | PageTableFlags::NO_EXECUTE;

        // Map 2MB-aligned chunks as huge pages
        while offset + huge_page_size <= size as u64 {
            let phys = phys_start + offset;
            let virt = virt_base + offset;

            // Check alignment for huge pages
            if phys % huge_page_size == 0 && virt % huge_page_size == 0 {
                let page = Page::<Size2MiB>::containing_address(VirtAddr::new(virt));
                let frame = PhysFrame::<Size2MiB>::containing_address(PhysAddr::new(phys));

                // SAFETY: We are mapping our own physical tensor memory region
                // which was reserved by the frame allocator. The region is
                // contiguous and we own it exclusively.
                let result = unsafe { self.inner.map_to(page, frame, flags, frame_alloc) };
                match result {
                    Ok(flush) => {
                        flush.flush();
                        mapped_pages += 1;
                    }
                    Err(_) => {
                        return Err(MapError::FrameAllocationFailed {
                            page_virt_addr: virt,
                        });
                    }
                }
                offset += huge_page_size;
            } else {
                // Not aligned — fall through to 4KB mapping
                break;
            }
        }

        // Map remaining bytes as 4KB pages
        while offset < size as u64 {
            let phys = phys_start + offset;
            let virt = virt_base + offset;

            let page = Page::<Size4KiB>::containing_address(VirtAddr::new(virt));
            let frame = PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(phys));

            // SAFETY: Mapping our tensor region, same as above.
            let result = unsafe { self.inner.map_to(page, frame, flags_4k, frame_alloc) };
            match result {
                Ok(flush) => {
                    flush.flush();
                    mapped_pages += 1;
                }
                Err(_) => {
                    return Err(MapError::FrameAllocationFailed {
                        page_virt_addr: virt,
                    });
                }
            }
            offset += 4096;
        }

        crate::println!("[PAGING] Tensor region: mapped {} pages (phys {:#x}..{:#x} -> virt {:#x})",
            mapped_pages, phys_start, phys_start + size as u64, virt_base);

        Ok(mapped_pages)
    }

    /// Map an MMIO range with NO_CACHE and NO_EXECUTE flags.
    ///
    /// Identity-maps the given physical range so that the physical
    /// address equals the virtual address. Required for hardware
    /// register access (e.g., virtio-blk BAR).
    ///
    /// # Arguments
    /// * `phys` - Physical start address of the MMIO region
    /// * `size` - Size of the MMIO region in bytes
    /// * `frame_alloc` - Frame allocator for page table frames
    #[cold]
    pub fn map_mmio_range(
        &mut self,
        phys: u64,
        size: usize,
        frame_alloc: &mut impl FrameAllocator<Size4KiB>,
    ) -> Result<(), MapError> {
        let flags = PageTableFlags::PRESENT
            | PageTableFlags::WRITABLE
            | PageTableFlags::NO_EXECUTE
            | PageTableFlags::NO_CACHE;

        let mut offset: u64 = 0;
        while offset < size as u64 {
            let addr = phys + offset;
            let page = Page::<Size4KiB>::containing_address(VirtAddr::new(addr));
            let frame = PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(addr));

            // SAFETY: Identity mapping MMIO space. We are in bare-metal
            // and this is a standard MMIO region from QEMU. The region
            // does not overlap with any RAM-backed pages.
            let result = unsafe { self.inner.map_to(page, frame, flags, frame_alloc) };
            match result {
                Ok(flush) => flush.flush(),
                Err(_) => {
                    // May already be mapped by the bootloader
                    crate::println!("[PAGING] MMIO page at {:#x} already mapped (OK)", addr);
                }
            }
            offset += 4096;
        }

        Ok(())
    }

    /// Get the physical memory offset (virtual address where phys mem starts).
    pub fn phys_mem_offset(&self) -> VirtAddr {
        self.phys_mem_offset
    }
}

/// Get the active level 4 page table from CR3.
///
/// # Safety
/// Must only be called once during initialization.
/// The returned reference is valid for the lifetime of the kernel.
#[cold]
pub unsafe fn active_level_4_table(phys_mem_offset: VirtAddr) -> &'static mut PageTable {
    use x86_64::registers::control::Cr3;

    let (level_4_table_frame, _) = Cr3::read();
    let phys = level_4_table_frame.start_address();
    let virt = phys_mem_offset + phys.as_u64();
    let page_table_ptr: *mut PageTable = virt.as_mut_ptr();

    // SAFETY: The caller guarantees this is called once and the physical
    // memory offset is correct. CR3 points to the active page table.
    &mut *page_table_ptr
}

// COMPLETE: src/memory/paging.rs | ~255 lines | key types: AxiomMapper, MapError, UnmapError
