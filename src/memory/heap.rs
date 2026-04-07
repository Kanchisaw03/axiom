
use core::alloc::{GlobalAlloc, Layout};
use core::ptr;
use spin::Mutex;
use x86_64::structures::paging::{
    FrameAllocator, Page, PageTableFlags, Size4KiB,
};
use x86_64::VirtAddr;

/// Start address of the kernel heap.
pub const HEAP_START: usize = 0x_4444_4444_0000;
/// Size of the kernel heap (1MB).
pub const HEAP_SIZE: usize = 1024 * 1024;

/// Number of slab size classes.
const NUM_SLAB_CLASSES: usize = 7;
/// Slab sizes: 8, 16, 32, 64, 128, 256, 512 bytes.
const SLAB_SIZES: [usize; NUM_SLAB_CLASSES] = [8, 16, 32, 64, 128, 256, 512];
/// Number of objects per slab page (4KB / slab_size).
const SLAB_COUNTS: [usize; NUM_SLAB_CLASSES] = [512, 256, 128, 64, 32, 16, 8];

/// A single slab page managing fixed-size allocations.
///
/// Uses an intrusive free list: free objects contain a pointer to the
/// next free object. Alloc pops from head, dealloc pushes to head.
///
/// # Invariants
/// - `free_head` is always either null or points to a valid object within this slab
/// - `allocated_count` accurately tracks the number of live allocations
struct SlabPage {
    /// Start virtual address of this slab page's memory.
    base: usize,
    /// Size of each object in this slab.
    obj_size: usize,
    /// Maximum number of objects.
    capacity: usize,
    /// Head of the intrusive free list.
    free_head: *mut usize,
    /// Number of currently allocated objects.
    allocated_count: usize,
}

impl SlabPage {
    /// Initialize a slab page at the given base address.
    ///
    /// Sets up the intrusive free list by writing next-pointers
    /// into each free slot.
    ///
    /// # Invariants
    /// - `base` must point to `obj_size * capacity` bytes of valid memory
    /// - Memory at `base` must be writable
    #[cold]
    fn init(&mut self, base: usize, obj_size: usize, capacity: usize) {
        self.base = base;
        self.obj_size = obj_size;
        self.capacity = capacity;
        self.allocated_count = 0;

        // Build intrusive free list
        for i in 0..capacity {
            let obj_addr = base + i * obj_size;
            let next_addr = if i + 1 < capacity {
                base + (i + 1) * obj_size
            } else {
                0 // null terminator
            };
            // SAFETY: obj_addr is within our slab page and properly aligned
            // (all slab sizes are powers of 2 >= 8). We write a next-pointer
            // into the free object.
            unsafe {
                ptr::write(obj_addr as *mut usize, next_addr);
            }
        }
        self.free_head = base as *mut usize;
    }

    /// Allocate one object from this slab.
    ///
    /// # Returns
    /// Pointer to the allocated object, or null if slab is full.
    #[inline(always)]
    fn alloc(&mut self) -> *mut u8 {
        if self.free_head.is_null() {
            return ptr::null_mut();
        }

        let result = self.free_head as *mut u8;
        // SAFETY: free_head is non-null and points to a valid free object
        // within our slab page. The first usize of a free object is the
        // next pointer.
        let next = unsafe { ptr::read(self.free_head) };
        self.free_head = next as *mut usize;
        self.allocated_count += 1;
        result
    }

    /// Deallocate an object back to this slab.
    ///
    /// # Arguments
    /// * `ptr` - Pointer to the object to free (must have been allocated from this slab)
    ///
    /// # Invariants
    /// The caller must ensure `ptr` was allocated from this slab and is not double-freed.
    #[inline(always)]
    fn dealloc(&mut self, ptr: *mut u8) {
        // Write current head as the next pointer of the freed object
        // SAFETY: ptr is a valid allocation from this slab (caller invariant).
        // We write the current free_head into it as the next pointer,
        // creating a valid free list link.
        unsafe {
            ptr::write(ptr as *mut usize, self.free_head as usize);
        }
        self.free_head = ptr as *mut usize;
        self.allocated_count -= 1;
    }

    /// Check if a pointer belongs to this slab.
    #[inline(always)]
    fn contains(&self, ptr: *mut u8) -> bool {
        let addr = ptr as usize;
        addr >= self.base && addr < self.base + self.obj_size * self.capacity
    }
}

/// Bump allocator for allocations > 512 bytes.
///
/// Deallocation is a no-op. This is acceptable because large
/// kernel allocations (page tables, init structures) are typically
/// never freed.
///
/// # Invariants
/// - `next` is always >= `start` and <= `end`
/// - `next` is always properly aligned (bumped up on each alloc)
struct BumpAllocator {
    /// Current allocation pointer.
    next: usize,
    /// Start of the bump region.
    start: usize,
    /// End of the bump region (exclusive).
    end: usize,
}

impl BumpAllocator {
    /// Allocate from the bump region with proper alignment.
    fn alloc(&mut self, layout: Layout) -> *mut u8 {
        let aligned = (self.next + layout.align() - 1) & !(layout.align() - 1);
        let new_next = aligned + layout.size();

        if new_next > self.end {
            return ptr::null_mut();
        }

        self.next = new_next;
        aligned as *mut u8
    }
}

/// Kernel heap allocator combining slab allocators for small sizes
/// and a bump allocator for large sizes.
///
/// # Invariants
/// - Protected by a spinlock for thread safety
/// - Dispatches by `layout.size()` to the correct slab or bump allocator
/// - All slab sizes are powers of 2 from 8 to 512
pub struct KernelAllocator {
    /// Slab pages for each size class.
    slabs: [SlabPage; NUM_SLAB_CLASSES],
    /// Bump allocator for sizes > 512.
    bump: BumpAllocator,
    /// Whether the allocator has been initialized.
    initialized: bool,
}

// SAFETY: KernelAllocator is only accessed behind spin::Mutex in LockedAllocator.
// Raw pointers here refer to kernel-managed heap regions and are not shared without locking.
unsafe impl Send for KernelAllocator {}

impl KernelAllocator {
    /// Create an uninitialized kernel allocator.
    const fn new() -> Self {
        KernelAllocator {
            slabs: [
                SlabPage { base: 0, obj_size: 0, capacity: 0, free_head: ptr::null_mut(), allocated_count: 0 },
                SlabPage { base: 0, obj_size: 0, capacity: 0, free_head: ptr::null_mut(), allocated_count: 0 },
                SlabPage { base: 0, obj_size: 0, capacity: 0, free_head: ptr::null_mut(), allocated_count: 0 },
                SlabPage { base: 0, obj_size: 0, capacity: 0, free_head: ptr::null_mut(), allocated_count: 0 },
                SlabPage { base: 0, obj_size: 0, capacity: 0, free_head: ptr::null_mut(), allocated_count: 0 },
                SlabPage { base: 0, obj_size: 0, capacity: 0, free_head: ptr::null_mut(), allocated_count: 0 },
                SlabPage { base: 0, obj_size: 0, capacity: 0, free_head: ptr::null_mut(), allocated_count: 0 },
            ],
            bump: BumpAllocator { next: 0, start: 0, end: 0 },
            initialized: false,
        }
    }

    /// Initialize the allocator with mapped heap memory.
    ///
    /// Must be called after heap pages are mapped.
    #[cold]
    fn initialize(&mut self) {
        let mut offset = 0usize;

        // Initialize each slab class with one page (4KB) each
        for i in 0..NUM_SLAB_CLASSES {
            let slab_page_size = SLAB_SIZES[i] * SLAB_COUNTS[i];
            let base = HEAP_START + offset;
            self.slabs[i].init(base, SLAB_SIZES[i], SLAB_COUNTS[i]);
            offset += slab_page_size;
        }

        // Remaining space goes to bump allocator
        self.bump.start = HEAP_START + offset;
        self.bump.next = self.bump.start;
        self.bump.end = HEAP_START + HEAP_SIZE;

        self.initialized = true;

        crate::println!("[HEAP] Slab allocator: {} classes ({} to {} bytes)",
            NUM_SLAB_CLASSES, SLAB_SIZES[0], SLAB_SIZES[NUM_SLAB_CLASSES - 1]);
        crate::println!("[HEAP] Bump allocator: {:#x}..{:#x} ({} bytes)",
            self.bump.start, self.bump.end, self.bump.end - self.bump.start);
    }

    /// Find the slab index for a given allocation size.
    #[inline(always)]
    fn slab_index_for_size(size: usize) -> Option<usize> {
        for i in 0..NUM_SLAB_CLASSES {
            if size <= SLAB_SIZES[i] {
                return Some(i);
            }
        }
        None
    }
}

/// Locked wrapper around KernelAllocator for GlobalAlloc trait.
pub struct LockedAllocator(Mutex<KernelAllocator>);

impl LockedAllocator {
    const fn new() -> Self {
        LockedAllocator(Mutex::new(KernelAllocator::new()))
    }
}

unsafe impl GlobalAlloc for LockedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let mut inner = self.0.lock();

        if !inner.initialized {
            return ptr::null_mut();
        }

        let size = layout.size().max(layout.align());

        // Try slab allocator first
        if let Some(idx) = KernelAllocator::slab_index_for_size(size) {
            let ptr = inner.slabs[idx].alloc();
            if !ptr.is_null() {
                return ptr;
            }
        }

        // Fall back to bump allocator
        inner.bump.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let mut inner = self.0.lock();

        if !inner.initialized {
            return;
        }

        let size = layout.size().max(layout.align());

        // Check if it belongs to a slab
        if let Some(idx) = KernelAllocator::slab_index_for_size(size) {
            if inner.slabs[idx].contains(ptr) {
                inner.slabs[idx].dealloc(ptr);
                return;
            }
        }

        // Bump allocator doesn't support deallocation — this is intentional.
        // Large kernel allocations (page tables, etc.) are never freed.
    }
}

#[global_allocator]
static ALLOCATOR: LockedAllocator = LockedAllocator::new();

/// Initialize the kernel heap.
///
/// Maps pages for the heap region and initializes the slab + bump allocator.
///
/// # Arguments
/// * `mapper` - Page table mapper for creating heap page mappings
/// * `frame_alloc` - Frame allocator for backing the heap pages
///
/// # Panics
/// Panics if mapping fails (frame allocator exhausted).
#[cold]
pub fn init(
    mapper: &mut super::paging::AxiomMapper,
    frame_alloc: &mut impl FrameAllocator<Size4KiB>,
) {
    let page_range = {
        let heap_start = VirtAddr::new(HEAP_START as u64);
        let heap_end = VirtAddr::new((HEAP_START + HEAP_SIZE - 1) as u64);
        let heap_start_page = Page::<Size4KiB>::containing_address(heap_start);
        let heap_end_page = Page::<Size4KiB>::containing_address(heap_end);
        Page::range_inclusive(heap_start_page, heap_end_page)
    };

    let flags = PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;

    let mut pages_mapped = 0u32;
    for page in page_range {
        let frame = match FrameAllocator::allocate_frame(frame_alloc) {
            Some(f) => f,
            None => {
                crate::println!("[HEAP] FATAL: Frame allocator exhausted after {} pages", pages_mapped);
                loop { x86_64::instructions::hlt(); }
            }
        };
        match mapper.map_page(page, frame, flags, frame_alloc) {
            Ok(()) => {}
            Err(e) => {
                crate::println!("[HEAP] FATAL: Failed to map heap page: {:?}", e);
                loop { x86_64::instructions::hlt(); }
            }
        }
        pages_mapped += 1;
    }

    crate::println!("[HEAP] Mapped {} pages at {:#x}..{:#x}",
        pages_mapped, HEAP_START, HEAP_START + HEAP_SIZE);

    // Initialize the allocator
    ALLOCATOR.0.lock().initialize();
}

// COMPLETE: src/memory/heap.rs | ~265 lines | key types: KernelAllocator, SlabPage, BumpAllocator, LockedAllocator
