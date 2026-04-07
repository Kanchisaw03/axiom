
pub mod frame;
pub mod paging;
pub mod heap;
pub mod tensor;

use bootloader::BootInfo;
use lazy_static::lazy_static;
use spin::Mutex;
use x86_64::VirtAddr;

use frame::BitmapFrameAllocator;
use paging::AxiomMapper;
use tensor::TensorAllocator;

/// Virtual base address for the tensor region.
const TENSOR_VIRT_BASE: u64 = 0x0000_1000_0000;
/// Fallback tensor reservation: 256MB (for small QEMU VMs).
const TENSOR_RESERVE_BYTES_SMALL: usize = 256 * 1024 * 1024;

lazy_static! {
    /// Global physical frame allocator.
    ///
    /// Protected by spinlock. Initialized during `memory::init()`.
    pub static ref FRAME_ALLOCATOR: Mutex<BitmapFrameAllocator> = {
        // Placeholder — will be replaced during init
        // We use a dummy that will be overwritten
        panic!("FRAME_ALLOCATOR accessed before memory::init()")
    };

    /// Global page table mapper.
    ///
    /// Protected by spinlock. Initialized during `memory::init()`.
    pub static ref MAPPER: Mutex<AxiomMapper> = {
        panic!("MAPPER accessed before memory::init()")
    };

    /// Global tensor allocator.
    ///
    /// Protected by spinlock. Initialized during `memory::init()`.
    pub static ref TENSOR_ALLOCATOR: Mutex<TensorAllocator> = {
        panic!("TENSOR_ALLOCATOR accessed before memory::init()")
    };
}

// We can't use lazy_static for things that need boot_info,
// so we use raw statics with Option and a spinlock wrapper.

static mut FRAME_ALLOC_STORAGE: Option<BitmapFrameAllocator> = None;
static mut MAPPER_STORAGE: Option<AxiomMapper> = None;
static mut TENSOR_ALLOC_STORAGE: Option<TensorAllocator> = None;

static FRAME_ALLOC_LOCK: Mutex<()> = Mutex::new(());
static MAPPER_LOCK: Mutex<()> = Mutex::new(());
static TENSOR_ALLOC_LOCK: Mutex<()> = Mutex::new(());

/// Access the global frame allocator.
///
/// # Panics
/// Panics if called before `memory::init()`.
pub fn with_frame_allocator<F, R>(f: F) -> R
where
    F: FnOnce(&mut BitmapFrameAllocator) -> R,
{
    let _lock = FRAME_ALLOC_LOCK.lock();
    // SAFETY: Protected by FRAME_ALLOC_LOCK spinlock.
    // Only one caller can access at a time.
    unsafe {
        match FRAME_ALLOC_STORAGE.as_mut() {
            Some(alloc) => f(alloc),
            None => {
                crate::println!("[MEMORY] FATAL: Frame allocator not initialized");
                loop { x86_64::instructions::hlt(); }
            }
        }
    }
}

/// Access the global mapper.
///
/// # Panics
/// Panics if called before `memory::init()`.
pub fn with_mapper<F, R>(f: F) -> R
where
    F: FnOnce(&mut AxiomMapper) -> R,
{
    let _lock = MAPPER_LOCK.lock();
    // SAFETY: Protected by MAPPER_LOCK spinlock.
    unsafe {
        match MAPPER_STORAGE.as_mut() {
            Some(mapper) => f(mapper),
            None => {
                crate::println!("[MEMORY] FATAL: Mapper not initialized");
                loop { x86_64::instructions::hlt(); }
            }
        }
    }
}

/// Access the global tensor allocator.
///
/// # Panics
/// Panics if called before `memory::init()`.
pub fn with_tensor_allocator<F, R>(f: F) -> R
where
    F: FnOnce(&mut TensorAllocator) -> R,
{
    let _lock = TENSOR_ALLOC_LOCK.lock();
    // SAFETY: Protected by TENSOR_ALLOC_LOCK spinlock.
    unsafe {
        match TENSOR_ALLOC_STORAGE.as_mut() {
            Some(alloc) => f(alloc),
            None => {
                crate::println!("[MEMORY] FATAL: Tensor allocator not initialized");
                loop { x86_64::instructions::hlt(); }
            }
        }
    }
}

/// Initialize the complete memory subsystem.
///
/// Must be called early in kernel_main, before any heap allocations
/// or tensor operations.
///
/// # Steps
/// 1. Initialize frame allocator from boot memory map
/// 2. Initialize page table mapper
/// 3. Map tensor region with 2MB huge pages
/// 4. Initialize kernel heap
/// 5. Initialize tensor allocator
///
/// # Arguments
/// * `boot_info` - Boot information from the bootloader
#[cold]
pub fn init(boot_info: &'static BootInfo) {
    // Bootloader maps physical memory at this virtual offset; required for safe
    // access to physical frames and page tables before higher-level allocators exist.
    let phys_mem_offset = VirtAddr::new(boot_info.physical_memory_offset);

    // Step 1: Frame allocator
    crate::println!("[MEMORY] Step 1: Initializing frame allocator...");
    crate::println!("[MEMORY]   Physical memory offset: {:#x}", phys_mem_offset.as_u64());

    // Try 4GB first, fall back to 256MB for small VMs
    let tensor_reserve = TENSOR_RESERVE_BYTES_SMALL; // Use small for 512M QEMU VM
    let frame_alloc = BitmapFrameAllocator::new(&boot_info.memory_map, tensor_reserve, phys_mem_offset);
    let tensor_phys_start = frame_alloc.tensor_phys_start();
    let tensor_size = frame_alloc.tensor_size_bytes();
    let stats = frame_alloc.stats();
    crate::println!("[MEMORY]   Total frames: {}, Free: {}, Tensor reserved: {}",
        stats.total_frames, stats.free_frames, stats.tensor_reserved_frames);

    // SAFETY: We are initializing global storage exactly once.
    // No other code can run concurrently at this point in boot.
    unsafe {
        FRAME_ALLOC_STORAGE = Some(frame_alloc);
    }

    // Step 2: Mapper
    crate::println!("[MEMORY] Step 2: Initializing page mapper...");
    let level_4_table = unsafe {
        // SAFETY: Called once during init. phys_mem_offset is valid
        // from the bootloader.
        paging::active_level_4_table(phys_mem_offset)
    };
    let mapper = unsafe {
        // SAFETY: phys_mem_offset is the correct offset.
        // level_4_table is the active table from CR3.
        AxiomMapper::new(phys_mem_offset, level_4_table)
    };

    // SAFETY: Single-threaded init.
    unsafe {
        MAPPER_STORAGE = Some(mapper);
    }

    // Step 3: Map tensor region with huge pages
    crate::println!("[MEMORY] Step 3: Mapping tensor region ({} MB)...",
        tensor_size / (1024 * 1024));

    if tensor_size > 0 {
        with_mapper(|mapper| {
            with_frame_allocator(|frame_alloc| {
                match mapper.map_tensor_region(
                    tensor_phys_start as u64,
                    tensor_size,
                    TENSOR_VIRT_BASE,
                    frame_alloc,
                ) {
                    Ok(pages) => {
                        crate::println!("[MEMORY]   Mapped {} pages for tensor region", pages);
                    }
                    Err(e) => {
                        crate::println!("[MEMORY] WARNING: Tensor mapping failed: {:?}", e);
                    }
                }
            });
        });
    }

    // Step 4: Initialize kernel heap
    crate::println!("[MEMORY] Step 4: Initializing kernel heap...");
    // Need to borrow both mapper and frame_alloc mutably
    let _lock_m = MAPPER_LOCK.lock();
    let _lock_f = FRAME_ALLOC_LOCK.lock();
    unsafe {
        // SAFETY: We hold both locks. Single-threaded init.
        if let (Some(mapper), Some(frame_alloc)) =
            (MAPPER_STORAGE.as_mut(), FRAME_ALLOC_STORAGE.as_mut())
        {
            heap::init(mapper, frame_alloc);
        }
    }
    drop(_lock_f);
    drop(_lock_m);

    crate::println!("[MEMORY]   Heap: {:#x}..{:#x} ({} KB)",
        heap::HEAP_START, heap::HEAP_START + heap::HEAP_SIZE,
        heap::HEAP_SIZE / 1024);

    // Step 5: Initialize tensor allocator
    crate::println!("[MEMORY] Step 5: Initializing tensor allocator...");
    let tensor_alloc = TensorAllocator::new(TENSOR_VIRT_BASE as usize, tensor_size);

    // SAFETY: Single-threaded init.
    unsafe {
        TENSOR_ALLOC_STORAGE = Some(tensor_alloc);
    }

    crate::println!("[MEMORY] Memory subsystem initialization complete.");
}

// COMPLETE: src/memory/mod.rs | ~195 lines | key types: FRAME_ALLOCATOR, MAPPER, TENSOR_ALLOCATOR, init
