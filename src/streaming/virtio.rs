use super::{AsyncReadHandle, ReadStatus, StorageError, WeightSource};
use x86_64::instructions::port::Port;
use x86_64::VirtAddr;

/// Size of one disk sector.
const SECTOR_SIZE: usize = 512;
/// Virtqueue size (number of descriptors).
const QUEUE_SIZE: usize = 256;

/// MMIO base address for virtio-blk on virt platforms.
const VIRTIO_MMIO_BASE: u64 = 0x10001000;

// Virtio MMIO register offsets
const VIRTIO_MAGIC: u64 = 0x000;
const VIRTIO_VERSION: u64 = 0x004;
const VIRTIO_DEVICE_ID: u64 = 0x008;
const VIRTIO_VENDOR_ID: u64 = 0x00C;
const VIRTIO_DEVICE_FEATURES: u64 = 0x010;
const VIRTIO_DEVICE_FEATURES_SEL: u64 = 0x014;
const VIRTIO_DRIVER_FEATURES: u64 = 0x020;
const VIRTIO_DRIVER_FEATURES_SEL: u64 = 0x024;
const VIRTIO_QUEUE_SEL: u64 = 0x030;
const VIRTIO_QUEUE_NUM_MAX: u64 = 0x034;
const VIRTIO_QUEUE_NUM: u64 = 0x038;
const VIRTIO_QUEUE_READY: u64 = 0x044;
const VIRTIO_QUEUE_NOTIFY: u64 = 0x050;
const VIRTIO_STATUS: u64 = 0x070;
const VIRTIO_QUEUE_DESC_LOW: u64 = 0x080;
const VIRTIO_QUEUE_DESC_HIGH: u64 = 0x084;
const VIRTIO_QUEUE_DRIVER_LOW: u64 = 0x090;
const VIRTIO_QUEUE_DRIVER_HIGH: u64 = 0x094;
const VIRTIO_QUEUE_DEVICE_LOW: u64 = 0x0A0;
const VIRTIO_QUEUE_DEVICE_HIGH: u64 = 0x0A4;

// Legacy virtio-pci config I/O ports and offsets
const PCI_CONFIG_ADDRESS: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

const VIRTIO_PCI_HOST_FEATURES: u16 = 0x00;
const VIRTIO_PCI_GUEST_FEATURES: u16 = 0x04;
const VIRTIO_PCI_QUEUE_PFN: u16 = 0x08;
const VIRTIO_PCI_QUEUE_NUM: u16 = 0x0C;
const VIRTIO_PCI_QUEUE_SEL: u16 = 0x0E;
const VIRTIO_PCI_QUEUE_NOTIFY: u16 = 0x10;
const VIRTIO_PCI_STATUS: u16 = 0x12;
const VIRTIO_PCI_ISR: u16 = 0x13;

// Virtio status bits
const STATUS_ACKNOWLEDGE: u8 = 1;
const STATUS_DRIVER: u8 = 2;
const STATUS_DRIVER_OK: u8 = 4;
const STATUS_FEATURES_OK: u8 = 8;
const STATUS_FAILED: u8 = 128;

// Virtio-blk request types
const VIRTIO_BLK_T_IN: u32 = 0; // Read

/// Virtqueue descriptor entry.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VirtqDesc {
    /// Physical address of the buffer.
    pub addr: u64,
    /// Length of the buffer in bytes.
    pub len: u32,
    /// Flags (NEXT, WRITE, INDIRECT).
    pub flags: u16,
    /// Index of the next descriptor.
    pub next: u16,
}

const _: () = assert!(core::mem::size_of::<VirtqDesc>() == 16);

/// Available ring (driver -> device).
#[repr(C)]
pub struct VirtqAvail {
    pub flags: u16,
    pub idx: u16,
    pub ring: [u16; QUEUE_SIZE],
    /// Present in virtqueue layout even if event idx is not negotiated.
    pub used_event: u16,
}

/// Used ring element (device -> driver).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VirtqUsedElem {
    pub id: u32,
    pub len: u32,
}

const _: () = assert!(core::mem::size_of::<VirtqUsedElem>() == 8);

/// Used ring (device -> driver).
#[repr(C)]
pub struct VirtqUsed {
    pub flags: u16,
    pub idx: u16,
    pub ring: [VirtqUsedElem; QUEUE_SIZE],
    /// Present in virtqueue layout even if event idx is not negotiated.
    pub avail_event: u16,
}

/// Virtio-blk request header.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct VirtioBlkReqHeader {
    pub type_: u32,
    pub _reserved: u32,
    pub sector: u64,
}

const _: () = assert!(core::mem::size_of::<VirtioBlkReqHeader>() == 16);

const fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

const DESC_BYTES: usize = core::mem::size_of::<VirtqDesc>() * QUEUE_SIZE;
const AVAIL_BYTES: usize = core::mem::size_of::<VirtqAvail>();
const USED_OFFSET: usize = align_up(DESC_BYTES + AVAIL_BYTES, 4096);
const AVAIL_PAD_BYTES: usize = USED_OFFSET - (DESC_BYTES + AVAIL_BYTES);

// Static storage for virtio queues. For legacy virtio-pci, the used ring must be
// 4K-aligned relative to queue base, so we keep explicit padding.
#[repr(C, align(4096))]
struct QueueStorage {
    descs: [VirtqDesc; QUEUE_SIZE],
    avail: VirtqAvail,
    avail_pad: [u8; AVAIL_PAD_BYTES],
    used: VirtqUsed,
    req_headers: [VirtioBlkReqHeader; QUEUE_SIZE],
    status_bytes: [u8; QUEUE_SIZE],
}

static mut QUEUE: QueueStorage = QueueStorage {
    descs: [VirtqDesc {
        addr: 0,
        len: 0,
        flags: 0,
        next: 0,
    }; QUEUE_SIZE],
    avail: VirtqAvail {
        flags: 0,
        idx: 0,
        ring: [0; QUEUE_SIZE],
        used_event: 0,
    },
    avail_pad: [0; AVAIL_PAD_BYTES],
    used: VirtqUsed {
        flags: 0,
        idx: 0,
        ring: [VirtqUsedElem { id: 0, len: 0 }; QUEUE_SIZE],
        avail_event: 0,
    },
    req_headers: [VirtioBlkReqHeader {
        type_: 0,
        _reserved: 0,
        sector: 0,
    }; QUEUE_SIZE],
    status_bytes: [0; QUEUE_SIZE],
};

static mut DMA_BOUNCE: [u8; SECTOR_SIZE] = [0; SECTOR_SIZE];

#[derive(Clone, Copy)]
enum Transport {
    Mmio { base: *mut u32 },
    PciLegacy { io_base: u16 },
}

#[derive(Clone, Copy)]
struct PendingRead {
    handle: AsyncReadHandle,
    // None means read completed synchronously and should report complete on poll.
    desc_head: Option<u16>,
    bytes_total: usize,
}

/// QEMU virtio-blk backend.
///
/// Supports:
/// - virtio-mmio transport (e.g. virt machines)
/// - legacy virtio-pci transport (x86 PC with transitional device)
pub struct QemuVirtioBackend {
    transport: Transport,
    initialized: bool,
    next_desc: u16,
    last_used_idx: u16,
    next_handle: u32,
    queue_size: u16,
    pending_read: Option<PendingRead>,
}

impl QemuVirtioBackend {
    /// Initialize a backend using the first supported transport.
    #[cold]
    pub fn new() -> Self {
        let mmio_base = VIRTIO_MMIO_BASE as *mut u32;
        let mmio_magic = Self::mmio_read(mmio_base, VIRTIO_MAGIC);

        if mmio_magic == 0x74726976 {
            return Self::init_mmio(mmio_base);
        }

        crate::println!(
            "[VIRTIO] MMIO transport unavailable (magic={:#x}), trying PCI legacy...",
            mmio_magic
        );

        if let Some(io_base) = Self::find_legacy_block_device_io_base() {
            return Self::init_pci_legacy(io_base);
        }

        crate::println!("[VIRTIO] FATAL: No supported virtio-blk transport found");
        loop {
            x86_64::instructions::hlt();
        }
    }

    #[cold]
    fn init_mmio(mmio_base: *mut u32) -> Self {
        Self::reset_queue_state();

        let version = Self::mmio_read(mmio_base, VIRTIO_VERSION);
        if version != 2 {
            crate::println!(
                "[VIRTIO] WARNING: MMIO version {} (expected 2), trying anyway",
                version
            );
        }

        let device_id = Self::mmio_read(mmio_base, VIRTIO_DEVICE_ID);
        if device_id != 2 {
            crate::println!("[VIRTIO] FATAL: MMIO device id {} is not block", device_id);
            loop {
                x86_64::instructions::hlt();
            }
        }

        let vendor_id = Self::mmio_read(mmio_base, VIRTIO_VENDOR_ID);
        crate::println!(
            "[VIRTIO] Found MMIO virtio-blk: version={} vendor={:#x}",
            version,
            vendor_id
        );

        Self::mmio_write(mmio_base, VIRTIO_STATUS, STATUS_ACKNOWLEDGE as u32);
        Self::mmio_write(
            mmio_base,
            VIRTIO_STATUS,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER) as u32,
        );

        Self::mmio_write(mmio_base, VIRTIO_DEVICE_FEATURES_SEL, 0);
        let features = Self::mmio_read(mmio_base, VIRTIO_DEVICE_FEATURES);
        crate::println!("[VIRTIO] MMIO features: {:#x}", features);

        Self::mmio_write(mmio_base, VIRTIO_DRIVER_FEATURES_SEL, 0);
        Self::mmio_write(mmio_base, VIRTIO_DRIVER_FEATURES, 0);
        Self::mmio_write(
            mmio_base,
            VIRTIO_STATUS,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK) as u32,
        );

        let status = Self::mmio_read(mmio_base, VIRTIO_STATUS) as u8;
        if (status & STATUS_FEATURES_OK) == 0 {
            crate::println!("[VIRTIO] FATAL: MMIO device rejected features");
            loop {
                x86_64::instructions::hlt();
            }
        }

        Self::mmio_write(mmio_base, VIRTIO_QUEUE_SEL, 0);
        let max_queue = Self::mmio_read(mmio_base, VIRTIO_QUEUE_NUM_MAX) as usize;
        let queue_size = max_queue.min(QUEUE_SIZE) as u16;
        if queue_size == 0 {
            crate::println!("[VIRTIO] FATAL: MMIO reports queue size 0");
            loop {
                x86_64::instructions::hlt();
            }
        }
        Self::mmio_write(mmio_base, VIRTIO_QUEUE_NUM, queue_size as u32);

        let (_, desc_phys, avail_phys, used_phys) = match Self::queue_phys_addrs() {
            Some(addrs) => addrs,
            None => {
                crate::println!("[VIRTIO] FATAL: Could not translate queue addresses");
                loop {
                    x86_64::instructions::hlt();
                }
            }
        };

        Self::mmio_write(mmio_base, VIRTIO_QUEUE_DESC_LOW, desc_phys as u32);
        Self::mmio_write(mmio_base, VIRTIO_QUEUE_DESC_HIGH, (desc_phys >> 32) as u32);
        Self::mmio_write(mmio_base, VIRTIO_QUEUE_DRIVER_LOW, avail_phys as u32);
        Self::mmio_write(mmio_base, VIRTIO_QUEUE_DRIVER_HIGH, (avail_phys >> 32) as u32);
        Self::mmio_write(mmio_base, VIRTIO_QUEUE_DEVICE_LOW, used_phys as u32);
        Self::mmio_write(mmio_base, VIRTIO_QUEUE_DEVICE_HIGH, (used_phys >> 32) as u32);
        Self::mmio_write(mmio_base, VIRTIO_QUEUE_READY, 1);

        Self::mmio_write(
            mmio_base,
            VIRTIO_STATUS,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK | STATUS_DRIVER_OK) as u32,
        );

        let final_status = Self::mmio_read(mmio_base, VIRTIO_STATUS) as u8;
        if (final_status & STATUS_FAILED) != 0 {
            crate::println!(
                "[VIRTIO] FATAL: MMIO device has FAILED status: {:#x}",
                final_status
            );
            loop {
                x86_64::instructions::hlt();
            }
        }

        crate::println!("[VIRTIO] MMIO transport initialized (queue_size={})", queue_size);

        QemuVirtioBackend {
            transport: Transport::Mmio { base: mmio_base },
            initialized: true,
            next_desc: 0,
            last_used_idx: 0,
            next_handle: 1,
            queue_size,
            pending_read: None,
        }
    }

    #[cold]
    fn init_pci_legacy(io_base: u16) -> Self {
        Self::reset_queue_state();

        // Reset status
        Self::io_write_u8(io_base + VIRTIO_PCI_STATUS, 0);

        // ACKNOWLEDGE | DRIVER
        Self::io_write_u8(io_base + VIRTIO_PCI_STATUS, STATUS_ACKNOWLEDGE);
        Self::io_write_u8(io_base + VIRTIO_PCI_STATUS, STATUS_ACKNOWLEDGE | STATUS_DRIVER);

        let features = Self::io_read_u32(io_base + VIRTIO_PCI_HOST_FEATURES);
        crate::println!("[VIRTIO] Legacy PCI features: {:#x}", features);

        // Minimal feature set (none)
        Self::io_write_u32(io_base + VIRTIO_PCI_GUEST_FEATURES, 0);

        // Queue 0
        Self::io_write_u16(io_base + VIRTIO_PCI_QUEUE_SEL, 0);
        let max_queue = Self::io_read_u16(io_base + VIRTIO_PCI_QUEUE_NUM) as usize;
        let queue_size = max_queue.min(QUEUE_SIZE) as u16;
        if queue_size == 0 {
            crate::println!("[VIRTIO] FATAL: Legacy PCI queue size is 0");
            loop {
                x86_64::instructions::hlt();
            }
        }

        let (queue_base_phys, _, _, _) = match Self::queue_phys_addrs() {
            Some(addrs) => addrs,
            None => {
                crate::println!("[VIRTIO] FATAL: Could not translate queue base physical address");
                loop {
                    x86_64::instructions::hlt();
                }
            }
        };

        if (queue_base_phys & 0xfff) != 0 {
            crate::println!(
                "[VIRTIO] FATAL: Legacy queue base not 4K-aligned: {:#x}",
                queue_base_phys
            );
            loop {
                x86_64::instructions::hlt();
            }
        }

        Self::io_write_u32(io_base + VIRTIO_PCI_QUEUE_PFN, (queue_base_phys >> 12) as u32);

        crate::println!(
            "[VIRTIO] Legacy queue base phys={:#x} pfn={:#x}",
            queue_base_phys,
            (queue_base_phys >> 12)
        );

        // DRIVER_OK
        Self::io_write_u8(
            io_base + VIRTIO_PCI_STATUS,
            STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_DRIVER_OK,
        );

        crate::println!(
            "[VIRTIO] Legacy PCI transport initialized (io_base={:#x}, queue_size={})",
            io_base,
            queue_size
        );

        QemuVirtioBackend {
            transport: Transport::PciLegacy { io_base },
            initialized: true,
            next_desc: 0,
            last_used_idx: 0,
            next_handle: 1,
            queue_size,
            pending_read: None,
        }
    }

    #[inline(always)]
    fn mmio_read(base: *mut u32, offset: u64) -> u32 {
        unsafe { core::ptr::read_volatile((base as *const u8).add(offset as usize) as *const u32) }
    }

    #[inline(always)]
    fn mmio_write(base: *mut u32, offset: u64, value: u32) {
        unsafe { core::ptr::write_volatile((base as *mut u8).add(offset as usize) as *mut u32, value) }
    }

    #[inline(always)]
    fn io_read_u8(port: u16) -> u8 {
        unsafe {
            let mut p = Port::<u8>::new(port);
            p.read()
        }
    }

    #[inline(always)]
    fn io_write_u8(port: u16, value: u8) {
        unsafe {
            let mut p = Port::<u8>::new(port);
            p.write(value);
        }
    }

    #[inline(always)]
    fn io_read_u16(port: u16) -> u16 {
        unsafe {
            let mut p = Port::<u16>::new(port);
            p.read()
        }
    }

    #[inline(always)]
    fn io_write_u16(port: u16, value: u16) {
        unsafe {
            let mut p = Port::<u16>::new(port);
            p.write(value);
        }
    }

    #[inline(always)]
    fn io_read_u32(port: u16) -> u32 {
        unsafe {
            let mut p = Port::<u32>::new(port);
            p.read()
        }
    }

    #[inline(always)]
    fn io_write_u32(port: u16, value: u32) {
        unsafe {
            let mut p = Port::<u32>::new(port);
            p.write(value);
        }
    }

    #[inline(always)]
    fn pci_config_read_u32(bus: u8, slot: u8, func: u8, offset: u8) -> u32 {
        let address = 0x8000_0000u32
            | ((bus as u32) << 16)
            | ((slot as u32) << 11)
            | ((func as u32) << 8)
            | ((offset as u32) & 0xFC);

        Self::io_write_u32(PCI_CONFIG_ADDRESS, address);
        Self::io_read_u32(PCI_CONFIG_DATA)
    }

    #[inline(always)]
    fn pci_config_write_u32(bus: u8, slot: u8, func: u8, offset: u8, value: u32) {
        let address = 0x8000_0000u32
            | ((bus as u32) << 16)
            | ((slot as u32) << 11)
            | ((func as u32) << 8)
            | ((offset as u32) & 0xFC);

        Self::io_write_u32(PCI_CONFIG_ADDRESS, address);
        Self::io_write_u32(PCI_CONFIG_DATA, value);
    }

    #[cold]
    fn find_legacy_block_device_io_base() -> Option<u16> {
        for slot in 0u8..32u8 {
            let id = Self::pci_config_read_u32(0, slot, 0, 0x00);
            let vendor = (id & 0xFFFF) as u16;
            if vendor == 0xFFFF {
                continue;
            }

            let device = ((id >> 16) & 0xFFFF) as u16;
            if vendor != 0x1AF4 {
                continue;
            }

            // 0x1001: legacy virtio-blk, 0x1042: modern virtio-blk
            if device != 0x1001 && device != 0x1042 {
                continue;
            }

            let bar0 = Self::pci_config_read_u32(0, slot, 0, 0x10);
            if (bar0 & 1) == 0 {
                // Not an I/O BAR, not usable for legacy path.
                continue;
            }

            let io_base = (bar0 & 0xFFFC) as u16;
            if io_base == 0 {
                continue;
            }

            // Enable I/O space + bus mastering in command register.
            let cmd_status = Self::pci_config_read_u32(0, slot, 0, 0x04);
            let cmd = (cmd_status & 0xFFFF) as u16;
            let new_cmd = cmd | 0x0001 | 0x0004;
            if new_cmd != cmd {
                let new_val = (cmd_status & 0xFFFF_0000) | (new_cmd as u32);
                Self::pci_config_write_u32(0, slot, 0, 0x04, new_val);
            }

            crate::println!(
                "[VIRTIO] Found virtio-blk PCI device: slot={} device={:#x} io_base={:#x}",
                slot,
                device,
                io_base
            );

            return Some(io_base);
        }

        None
    }

    #[inline(always)]
    fn virt_to_phys(virt: u64) -> Option<u64> {
        crate::memory::with_mapper(|mapper| {
            mapper
                .translate_addr(VirtAddr::new(virt))
                .map(|phys| phys.as_u64())
        })
    }

    #[inline(always)]
    fn ptr_to_phys<T>(ptr: *const T) -> Option<u64> {
        Self::virt_to_phys(ptr as u64)
    }

    fn queue_phys_addrs() -> Option<(u64, u64, u64, u64)> {
        let queue_base_virt = unsafe { &QUEUE as *const QueueStorage as u64 };
        let desc_virt = unsafe { QUEUE.descs.as_ptr() as u64 };
        let avail_virt = unsafe { &QUEUE.avail as *const VirtqAvail as u64 };
        let used_virt = unsafe { &QUEUE.used as *const VirtqUsed as u64 };

        Some((
            Self::virt_to_phys(queue_base_virt)?,
            Self::virt_to_phys(desc_virt)?,
            Self::virt_to_phys(avail_virt)?,
            Self::virt_to_phys(used_virt)?,
        ))
    }

    fn reset_queue_state() {
        unsafe {
            QUEUE.avail.flags = 0;
            QUEUE.avail.idx = 0;
            QUEUE.avail.used_event = 0;
            QUEUE.used.flags = 0;
            QUEUE.used.idx = 0;
            QUEUE.used.avail_event = 0;

            for i in 0..QUEUE_SIZE {
                QUEUE.descs[i] = VirtqDesc {
                    addr: 0,
                    len: 0,
                    flags: 0,
                    next: 0,
                };
                QUEUE.used.ring[i] = VirtqUsedElem { id: 0, len: 0 };
                QUEUE.req_headers[i] = VirtioBlkReqHeader {
                    type_: 0,
                    _reserved: 0,
                    sector: 0,
                };
                QUEUE.status_bytes[i] = 0;
            }
        }
    }

    #[inline(always)]
    fn notify_queue(&self) {
        match self.transport {
            Transport::Mmio { base } => Self::mmio_write(base, VIRTIO_QUEUE_NOTIFY, 0),
            Transport::PciLegacy { io_base } => Self::io_write_u16(io_base + VIRTIO_PCI_QUEUE_NOTIFY, 0),
        }
    }

    fn submit_read_request(
        &mut self,
        sector: u64,
        data_phys: u64,
        data_len: usize,
    ) -> Result<u16, StorageError> {
        if !self.initialized {
            return Err(StorageError::NotInitialized);
        }
        if self.queue_size < 3 {
            return Err(StorageError::DeviceError {
                kind: "virtqueue too small",
            });
        }
        if data_len > u32::MAX as usize {
            return Err(StorageError::InvalidRange {
                offset: sector * SECTOR_SIZE as u64,
                size: data_len,
                max_offset: u32::MAX as u64,
            });
        }

        let ring_size = self.queue_size as usize;
        let desc_idx = (self.next_desc as usize) % ring_size;
        self.next_desc = ((self.next_desc as usize + 3) % ring_size) as u16;
        let data_desc = (desc_idx + 1) % ring_size;
        let status_desc = (desc_idx + 2) % ring_size;

        unsafe {
            QUEUE.req_headers[desc_idx] = VirtioBlkReqHeader {
                type_: VIRTIO_BLK_T_IN,
                _reserved: 0,
                sector,
            };

            let header_phys = match Self::ptr_to_phys(&QUEUE.req_headers[desc_idx] as *const _) {
                Some(p) => p,
                None => {
                    return Err(StorageError::DeviceError {
                        kind: "header virt->phys translation failed",
                    });
                }
            };

            QUEUE.status_bytes[desc_idx] = 0xFF;
            let status_phys = match Self::ptr_to_phys(&QUEUE.status_bytes[desc_idx] as *const u8) {
                Some(p) => p,
                None => {
                    return Err(StorageError::DeviceError {
                        kind: "status virt->phys translation failed",
                    });
                }
            };

            QUEUE.descs[desc_idx] = VirtqDesc {
                addr: header_phys,
                len: core::mem::size_of::<VirtioBlkReqHeader>() as u32,
                flags: 1, // NEXT
                next: data_desc as u16,
            };

            QUEUE.descs[data_desc] = VirtqDesc {
                addr: data_phys,
                len: data_len as u32,
                flags: 1 | 2, // NEXT | WRITE
                next: status_desc as u16,
            };

            QUEUE.descs[status_desc] = VirtqDesc {
                addr: status_phys,
                len: 1,
                flags: 2, // WRITE
                next: 0,
            };

            let avail_idx = QUEUE.avail.idx;
            QUEUE.avail.ring[(avail_idx as usize) % ring_size] = desc_idx as u16;
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            QUEUE.avail.idx = avail_idx.wrapping_add(1);
        }

        self.notify_queue();
        Ok(desc_idx as u16)
    }

    fn wait_for_pending_completion(&mut self) -> Result<(), StorageError> {
        let handle = match self.pending_read {
            Some(p) => p.handle,
            None => return Ok(()),
        };

        loop {
            match <Self as WeightSource>::poll_completion(self, handle) {
                ReadStatus::Pending => core::hint::spin_loop(),
                ReadStatus::Complete { .. } => return Ok(()),
                ReadStatus::Failed { .. } => {
                    return Err(StorageError::DeviceError {
                        kind: "pending async read failed",
                    });
                }
            }
        }
    }

    /// Submit a read request and wait for completion.
    fn read_sectors(&mut self, start_sector: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        if !self.initialized {
            return Err(StorageError::NotInitialized);
        }
        if self.queue_size < 3 {
            return Err(StorageError::DeviceError {
                kind: "virtqueue too small",
            });
        }

        let ring_size = self.queue_size as usize;
        let num_sectors = (buf.len() + SECTOR_SIZE - 1) / SECTOR_SIZE;
        let mut total_read = 0usize;

        for s in 0..num_sectors {
            let sector = start_sector + s as u64;
            let buf_offset = s * SECTOR_SIZE;
            let read_len = (buf.len() - buf_offset).min(SECTOR_SIZE);

            let desc_idx = (self.next_desc as usize) % ring_size;
            self.next_desc = ((self.next_desc as usize + 3) % ring_size) as u16;
            let data_desc = (desc_idx + 1) % ring_size;
            let status_desc = (desc_idx + 2) % ring_size;

            unsafe {
                QUEUE.req_headers[desc_idx] = VirtioBlkReqHeader {
                    type_: VIRTIO_BLK_T_IN,
                    _reserved: 0,
                    sector,
                };

                let header_phys = match Self::ptr_to_phys(&QUEUE.req_headers[desc_idx] as *const _) {
                    Some(p) => p,
                    None => {
                        return Err(StorageError::DeviceError {
                            kind: "header virt->phys translation failed",
                        });
                    }
                };

                let data_phys = match Self::ptr_to_phys(DMA_BOUNCE.as_ptr()) {
                    Some(p) => p,
                    None => {
                        return Err(StorageError::DeviceError {
                            kind: "buffer virt->phys translation failed",
                        });
                    }
                };

                QUEUE.status_bytes[desc_idx] = 0xFF;
                let status_phys = match Self::ptr_to_phys(&QUEUE.status_bytes[desc_idx] as *const u8) {
                    Some(p) => p,
                    None => {
                        return Err(StorageError::DeviceError {
                            kind: "status virt->phys translation failed",
                        });
                    }
                };

                QUEUE.descs[desc_idx] = VirtqDesc {
                    addr: header_phys,
                    len: core::mem::size_of::<VirtioBlkReqHeader>() as u32,
                    flags: 1, // NEXT
                    next: data_desc as u16,
                };

                QUEUE.descs[data_desc] = VirtqDesc {
                    addr: data_phys,
                    len: SECTOR_SIZE as u32,
                    flags: 1 | 2, // NEXT | WRITE
                    next: status_desc as u16,
                };

                QUEUE.descs[status_desc] = VirtqDesc {
                    addr: status_phys,
                    len: 1,
                    flags: 2, // WRITE
                    next: 0,
                };

                if sector == 0 {
                    crate::println!(
                        "[VIRTIO] First req: head={} hdr={:#x} data={:#x} status={:#x}",
                        desc_idx,
                        header_phys,
                        data_phys,
                        status_phys
                    );
                }

                let avail_idx = QUEUE.avail.idx;
                QUEUE.avail.ring[(avail_idx as usize) % ring_size] = desc_idx as u16;

                core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
                QUEUE.avail.idx = avail_idx.wrapping_add(1);
            }

            self.notify_queue();

            let mut spin_count = 0u32;
            loop {
                let used_idx = unsafe { core::ptr::read_volatile(&QUEUE.used.idx as *const u16) };
                if used_idx != self.last_used_idx {
                    self.last_used_idx = used_idx;

                    if let Transport::PciLegacy { io_base } = self.transport {
                        // Reading ISR acknowledges legacy interrupts; harmless in polling mode.
                        let _ = Self::io_read_u8(io_base + VIRTIO_PCI_ISR);
                    }

                    break;
                }

                spin_count = spin_count.wrapping_add(1);
                if spin_count > 10_000_000 {
                    match self.transport {
                        Transport::Mmio { base } => {
                            let dev_status = Self::mmio_read(base, VIRTIO_STATUS) as u8;
                            crate::println!(
                                "[VIRTIO] MMIO timeout: sector={} avail_idx={} used_idx={} dev_status={:#x}",
                                sector,
                                unsafe { QUEUE.avail.idx },
                                unsafe { QUEUE.used.idx },
                                dev_status
                            );
                        }
                        Transport::PciLegacy { io_base } => {
                            let dev_status = Self::io_read_u8(io_base + VIRTIO_PCI_STATUS);
                            let isr = Self::io_read_u8(io_base + VIRTIO_PCI_ISR);
                            crate::println!(
                                "[VIRTIO] PCI timeout: sector={} avail_idx={} used_idx={} dev_status={:#x} isr={:#x}",
                                sector,
                                unsafe { QUEUE.avail.idx },
                                unsafe { QUEUE.used.idx },
                                dev_status,
                                isr
                            );
                        }
                    }
                    return Err(StorageError::ReadFailed {
                        sector,
                        device_status: 0xFF,
                    });
                }
                core::hint::spin_loop();
            }

            let status = unsafe { core::ptr::read_volatile(&QUEUE.status_bytes[desc_idx] as *const u8) };
            if status != 0 {
                crate::println!(
                    "[VIRTIO] Request failed: sector={} status={:#x} used_idx={} desc_head={}",
                    sector,
                    status,
                    unsafe { QUEUE.used.idx },
                    desc_idx
                );
                return Err(StorageError::ReadFailed {
                    sector,
                    device_status: status,
                });
            }

            unsafe {
                let src = &DMA_BOUNCE[..read_len];
                buf[buf_offset..buf_offset + read_len].copy_from_slice(src);
            }

            total_read += read_len;
        }

        Ok(total_read)
    }
}

impl WeightSource for QemuVirtioBackend {
    fn read_bytes(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        if self.pending_read.is_some() {
            self.wait_for_pending_completion()?;
        }

        let start_sector = offset / SECTOR_SIZE as u64;
        let sector_offset = (offset % SECTOR_SIZE as u64) as usize;

        if sector_offset == 0 && buf.len() % SECTOR_SIZE == 0 {
            self.read_sectors(start_sector, buf)
        } else {
            let mut total_read = 0usize;
            let mut remaining = buf.len();
            let mut buf_pos = 0usize;
            let mut current_sector = start_sector;
            let mut in_sector_offset = sector_offset;

            while remaining > 0 {
                let mut sector_buf = [0u8; SECTOR_SIZE];
                self.read_sectors(current_sector, &mut sector_buf)?;

                let copy_len = (SECTOR_SIZE - in_sector_offset).min(remaining);
                buf[buf_pos..buf_pos + copy_len]
                    .copy_from_slice(&sector_buf[in_sector_offset..in_sector_offset + copy_len]);

                total_read += copy_len;
                buf_pos += copy_len;
                remaining -= copy_len;
                current_sector += 1;
                in_sector_offset = 0;
            }

            Ok(total_read)
        }
    }

    fn read_async(&mut self, offset: u64, buf: &mut [u8]) -> Result<AsyncReadHandle, StorageError> {
        if self.pending_read.is_some() {
            return Err(StorageError::DeviceError {
                kind: "async read already in flight",
            });
        }

        let handle = AsyncReadHandle(self.next_handle);
        self.next_handle = self.next_handle.wrapping_add(1);

        if buf.is_empty() {
            self.pending_read = Some(PendingRead {
                handle,
                desc_head: None,
                bytes_total: 0,
            });
            return Ok(handle);
        }

        let is_aligned = (offset % SECTOR_SIZE as u64) == 0 && (buf.len() % SECTOR_SIZE) == 0;
        if !is_aligned {
            let _ = self.read_bytes(offset, buf)?;
            self.pending_read = Some(PendingRead {
                handle,
                desc_head: None,
                bytes_total: buf.len(),
            });
            return Ok(handle);
        }

        let data_phys = match Self::ptr_to_phys(buf.as_ptr()) {
            Some(p) => p,
            None => {
                let _ = self.read_bytes(offset, buf)?;
                self.pending_read = Some(PendingRead {
                    handle,
                    desc_head: None,
                    bytes_total: buf.len(),
                });
                return Ok(handle);
            }
        };

        let start_sector = offset / SECTOR_SIZE as u64;
        let desc_head = self.submit_read_request(start_sector, data_phys, buf.len())?;

        self.pending_read = Some(PendingRead {
            handle,
            desc_head: Some(desc_head),
            bytes_total: buf.len(),
        });

        Ok(handle)
    }

    fn poll_completion(&mut self, handle: AsyncReadHandle) -> ReadStatus {
        let pending = match self.pending_read {
            Some(p) => p,
            None => {
                return ReadStatus::Failed { error_code: 0xFE };
            }
        };

        if pending.handle != handle {
            return ReadStatus::Failed { error_code: 0xFD };
        }

        if pending.desc_head.is_none() {
            self.pending_read = None;
            return ReadStatus::Complete {
                bytes_read: pending.bytes_total,
            };
        }

        let used_idx = unsafe { core::ptr::read_volatile(&QUEUE.used.idx as *const u16) };
        if used_idx == self.last_used_idx {
            return ReadStatus::Pending;
        }

        self.last_used_idx = used_idx;
        if let Transport::PciLegacy { io_base } = self.transport {
            // Reading ISR acknowledges legacy interrupts; harmless in polling mode.
            let _ = Self::io_read_u8(io_base + VIRTIO_PCI_ISR);
        }

        let desc_head = pending.desc_head.unwrap_or(0) as usize;
        let status = unsafe { core::ptr::read_volatile(&QUEUE.status_bytes[desc_head] as *const u8) };
        self.pending_read = None;

        if status != 0 {
            return ReadStatus::Failed { error_code: status };
        }

        ReadStatus::Complete {
            bytes_read: pending.bytes_total,
        }
    }

    fn backend_name(&self) -> &'static str {
        match self.transport {
            Transport::Mmio { .. } => "QEMU virtio-blk (MMIO)",
            Transport::PciLegacy { .. } => "QEMU virtio-blk (PCI legacy)",
        }
    }
}
