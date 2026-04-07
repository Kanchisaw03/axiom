
pub mod virtio;
pub mod prefetch;

use spin::Mutex;

/// Async read handle returned by non-blocking I/O.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsyncReadHandle(pub u32);

/// Status of an asynchronous read operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadStatus {
    /// The read is still in progress.
    Pending,
    /// The read completed successfully.
    Complete {
        /// Number of bytes read.
        bytes_read: usize,
    },
    /// The read failed.
    Failed {
        /// Error code from the device.
        error_code: u8,
    },
}

/// Storage backend error.
#[derive(Debug, Clone, Copy)]
pub enum StorageError {
    /// Device not initialized.
    NotInitialized,
    /// Read operation failed.
    ReadFailed {
        /// Sector that failed.
        sector: u64,
        /// Device status byte.
        device_status: u8,
    },
    /// Invalid offset or size.
    InvalidRange {
        /// Requested offset.
        offset: u64,
        /// Requested size.
        size: usize,
        /// Maximum valid offset.
        max_offset: u64,
    },
    /// Device reported an error.
    DeviceError {
        /// Error description.
        kind: &'static str,
    },
    /// Manifest magic number mismatch.
    InvalidManifest {
        /// Expected magic bytes.
        expected: [u8; 8],
        /// Actual magic bytes.
        actual: [u8; 8],
    },
}

/// Trait for reading model weights from a storage backend.
///
/// Implemented by QemuVirtioBackend (QEMU virtio-blk).
/// The real_nvme backend is feature-gated and never default.
///
/// # Invariants
/// - All reads go through this trait — never direct disk access
/// - The qemu_virtio backend talks only to QEMU's emulated device
/// - Implementations must handle sector alignment internally
pub trait WeightSource {
    /// Read bytes synchronously from the given offset.
    ///
    /// # Arguments
    /// * `offset` - Byte offset into the weight image
    /// * `buf` - Buffer to read into
    ///
    /// # Returns
    /// Number of bytes read, or an error.
    fn read_bytes(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError>;

    /// Start an asynchronous read.
    ///
    /// # Arguments
    /// * `offset` - Byte offset into the weight image
    /// * `buf` - Buffer to read into (must remain valid until completion)
    ///
    /// # Returns
    /// A handle to poll for completion.
    fn read_async(&mut self, offset: u64, buf: &mut [u8]) -> Result<AsyncReadHandle, StorageError>;

    /// Poll an async read for completion.
    ///
    /// # Arguments
    /// * `handle` - Handle from `read_async()`
    ///
    /// # Returns
    /// Current status of the read.
    fn poll_completion(&mut self, handle: AsyncReadHandle) -> ReadStatus;

    /// Get the backend name for logging.
    fn backend_name(&self) -> &'static str;
}

/// AXIOM weight image manifest.
///
/// Located at byte 0 of axiom_weights.img. Contains all metadata
/// needed to configure the inference runtime.
///
/// # Invariants
/// - Must be exactly 512 bytes (one sector)
/// - Magic must be b"AXIOM001"
/// - All offsets are byte offsets into the weight image
#[repr(C)]
pub struct AxiomManifest {
    /// Magic bytes: must be b"AXIOM001".
    pub magic: [u8; 8],
    /// Architecture: 0=LLaMA2, 1=LLaMA3, 2=Phi3Mini.
    pub arch: u32,
    /// Hidden dimension size.
    pub hidden_dim: u32,
    /// Number of transformer layers.
    pub num_layers: u32,
    /// Number of attention heads.
    pub num_heads: u32,
    /// Number of KV heads (for GQA).
    pub num_kv_heads: u32,
    /// Dimension per attention head.
    pub head_dim: u32,
    /// FFN intermediate dimension.
    pub ffn_dim: u32,
    /// Vocabulary size.
    pub vocab_size: u32,
    /// Maximum sequence length.
    pub max_seq_len: u32,
    /// RoPE base frequency.
    pub rope_base: f32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Quantization: 0=f32, 1=f16, 2=Q4_0.
    pub quantization: u32,
    /// Size of each layer block in bytes.
    pub layer_size_bytes: u64,
    /// Byte offset to the embedding table.
    pub embedding_offset: u64,
    /// Byte offset to layer 0's weights.
    pub layer_0_offset: u64,
    /// Byte offset to the LM head weights.
    pub lm_head_offset: u64,
    /// Byte offset to the packed tokenizer data.
    pub tokenizer_offset: u64,
    /// Size of the tokenizer data in bytes.
    pub tokenizer_size: u64,
    /// Padding to fill to exactly 512 bytes.
    pub _pad: [u8; 404],
}

// Compile-time size assertion: must be exactly 512 bytes (one sector).
const _: () = assert!(core::mem::size_of::<AxiomManifest>() == 512);

/// Cached copy of the manifest.
static mut MANIFEST_CACHE: Option<AxiomManifest> = None;
static MANIFEST_INIT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Global weight source backend.
static mut WEIGHT_SOURCE_STORAGE: Option<virtio::QemuVirtioBackend> = None;
static WEIGHT_SOURCE_LOCK: Mutex<()> = Mutex::new(());

/// Access the global weight source.
pub fn with_weight_source<F, R>(f: F) -> R
where
    F: FnOnce(&mut dyn WeightSource) -> R,
{
    let _lock = WEIGHT_SOURCE_LOCK.lock();
    // SAFETY: Protected by WEIGHT_SOURCE_LOCK spinlock.
    unsafe {
        match WEIGHT_SOURCE_STORAGE.as_mut() {
            Some(ws) => f(ws),
            None => {
                crate::println!("[STREAM] FATAL: Weight source not initialized");
                loop { x86_64::instructions::hlt(); }
            }
        }
    }
}

/// Initialize the streaming subsystem.
///
/// 1. Initializes the virtio-blk backend
/// 2. Reads the manifest from sector 0
/// 3. Validates the magic number
/// 4. Caches the manifest for later use
///
/// Must be called after memory::init() and interrupts::init().
#[cold]
pub fn init() {
    crate::println!("[STREAM] Initializing weight source backend...");

    // Initialize virtio-blk backend
    let backend = virtio::QemuVirtioBackend::new();
    crate::println!("[STREAM] Backend: {}", backend.backend_name());

    // SAFETY: Called once during init, no concurrent access.
    unsafe {
        WEIGHT_SOURCE_STORAGE = Some(backend);
    }

    // Read manifest from first 512 bytes
    let mut manifest_buf = [0u8; 512];
    with_weight_source(|ws| {
        match ws.read_bytes(0, &mut manifest_buf) {
            Ok(n) => {
                if n < 512 {
                    crate::println!("[STREAM] WARNING: Only read {} bytes of manifest", n);
                }
            }
            Err(e) => {
                crate::println!("[STREAM] FATAL: Failed to read manifest: {:?}", e);
                loop { x86_64::instructions::hlt(); }
            }
        }
    });

    // Parse and validate manifest
    // SAFETY: manifest_buf is 512 bytes, same as AxiomManifest.
    // AxiomManifest is repr(C) with known layout.
    let manifest: AxiomManifest = unsafe {
        // SAFETY: We verified the buffer is 512 bytes. AxiomManifest
        // is #[repr(C)] and 512 bytes (compile-time asserted).
        // All fields are valid for any bit pattern.
        core::ptr::read_unaligned(manifest_buf.as_ptr() as *const AxiomManifest)
    };

    // Validate magic
    if &manifest.magic != b"AXIOM001" {
        crate::println!("[STREAM] FATAL: Invalid manifest magic: {:?} (expected AXIOM001)", manifest.magic);
        crate::println!("[STREAM] Is axiom_weights.img created by tools/pack_weights.py?");
        loop { x86_64::instructions::hlt(); }
    }

    crate::println!("[STREAM] Manifest validated: magic=AXIOM001");
    crate::println!("[STREAM] Model: arch={} layers={} heads={}/{} hidden={} ffn={} vocab={}",
        manifest.arch, manifest.num_layers, manifest.num_heads, manifest.num_kv_heads,
        manifest.hidden_dim, manifest.ffn_dim, manifest.vocab_size);
    crate::println!("[STREAM] Quant={} layer_size={}B max_seq_len={}",
        manifest.quantization, manifest.layer_size_bytes, manifest.max_seq_len);

    // Cache manifest
    // SAFETY: Called once during init.
    unsafe {
        MANIFEST_CACHE = Some(manifest);
        MANIFEST_INIT.store(true, core::sync::atomic::Ordering::SeqCst);
    }
}

/// Get the cached manifest.
///
/// # Panics
/// Panics if called before `init()`.
pub fn get_manifest() -> &'static AxiomManifest {
    if !MANIFEST_INIT.load(core::sync::atomic::Ordering::SeqCst) {
        crate::println!("[STREAM] FATAL: get_manifest() called before init()");
        loop { x86_64::instructions::hlt(); }
    }
    // SAFETY: Manifest was initialized in init() and is immutable after that.
    unsafe {
        MANIFEST_CACHE.as_ref().unwrap_or_else(|| {
            crate::println!("[STREAM] FATAL: Manifest cache is None after init");
            loop { x86_64::instructions::hlt(); }
        })
    }
}

/// Calculate the byte offset of a layer's weights in the image.
///
/// # Arguments
/// * `layer_idx` - Layer index (0-based)
///
/// # Returns
/// Byte offset from the start of axiom_weights.img.
#[inline(always)]
pub fn layer_byte_offset(layer_idx: usize) -> u64 {
    let manifest = get_manifest();
    manifest.layer_0_offset + (layer_idx as u64) * manifest.layer_size_bytes
}

// COMPLETE: src/streaming/mod.rs | ~265 lines | key types: WeightSource, AxiomManifest, AsyncReadHandle, ReadStatus, StorageError
