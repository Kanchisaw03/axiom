
/// AXIOM syscall numbers.
///
/// These define the interface between the inference runtime and
/// the kernel's resource management layer. In AXIOM, since there's
/// no userspace, these are direct function calls rather than true
/// syscalls, but the interface is designed to be syscall-compatible
/// for future separation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum AxiomSyscall {
    // Memory management (1-10)
    /// Allocate a tensor region.
    TensorAlloc = 1,
    /// Free a tensor region.
    TensorFree = 2,
    /// Get tensor region pointer.
    TensorGetPtr = 3,
    /// Query tensor allocator stats.
    TensorStats = 4,
    /// Initialize tensor allocator for model.
    TensorInitModel = 5,

    // Weight streaming (11-20)
    /// Begin streaming a layer's weights.
    StreamBeginLayer = 11,
    /// End streaming a layer.
    StreamEndLayer = 12,
    /// Poll async read completion.
    StreamPoll = 13,
    /// Get streaming stats.
    StreamStats = 14,
    /// Read raw bytes from weight source.
    StreamReadBytes = 15,

    // Scheduler (21-30)
    /// Submit an inference task.
    SchedSubmitTask = 21,
    /// Begin a layer (acquire layer lock).
    SchedBeginLayer = 22,
    /// Yield at layer boundary.
    SchedYield = 23,
    /// Mark task complete.
    SchedComplete = 24,
    /// Get scheduler stats.
    SchedStats = 25,

    // Timing (31-40)
    /// Get current tick count.
    TimerGetTicks = 31,
    /// Read TSC (timestamp counter).
    TimerReadTsc = 32,

    // Debug / Serial (41-50)
    /// Write string to serial.
    SerialWrite = 41,
    /// Write formatted number to serial.
    SerialWriteNum = 42,

    // System (91-101)
    /// Halt the system.
    SysHalt = 91,
    /// Get kernel version info.
    SysVersion = 92,
    /// Get memory map info.
    SysMemInfo = 93,
}

/// Register state for syscall entry/exit.
///
/// All general-purpose registers saved by the syscall stub.
#[repr(C)]
pub struct SyscallRegisters {
    /// RAX — syscall number (input) / return value (output).
    pub rax: u64,
    /// RBX — callee-saved / argument 4.
    pub rbx: u64,
    /// RCX — argument 1.
    pub rcx: u64,
    /// RDX — argument 2.
    pub rdx: u64,
    /// RSI — argument 3.
    pub rsi: u64,
    /// RDI — argument 0.
    pub rdi: u64,
    /// R8 — argument 5.
    pub r8: u64,
    /// R9 — argument 6.
    pub r9: u64,
    /// R10.
    pub r10: u64,
    /// R11.
    pub r11: u64,
    /// R12 — callee-saved.
    pub r12: u64,
    /// R13 — callee-saved.
    pub r13: u64,
    /// R14 — callee-saved.
    pub r14: u64,
    /// R15 — callee-saved.
    pub r15: u64,
    /// RBP — frame pointer.
    pub rbp: u64,
    /// RSP — stack pointer (saved separately).
    pub rsp: u64,
}

// Size assertion: 16 registers × 8 bytes = 128 bytes
const _: () = assert!(core::mem::size_of::<SyscallRegisters>() == 128);

/// Syscall dispatch error.
#[derive(Debug, Clone, Copy)]
pub enum SyscallError {
    /// Unknown syscall number.
    UnknownSyscall {
        /// The unrecognized syscall number.
        number: u64,
    },
    /// Invalid argument.
    InvalidArgument {
        /// Which argument was invalid (0-indexed).
        arg_index: u8,
        /// The invalid value.
        value: u64,
        /// Description of what was expected.
        expected: &'static str,
    },
    /// Operation failed.
    OperationFailed {
        /// Syscall that failed.
        syscall: u64,
        /// Reason code.
        reason: u64,
    },
}

/// Handle a syscall invocation.
///
/// Dispatches based on the syscall number in `regs.rax`.
/// Return value is placed back in `regs.rax`.
/// Error code (0 = success) is placed in `regs.rdx`.
///
/// # Arguments
/// * `regs` - Mutable register state
///
/// # Invariants
/// - Does not allocate on the heap in hot-path syscalls
/// - Timer/TSC reads are always allocation-free
pub fn syscall_handler(regs: &mut SyscallRegisters) {
    let syscall_num = regs.rax;

    match syscall_num {
        // === Memory Management ===
        1 => { // TensorAlloc
            let kind = regs.rdi;
            let size = regs.rsi as usize;
            crate::memory::with_tensor_allocator(|alloc| {
                let result = match kind {
                    0 => alloc.alloc_kv_cache(size),
                    1 => alloc.alloc_weight_layer(),
                    2 => alloc.acquire_activation(size),
                    _ => {
                        regs.rax = 0;
                        regs.rdx = 1; // error
                        return;
                    }
                };
                match result {
                    Ok(handle) => {
                        regs.rax = ((handle.generation as u64) << 16) | (handle.index as u64);
                        regs.rdx = 0; // success
                    }
                    Err(_) => {
                        regs.rax = 0;
                        regs.rdx = 1; // error
                    }
                }
            });
        }

        2 => { // TensorFree
            let handle_raw = regs.rdi;
            let kind = regs.rsi;
            let handle = crate::memory::tensor::RegionHandle {
                index: (handle_raw & 0xFFFF) as u16,
                generation: ((handle_raw >> 16) & 0xFFFF) as u16,
                kind: match kind {
                    0 => crate::memory::tensor::RegionKind::KVCache,
                    1 => crate::memory::tensor::RegionKind::Weight,
                    2 => crate::memory::tensor::RegionKind::Activation,
                    _ => {
                        regs.rax = 0;
                        regs.rdx = 1;
                        return;
                    }
                },
            };
            crate::memory::with_tensor_allocator(|alloc| {
                let result = match handle.kind {
                    crate::memory::tensor::RegionKind::KVCache => alloc.free_kv_cache(handle),
                    crate::memory::tensor::RegionKind::Activation => alloc.release_activation(handle),
                    _ => {
                        regs.rdx = 1;
                        return;
                    }
                };
                match result {
                    Ok(()) => { regs.rax = 1; regs.rdx = 0; }
                    Err(_) => { regs.rax = 0; regs.rdx = 1; }
                }
            });
        }

        3 => { // TensorGetPtr
            let handle_raw = regs.rdi;
            let kind = regs.rsi;
            let handle = crate::memory::tensor::RegionHandle {
                index: (handle_raw & 0xFFFF) as u16,
                generation: ((handle_raw >> 16) & 0xFFFF) as u16,
                kind: match kind {
                    0 => crate::memory::tensor::RegionKind::KVCache,
                    1 => crate::memory::tensor::RegionKind::Weight,
                    2 => crate::memory::tensor::RegionKind::Activation,
                    _ => {
                        regs.rax = 0;
                        regs.rdx = 1;
                        return;
                    }
                },
            };
            crate::memory::with_tensor_allocator(|alloc| {
                match alloc.get_ptr(&handle) {
                    Ok(ptr) => { regs.rax = ptr as u64; regs.rdx = 0; }
                    Err(_) => { regs.rax = 0; regs.rdx = 1; }
                }
            });
        }

        4 => { // TensorStats
            crate::memory::with_tensor_allocator(|alloc| {
                let stats = alloc.stats();
                regs.rax = stats.kv_cache_used_bytes as u64;
                regs.rcx = stats.weight_pool_used_bytes as u64;
                regs.rdx = 0;
            });
        }

        5 => { // TensorInitModel
            let layer_size = regs.rdi as usize;
            let kv_size = regs.rsi as usize;
            let act_size = regs.rdx as usize;
            crate::memory::with_tensor_allocator(|alloc| {
                match alloc.init_for_model(layer_size, kv_size, act_size) {
                    Ok(()) => { regs.rax = 1; regs.rdx = 0; }
                    Err(_) => { regs.rax = 0; regs.rdx = 1; }
                }
            });
        }

        // === Timing ===
        31 => { // TimerGetTicks
            regs.rax = crate::interrupts::TICK_COUNT.load(core::sync::atomic::Ordering::Relaxed);
            regs.rdx = 0;
        }

        32 => { // TimerReadTsc
            // SAFETY: RDTSC is always available on x86_64.
            let tsc: u64 = unsafe {
                // SAFETY: RDTSC reads the timestamp counter. It is a non-privileged
                // instruction on x86_64 and always safe to execute.
                core::arch::x86_64::_rdtsc()
            };
            regs.rax = tsc;
            regs.rdx = 0;
        }

        // === Serial ===
        41 => { // SerialWrite
            let ptr = regs.rdi as *const u8;
            let len = regs.rsi as usize;
            if !ptr.is_null() && len > 0 && len < 4096 {
                // SAFETY: Caller guarantees ptr is valid for len bytes.
                // We limit len to prevent infinite output.
                let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
                if let Ok(s) = core::str::from_utf8(bytes) {
                    crate::print!("{}", s);
                }
            }
            regs.rax = 1;
            regs.rdx = 0;
        }

        42 => { // SerialWriteNum
            let num = regs.rdi;
            crate::println!("{}", num);
            regs.rax = 1;
            regs.rdx = 0;
        }

        // === System ===
        91 => { // SysHalt
            crate::println!("[AXIOM] Halt requested via syscall");
            loop { x86_64::instructions::hlt(); }
        }

        92 => { // SysVersion
            regs.rax = 0x0001_0000; // v0.1.0
            regs.rdx = 0;
        }

        93 => { // SysMemInfo
            crate::memory::with_frame_allocator(|alloc| {
                let stats = alloc.stats();
                regs.rax = stats.total_frames as u64;
                regs.rcx = stats.free_frames as u64;
                regs.rdx = 0;
            });
        }

        // === Unknown ===
        _ => {
            crate::println!("[SYSCALL] Unknown syscall number: {}", syscall_num);
            regs.rax = 0;
            regs.rdx = u64::MAX; // error sentinel
        }
    }
}

// COMPLETE: src/axiom_abi.rs | ~260 lines | key types: AxiomSyscall, SyscallRegisters, SyscallError, syscall_handler
