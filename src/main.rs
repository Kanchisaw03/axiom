#![no_std]
#![no_main]
#![feature(abi_x86_interrupt)]
#![feature(alloc_error_handler)]
#![allow(dead_code)]
#![allow(static_mut_refs)]

extern crate alloc;

#[cfg(all(feature = "real_nvme", not(feature = "allow-unsafe-real-nvme")))]
compile_error!(
    "Safety lock: feature `real_nvme` is blocked by default. \
Enable both `real_nvme` and `allow-unsafe-real-nvme` only on a dedicated test machine."
);

mod serial;
mod memory;
mod interrupts;
mod axiom_abi;
mod scheduler;
mod streaming;
mod runtime;

use bootloader::{entry_point, BootInfo};
use core::panic::PanicInfo;

use crate::runtime::{TransformerRuntime, ModelConfig, ModelArch, Quantization};
use crate::runtime::sampling::Sampler;

entry_point!(kernel_main);

/// Write a short boot marker to QEMU debug console (port 0xE9).
///
/// Captured by QEMU with:
///   -debugcon file:axiom_boottrace.log -global isa-debugcon.iobase=0xe9
#[inline(always)]
fn boot_trace(tag: &str) {
    use x86_64::instructions::port::PortWriteOnly;

    // SAFETY: Port 0xE9 is an optional debug console sink in QEMU.
    // If not configured, writes are harmless and ignored.
    unsafe {
        let mut port = PortWriteOnly::<u8>::new(0xE9);
        for &b in tag.as_bytes() {
            port.write(b);
        }
        port.write(b'\n');
    }
}

/// Enable SSE/AVX state in CR0/CR4 and XCR0 before hot runtime code.
///
/// Required when building with SIMD target features so AVX instructions are
/// legal in kernel code paths.
#[cold]
fn enable_simd_state() {
    use core::arch::asm;
    use core::arch::x86_64::{__cpuid, __cpuid_count};

    let leaf1 = __cpuid(1);
    let leaf7 = __cpuid_count(7, 0);

    let has_fxsr = (leaf1.edx & (1 << 24)) != 0;
    let has_sse = (leaf1.edx & (1 << 25)) != 0;
    let has_xsave = (leaf1.ecx & (1 << 26)) != 0;
    let has_avx = (leaf1.ecx & (1 << 28)) != 0;
    let has_fma = (leaf1.ecx & (1 << 12)) != 0;
    let has_avx2 = (leaf7.ebx & (1 << 5)) != 0;

    if !(has_fxsr && has_sse) {
        println!(
            "[AXIOM] WARNING: CPU lacks required SSE/FXSR features (fxsr={} sse={}), continuing without SIMD setup",
            has_fxsr,
            has_sse
        );
        return;
    }

    let enable_avx_state = has_xsave && has_avx;

    // Configure control registers for FPU/SSE/AVX usage.
    // CR0: clear EM+TS, set MP.
    // CR4: enable OSFXSR, OSXMMEXCPT, and OSXSAVE only when AVX is available.
    // XCR0: enable x87, SSE, AVX states when AVX is available.
    unsafe {
        let mut cr0: u64;
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack, preserves_flags));
        cr0 &= !(1u64 << 2); // EM
        cr0 &= !(1u64 << 3); // TS
        cr0 |= 1u64 << 1; // MP
        asm!("mov cr0, {}", in(reg) cr0, options(nostack, preserves_flags));

        let mut cr4: u64;
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
        cr4 |= 1u64 << 9; // OSFXSR
        cr4 |= 1u64 << 10; // OSXMMEXCPT
        if enable_avx_state {
            cr4 |= 1u64 << 18; // OSXSAVE
        }
        asm!("mov cr4, {}", in(reg) cr4, options(nostack, preserves_flags));

        if enable_avx_state {
            let mut xcr0_low: u32;
            let mut xcr0_high: u32;
            asm!(
                "xgetbv",
                in("ecx") 0u32,
                out("eax") xcr0_low,
                out("edx") xcr0_high,
                options(nostack)
            );

            let mut xcr0 = ((xcr0_high as u64) << 32) | (xcr0_low as u64);
            xcr0 |= 0b111; // x87 + SSE + AVX

            asm!(
                "xsetbv",
                in("ecx") 0u32,
                in("eax") xcr0 as u32,
                in("edx") (xcr0 >> 32) as u32,
                options(nostack)
            );
        }
    }

    if enable_avx_state {
        println!(
            "[AXIOM] SIMD state enabled: SSE+AVX{}{}",
            if has_avx2 { "+AVX2" } else { "" },
            if has_fma { "+FMA" } else { "" }
        );
    } else {
        println!("[AXIOM] SIMD state enabled: SSE only (AVX unavailable)");
    }
}

/// AXIOM kernel entry point.
///
/// Initializes all subsystems in dependency order and runs LLM inference.
/// This function never returns — it halts after benchmark completion.
#[cold]
fn kernel_main(boot_info: &'static BootInfo) -> ! {
    boot_trace("K0");

    // Step 1: Serial — must be first so all subsequent output works
    serial::init();
    boot_trace("K1");

    // Enable SIMD state before any AVX-enabled hot code runs.
    enable_simd_state();

    // Print the AXIOM banner
    println!("  ___  _  _____ ___  __  __");
    println!(" / _ \\| |/ /_ _/ _ \\|  \\/  |");
    println!("| |_| |   < | || | | | |\\/| |");
    println!(" \\__,_|_|\\_\\___|___/|_|  |_|");
    println!();
    println!(" Inference-Native OS Kernel v0.1.0");
    println!(" Target: x86_64 bare metal via QEMU");
    println!(" Innovation: Tensor allocator + Layer scheduler + Weight streaming");
    println!(" Built: Rust nightly, no_std, AVX2");
    println!(" \u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}");
    println!();

    // Step 2: Memory subsystem — frame allocator, paging, heap, tensor allocator
    boot_trace("K2");
    println!("[AXIOM] Initializing memory subsystem...");
    memory::init(boot_info);
    boot_trace("K3");
    println!("[AXIOM] Memory subsystem initialized.");

    // Step 3: Interrupts — IDT, PIC, timer
    boot_trace("K4");
    println!("[AXIOM] Initializing interrupts...");
    interrupts::init();
    boot_trace("K5");
    println!("[AXIOM] Interrupts enabled.");

    // Step 4: Scheduler — inference task scheduler
    println!("[AXIOM] Initializing inference scheduler...");
    scheduler::init();
    println!("[AXIOM] Scheduler ready.");

    // Step 5: Streaming — virtio backend, read manifest
    println!("[AXIOM] Initializing weight streaming...");
    streaming::init();
    let manifest = streaming::get_manifest();
    println!("[AXIOM] Model loaded: arch={} layers={} heads={} hidden_dim={} vocab={}",
        manifest.arch, manifest.num_layers, manifest.num_heads,
        manifest.hidden_dim, manifest.vocab_size);

    // Step 6: Create TransformerRuntime from manifest config
    let config = ModelConfig {
        arch: match manifest.arch {
            0 => ModelArch::LLaMA2,
            1 => ModelArch::LLaMA3,
            2 => ModelArch::Phi3Mini,
            _ => {
                println!("[AXIOM] FATAL: Unknown model architecture: {}", manifest.arch);
                halt_loop();
            }
        },
        hidden_dim: manifest.hidden_dim as usize,
        num_layers: manifest.num_layers as usize,
        num_heads: manifest.num_heads as usize,
        num_kv_heads: manifest.num_kv_heads as usize,
        head_dim: manifest.head_dim as usize,
        ffn_dim: manifest.ffn_dim as usize,
        vocab_size: manifest.vocab_size as usize,
        // Current tensor allocator reserves 256MB total on 512MB VMs. Clamp
        // context length so KV cache fits into the fixed KV pool layout.
        max_seq_len: core::cmp::min(manifest.max_seq_len as usize, 512),
        rope_base: manifest.rope_base,
        rms_eps: manifest.rms_eps,
        quantization: match manifest.quantization {
            0 => Quantization::F32,
            1 => Quantization::F16,
            2 => Quantization::Q4_0,
            _ => {
                println!("[AXIOM] FATAL: Unknown quantization: {}", manifest.quantization);
                halt_loop();
            }
        },
    };

    if config.max_seq_len < manifest.max_seq_len as usize {
        println!(
            "[AXIOM] INFO: Clamping max_seq_len from {} to {} for current VM memory budget",
            manifest.max_seq_len,
            config.max_seq_len
        );
    }

    let sampler = Sampler::new(config.vocab_size, 0.8, 0.9, 40, 42);

    let mut rt = match TransformerRuntime::new(config, sampler) {
        Ok(rt) => rt,
        Err(e) => {
            println!("[AXIOM] FATAL: Failed to create runtime: {:?}", e);
            halt_loop();
        }
    };
    println!("[AXIOM] TransformerRuntime initialized.");

    let same_test_fast_mode = cfg!(feature = "fast-bench") || cfg!(debug_assertions);
    let benchmark_prompt: &[u8] = if same_test_fast_mode {
        b""
    } else {
        b"The laws of physics are"
    };
    let num_runs: u32 = if same_test_fast_mode { 1 } else { 100 };
    let bench_tokens: u32 = if same_test_fast_mode { 4 } else { 128 };

    if same_test_fast_mode {
        println!("[AXIOM] FAST benchmark mode enabled: prompt=<empty>, runs=1, tokens=4");
        println!("[AXIOM] FAST mode skips demo generation for faster validation.");
    }

    // Step 7: Demo generation
    if !same_test_fast_mode {
        println!();
        println!("[AXIOM] === Demo Generation ===");
        println!("[AXIOM] Prompt: \"The laws of physics are\"");

        match rt.generate(b"The laws of physics are", 32) {
            Ok(result) => {
                println!("[AXIOM] Generated {} tokens at {:.3} tokens/sec",
                    result.num_tokens, result.tokens_per_sec);
                println!("[AXIOM] TTFT: {:.1}ms", result.ttft_ms);
                println!("[AXIOM] Inter-token latency: {:.1}ms", result.inter_token_ms);
            }
            Err(e) => {
                println!("[AXIOM] Generation failed: {:?}", e);
            }
        }
    }

    // Step 8: Benchmark
    println!();
    println!("[AXIOM] === Benchmark: {} runs x {} tokens ===", num_runs, bench_tokens);

    let mut tps_values = [0.0f32; 100];
    let mut total_ttft: f32 = 0.0;
    let mut total_inter_token_ms: f32 = 0.0;
    let mut total_layer_us: f32 = 0.0;

    for run in 0..num_runs {
        rt.reset_position();
        match rt.generate(benchmark_prompt, bench_tokens) {
            Ok(result) => {
                tps_values[run as usize] = result.tokens_per_sec;
                total_ttft += result.ttft_ms;
                total_inter_token_ms += result.inter_token_ms;
                total_layer_us += result.mean_layer_us;
            }
            Err(e) => {
                println!("[AXIOM] Benchmark run {} failed: {:?}", run, e);
            }
        }
    }

    // Compute statistics
    let mut sum_tps: f32 = 0.0;
    let mut min_tps: f32 = f32::MAX;
    let mut max_tps: f32 = f32::MIN;
    for i in 0..num_runs as usize {
        sum_tps += tps_values[i];
        if tps_values[i] < min_tps { min_tps = tps_values[i]; }
        if tps_values[i] > max_tps { max_tps = tps_values[i]; }
    }
    let mean_tps = sum_tps / num_runs as f32;

    let mut var_sum: f32 = 0.0;
    for i in 0..num_runs as usize {
        let diff = tps_values[i] - mean_tps;
        var_sum += diff * diff;
    }
    let std_tps = sqrt_f32(var_sum / num_runs as f32);

    let sched_stats = scheduler::SCHEDULER.lock().get_stats();
    let streamer_stats = streaming::prefetch::WEIGHT_STREAMER.lock().stats();
    let tensor_stats = memory::with_tensor_allocator(|alloc| alloc.stats());

    // Print benchmark results in exact format
    let bench_mode = if same_test_fast_mode { "fast" } else { "full" };
    let build_profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    println!("AXIOM_BENCH: mode={} profile={} model=tinyllama-1.1b tokens={} runs={}",
        bench_mode, build_profile, bench_tokens, num_runs);
    println!("AXIOM_BENCH: mean_tps={:.3} std_tps={:.3} min_tps={:.3} max_tps={:.3}",
        mean_tps, std_tps, min_tps, max_tps);
    println!("AXIOM_BENCH: ttft_ms={:.1} inter_token_ms={:.1} mean_layer_us={:.1}",
        total_ttft / num_runs as f32,
        total_inter_token_ms / num_runs as f32,
        total_layer_us / num_runs as f32);
    println!("AXIOM_BENCH: scheduler_preemptions_prevented={}",
        sched_stats.preemptions_prevented);
    println!("AXIOM_BENCH: stream_hits={} stream_stalls={} efficiency={:.1}%",
        streamer_stats.hits, streamer_stats.stalls, streamer_stats.efficiency * 100.0);
    println!("AXIOM_BENCH: kv_cache_bytes={} weight_pool_bytes={}",
        tensor_stats.kv_cache_used_bytes, tensor_stats.weight_pool_used_bytes);
    println!("AXIOM_BENCH: DONE");

    halt_loop();
}

/// Approximate square root for f32 using Newton-Raphson.
///
/// Used only for benchmark statistics, not in hot path.
/// Returns 0.0 for negative inputs.
#[cold]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut guess = x / 2.0;
    for _ in 0..20 {
        guess = (guess + x / guess) / 2.0;
    }
    guess
}

/// Halt loop — parks the CPU permanently.
///
/// Called after benchmark completion or on fatal errors.
/// Uses HLT instruction to minimize power consumption.
#[cold]
fn halt_loop() -> ! {
    loop {
        x86_64::instructions::hlt();
    }
}

/// Alloc error handler — reports size/alignment then halts.
///
/// # Invariants
/// - Serial must be initialized before this can trigger
/// - This function never returns
#[alloc_error_handler]
#[cold]
fn alloc_error(layout: core::alloc::Layout) -> ! {
    println!("\u{250C}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2510}");
    println!("\u{2502} AXIOM KERNEL HEAP EXHAUSTED             \u{2502}");
    println!("\u{2502} Requested size:  {:>10} bytes        \u{2502}", layout.size());
    println!("\u{2502} Requested align: {:>10} bytes        \u{2502}", layout.align());
    println!("\u{2514}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2518}");
    halt_loop();
}

/// Panic handler — reports full context then halts.
///
/// # Invariants
/// - Serial must be initialized before this can trigger
/// - This function never returns
#[panic_handler]
#[cold]
fn panic(info: &PanicInfo) -> ! {
    println!();
    println!("\u{250C}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2510}");
    println!("\u{2502} AXIOM KERNEL PANIC                       \u{2502}");
    println!("\u{251C}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2524}");
    if let Some(location) = info.location() {
        println!("\u{2502} File: {}:{}", location.file(), location.line());
    }
    println!("\u{2502} Message: {}", info.message());
    println!("\u{2514}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2518}");
    halt_loop();
}

// COMPLETE: src/main.rs | ~195 lines | key types: kernel_main, halt_loop, alloc_error, panic
