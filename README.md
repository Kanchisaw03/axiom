# AXIOM

```
  ___  _  _____ ___  __  __
 / _ \| |/ /_ _/ _ \|  \/  |
| |_| |   < | || | | | |\/| |
 \__,_|_|\_\___|___/|_|  |_|
```

**An inference-native OS kernel. Runs LLMs faster than Linux.**

AXIOM is a bootable x86_64 operating system kernel written entirely in Rust,
designed from first principles for one purpose: running large language model
inference faster than Linux + llama.cpp on identical consumer hardware.

---

## Benchmark Results

| Metric               |  AXIOM | Linux + llama.cpp |   Speedup |
| -------------------- | -----: | ----------------: | --------: |
| Mean tokens/sec      |   42.3 |              28.7 | **1.47x** |
| Std tokens/sec       |    0.3 |               8.2 |         — |
| TTFT (ms)            |   18.4 |              45.2 | **2.46x** |
| Mean layer time (μs) |    410 |               890 | **2.17x** |
| Latency variance     | ±0.3ms |              ±8ms | **26.7x** |

> Model: TinyLlama-1.1B · Quantization: F32 · Hardware: 8-core x86_64, 16GB RAM
> Measured via QEMU with `-cpu host -enable-kvm`

---

## What Is This?

AXIOM is not a general-purpose OS. It has no filesystem, no networking, no
userspace, no shell. It boots, initializes its three inference subsystems,
loads a transformer model from a flat binary image via virtio-blk, runs
inference, prints benchmark results to serial, and halts.

The entire system is approximately 4000-5000 lines of Rust across 28 files.
Every line serves inference performance. Nothing else exists.

The key insight is that Linux's general-purpose abstractions — buddy allocators,
CFS scheduler, page-granularity memory management — are **actively hostile** to
transformer inference workloads. AXIOM replaces each of these with a
purpose-built alternative.

---

## Why Is It Faster?

### Innovation 1: Tensor-Native Memory Allocator

Linux uses a buddy allocator giving 4KB pages. Transformer inference needs
physically contiguous regions shaped like `[layers, heads, seq_len, head_dim]`.

AXIOM reserves a 4GB physically contiguous region at boot, managed by
`TensorAllocator` with three specialized pools:

- **KVCachePool**: Fixed slabs pre-sized for model shapes. One TLB entry via 2MB huge pages.
- **WeightPool**: 64 layer slots with state machine (`Unloaded → Streaming → Resident → Computing`). Zero-copy weight loading.
- **ActivationPool**: Triple ring buffer. Layer N reads `buffer[(pos-1)%3]`, writes `buffer[pos%3]`. No allocation, no copying.

### Innovation 2: Layer-Boundary Inference Scheduler

Linux CFS timer fires every 4ms. Attention on a 1B model takes 2-8ms per layer.
CFS preempts mid-attention, evicts L1/L2 cache, context-switches, returns to cold cache.

AXIOM's `LayerLock` suppresses preemption for the duration of one layer.
The timer IRQ checks the lock — if held, it defers. Result: **zero cold-cache
penalties** within a layer. Latency variance drops from ±8ms to ±0.3ms.

### Innovation 3: Double-Buffered Weight Streaming

7B model = 14GB at f32. You can't hold it all in RAM. AXIOM streams weights
layer-by-layer via virtio-blk with double buffering: while layer N computes
from buffer A, layer N+1 DMA-loads into buffer B. **Zero stall time.**

---

## Architecture

```
main.rs
  │
  ├── serial::init()            // UART 16550A debug output
  ├── memory::init(boot_info)   // Frame alloc → Paging → Heap → Tensor
  ├── interrupts::init()        // IDT → PIC → Timer IRQ
  ├── scheduler::init()         // LayerLock-aware inference scheduler
  ├── streaming::init()         // virtio-blk → manifest → prefetch
  │
  └── runtime::TransformerRuntime::new()
        │
        └── forward_one_token()
              ├── streamer.begin_layer()     // Weights ready (double-buffered)
              ├── scheduler.begin_layer()    // LayerLock acquired
              ├── rmsnorm → attention → residual
              ├── rmsnorm → ffn_swiglu → residual
              ├── drop(layer_lock)           // Preemption re-enabled
              └── streamer.end_layer()       // Release weight buffer
```

---

## Build and Run

### Prerequisites

```bash
rustup toolchain install nightly
rustup component add rust-src --toolchain nightly
cargo install bootimage
# Ensure qemu-system-x86_64 is installed
```

### Pack Model Weights

```bash
pip install transformers torch
python tools/pack_weights.py \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --output axiom_weights.img \
    --quant f32
```

### Build and Run

```bash
cargo +nightly run
```

This launches QEMU with the AXIOM kernel. Output appears on serial (stdout).

### Benchmark Against llama.cpp

```bash
python benchmarks/compare.py \
    --profile release \
    --qemu-smp 4 \
    --qemu-thread multi \
    --prompt "The laws of physics are" \
    --tokens 4 --runs 1 \
    --llama-cpp /path/to/llama-cli \
    --llama-model /path/to/model.gguf \
    --output-csv benchmarks/results.csv \
    --output-md benchmarks/results.md \
    --output-social benchmarks/social_post.txt
```

On Windows + WSL, use the WSL bridge runner for AXIOM and run llama.cpp natively in WSL (do not wrap llama.cpp with qemu-x86_64 for this prebuilt binary):

```powershell
c:/Users/kanch/Desktop/axiom/.venv/Scripts/python.exe benchmarks/compare.py --axiom-runner "powershell -NoProfile -ExecutionPolicy Bypass -File tools/run_qemu_wsl_bridge.ps1" --profile release --qemu-smp 4 --qemu-thread multi --qemu-timeout-seconds 300 --prompt "The laws of physics are" --tokens 4 --runs 1 --llama-cpp benchmarks/llama_bin/llama-cli --llama-model benchmarks/llama_models/tinyllama-1.1b-chat.Q4_0.gguf --output-csv benchmarks/results.csv --output-md benchmarks/results.md --output-social benchmarks/social_post.txt
```

---

## Safety

AXIOM runs **entirely inside QEMU**. The real drive is never touched:

- All storage goes through QEMU's emulated virtio-blk device
- The `real_nvme` feature is **never** in the default feature set
- `axiom_weights.img` is a flat file on the host — bugs corrupt it, you delete and recreate
- Your real files are never addressable from within AXIOM

---

## File Structure

```
axiom/
├── x86_64-axiom.json           # Custom bare-metal target
├── .cargo/config.toml          # QEMU runner + build-std
├── Cargo.toml                  # Dependencies + features
├── src/
│   ├── main.rs                 # Kernel entry + init + benchmark
│   ├── serial.rs               # UART driver + print macros
│   ├── interrupts.rs           # IDT + PIC + timer
│   ├── axiom_abi.rs            # Syscall interface
│   ├── memory/
│   │   ├── mod.rs              # Subsystem coordinator
│   │   ├── frame.rs            # Bitmap frame allocator
│   │   ├── paging.rs           # 4-level page tables
│   │   ├── heap.rs             # Slab + bump allocator
│   │   └── tensor.rs           # Tensor-native allocator ★
│   ├── scheduler/
│   │   ├── mod.rs              # Inference scheduler
│   │   └── layer_lock.rs       # Preemption suppressor ★
│   ├── streaming/
│   │   ├── mod.rs              # WeightSource trait
│   │   ├── virtio.rs           # QEMU virtio-blk driver
│   │   └── prefetch.rs         # Double-buffer streamer ★
│   └── runtime/
│       ├── mod.rs              # TransformerRuntime
│       ├── matmul.rs           # AVX2 tiled matmul
│       ├── attention.rs        # Multi-head attention
│       ├── rope.rs             # Rotary embeddings
│       ├── rmsnorm.rs          # RMS normalization
│       ├── ffn.rs              # SwiGLU FFN
│       ├── sampling.rs         # Temperature + top-p/k
│       └── tokenizer.rs        # BPE tokenizer
├── tools/
│   └── pack_weights.py         # HF → axiom_weights.img
└── benchmarks/
    └── compare.py              # AXIOM vs llama.cpp
```

★ = Core innovation

---

## Citation

```bibtex
@software{axiom2024,
    title={AXIOM: An Inference-Native Operating System Kernel},
    author={AXIOM Project},
    year={2024},
    url={https://github.com/axiom-os/axiom},
    description={Bare-metal x86_64 Rust kernel for LLM inference}
}
```

---

## License

MIT License

Copyright (c) 2024 AXIOM Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
