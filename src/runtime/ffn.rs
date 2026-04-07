
use super::matmul::{matmul_f32_avx2, matmul_vec_f16, matmul_vec_pair_q4, matmul_vec_q4};
use super::Quantization;

/// FFN (Feed-Forward Network) weight pointers.
///
/// Raw pointers into the weight buffer — valid only while
/// the WeightStreamer has the layer in InUse state.
pub struct FFNWeights {
    /// Gate projection: [hidden_dim, ffn_dim]
    pub w_gate: *const u8,
    /// Up projection: [hidden_dim, ffn_dim]
    pub w_up: *const u8,
    /// Down projection: [ffn_dim, hidden_dim]
    pub w_down: *const u8,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FFNTimingCycles {
    pub proj_pair: u64,
    pub act_mul: u64,
    pub down: u64,
}

/// SwiGLU feed-forward network forward pass.
///
/// Computes:
///   gate = input × W_gate        [ffn_dim]
///   up   = input × W_up          [ffn_dim]
///   gate = SiLU(gate)             in-place
///   gate = gate ⊙ up              element-wise multiply
///   output = gate × W_down        [hidden_dim]
///
/// # Arguments
/// * `weights` - FFN weight pointers
/// * `hidden_dim` - Input/output dimension
/// * `ffn_dim` - Intermediate dimension
/// * `input` - Input vector [hidden_dim]
/// * `output` - Output vector [hidden_dim]
/// * `scratch` - Scratch space [>= 2 * ffn_dim f32s]
///
/// # Safety
/// All pointers must be valid for the given dimensions.
///
/// # Hot path — zero allocations.
#[inline(always)]
pub unsafe fn ffn_forward_swiglu(
    weights: &FFNWeights,
    quantization: Quantization,
    hidden_dim: usize,
    ffn_dim: usize,
    input: *const f32,
    output: *mut f32,
    scratch: *mut f32,
) {
    let gate = scratch;
    let up = scratch.add(ffn_dim);

    // gate = input × W_gate, up = input × W_up
    // For Q4 we can compute both projections in one pass over input rows.
    if quantization == Quantization::Q4_0 {
        matmul_vec_pair_q4(
            input,
            weights.w_gate,
            gate,
            weights.w_up,
            up,
            hidden_dim,
            ffn_dim,
        );
    } else {
        matmul_input_weight(input, weights.w_gate, gate, hidden_dim, ffn_dim, quantization);
        matmul_input_weight(input, weights.w_up, up, hidden_dim, ffn_dim, quantization);
    }

    // SiLU(gate) in-place
    silu_inplace(gate, ffn_dim);

    // gate = gate ⊙ up (element-wise multiply)
    elementwise_multiply(gate, up as *const f32, ffn_dim);

    // output = gate × W_down
    matmul_input_weight(gate as *const f32, weights.w_down, output, ffn_dim, hidden_dim, quantization);
}

#[inline(always)]
pub unsafe fn ffn_forward_swiglu_profiled(
    weights: &FFNWeights,
    quantization: Quantization,
    hidden_dim: usize,
    ffn_dim: usize,
    input: *const f32,
    output: *mut f32,
    scratch: *mut f32,
) -> FFNTimingCycles {
    let gate = scratch;
    let up = scratch.add(ffn_dim);

    let t0 = core::arch::x86_64::_rdtsc();

    if quantization == Quantization::Q4_0 {
        matmul_vec_pair_q4(
            input,
            weights.w_gate,
            gate,
            weights.w_up,
            up,
            hidden_dim,
            ffn_dim,
        );
    } else {
        matmul_input_weight(input, weights.w_gate, gate, hidden_dim, ffn_dim, quantization);
        matmul_input_weight(input, weights.w_up, up, hidden_dim, ffn_dim, quantization);
    }

    let t1 = core::arch::x86_64::_rdtsc();

    silu_inplace(gate, ffn_dim);
    elementwise_multiply(gate, up as *const f32, ffn_dim);

    let t2 = core::arch::x86_64::_rdtsc();

    matmul_input_weight(gate as *const f32, weights.w_down, output, ffn_dim, hidden_dim, quantization);

    let t3 = core::arch::x86_64::_rdtsc();

    FFNTimingCycles {
        proj_pair: t1.saturating_sub(t0),
        act_mul: t2.saturating_sub(t1),
        down: t3.saturating_sub(t2),
    }
}

#[inline(always)]
unsafe fn matmul_input_weight(
    input: *const f32,
    weight: *const u8,
    output: *mut f32,
    k: usize,
    n: usize,
    quantization: Quantization,
) {
    match quantization {
        Quantization::F32 => {
            matmul_f32_avx2(input, weight as *const f32, output, 1, k, n);
        }
        Quantization::F16 => {
            matmul_vec_f16(input, weight as *const u16, output, k, n);
        }
        Quantization::Q4_0 => {
            matmul_vec_q4(input, weight, output, k, n);
        }
    }
}

/// SiLU activation in-place: x = x * sigmoid(x) = x / (1 + e^(-x))
///
/// Uses approximate exponential for efficiency.
///
/// # Hot path — zero allocations.
#[inline(always)]
pub unsafe fn silu_inplace(x: *mut f32, n: usize) {
    // Process 8 elements at a time
    let n8 = n / 8 * 8;
    let mut i = 0;

    while i < n8 {
        let x0 = core::ptr::read(x.add(i));
        let x1 = core::ptr::read(x.add(i + 1));
        let x2 = core::ptr::read(x.add(i + 2));
        let x3 = core::ptr::read(x.add(i + 3));
        let x4 = core::ptr::read(x.add(i + 4));
        let x5 = core::ptr::read(x.add(i + 5));
        let x6 = core::ptr::read(x.add(i + 6));
        let x7 = core::ptr::read(x.add(i + 7));

        core::ptr::write(x.add(i),     silu_scalar(x0));
        core::ptr::write(x.add(i + 1), silu_scalar(x1));
        core::ptr::write(x.add(i + 2), silu_scalar(x2));
        core::ptr::write(x.add(i + 3), silu_scalar(x3));
        core::ptr::write(x.add(i + 4), silu_scalar(x4));
        core::ptr::write(x.add(i + 5), silu_scalar(x5));
        core::ptr::write(x.add(i + 6), silu_scalar(x6));
        core::ptr::write(x.add(i + 7), silu_scalar(x7));
        i += 8;
    }

    // Scalar remainder
    while i < n {
        let val = core::ptr::read(x.add(i));
        core::ptr::write(x.add(i), silu_scalar(val));
        i += 1;
    }
}

/// Scalar SiLU: x / (1 + e^(-x))
#[inline(always)]
fn silu_scalar(x: f32) -> f32 {
    let neg_x = -x;
    let exp_neg = exp_approx_silu(neg_x);
    x / (1.0 + exp_neg)
}

/// Fast approximate exponential for SiLU.
///
/// Same polynomial approximation as softmax, optimized for
/// the typical SiLU input range.
#[inline(always)]
fn exp_approx_silu(x: f32) -> f32 {
    if x < -87.0 { return 0.0; }
    if x > 88.0 { return f32::MAX; }

    let log2e: f32 = 1.442695;
    let t = x * log2e;
    let i = t as i32;
    let f = t - i as f32;

    let p = 1.0 + f * (0.6931472 + f * (0.2402265 + f * (0.0555041 + f * 0.009618)));
    let exp_i = f32::from_bits(((i + 127) as u32) << 23);
    p * exp_i
}

/// Element-wise multiply: a[i] *= b[i]
///
/// # Hot path — zero allocations.
#[inline(always)]
unsafe fn elementwise_multiply(a: *mut f32, b: *const f32, n: usize) {
    let n8 = n / 8 * 8;
    let mut i = 0;

    while i < n8 {
        let a0 = core::ptr::read(a.add(i))     * core::ptr::read(b.add(i));
        let a1 = core::ptr::read(a.add(i + 1)) * core::ptr::read(b.add(i + 1));
        let a2 = core::ptr::read(a.add(i + 2)) * core::ptr::read(b.add(i + 2));
        let a3 = core::ptr::read(a.add(i + 3)) * core::ptr::read(b.add(i + 3));
        let a4 = core::ptr::read(a.add(i + 4)) * core::ptr::read(b.add(i + 4));
        let a5 = core::ptr::read(a.add(i + 5)) * core::ptr::read(b.add(i + 5));
        let a6 = core::ptr::read(a.add(i + 6)) * core::ptr::read(b.add(i + 6));
        let a7 = core::ptr::read(a.add(i + 7)) * core::ptr::read(b.add(i + 7));

        core::ptr::write(a.add(i), a0);
        core::ptr::write(a.add(i + 1), a1);
        core::ptr::write(a.add(i + 2), a2);
        core::ptr::write(a.add(i + 3), a3);
        core::ptr::write(a.add(i + 4), a4);
        core::ptr::write(a.add(i + 5), a5);
        core::ptr::write(a.add(i + 6), a6);
        core::ptr::write(a.add(i + 7), a7);
        i += 8;
    }

    while i < n {
        let val = core::ptr::read(a.add(i)) * core::ptr::read(b.add(i));
        core::ptr::write(a.add(i), val);
        i += 1;
    }
}

// COMPLETE: src/runtime/ffn.rs | ~175 lines | key types: FFNWeights, ffn_forward_swiglu, silu_inplace
