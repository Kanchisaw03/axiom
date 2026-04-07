
/// RMS Layer Normalization forward pass.
///
/// Computes: out[i] = x[i] * rsqrt(mean(x²) + eps) * weight[i]
///
/// Implementation:
/// 1. Sum of squares via accumulation
/// 2. Compute 1/sqrt(sum/n + eps) using Newton-Raphson refinement
/// 3. Scale: out[i] = x[i] * rsqrt * weight[i]
///
/// # Arguments
/// * `x` - Input vector [n]
/// * `w` - Weight/gain vector [n]
/// * `out` - Output vector [n]
/// * `n` - Vector length
/// * `eps` - Epsilon for numerical stability (typically 1e-5 or 1e-6)
///
/// # Safety
/// All pointers must be valid for `n` elements.
///
/// # Hot path — zero allocations.
#[inline(always)]
pub unsafe fn rmsnorm_forward(
    x: *const f32,
    w: *const f32,
    out: *mut f32,
    n: usize,
    eps: f32,
) {
    // Step 1: Sum of squares
    let mut sum_sq: f32 = 0.0;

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

        sum_sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
        i += 8;
    }

    // Scalar remainder
    while i < n {
        let val = core::ptr::read(x.add(i));
        sum_sq += val * val;
        i += 1;
    }

    // Step 2: rsqrt with Newton-Raphson refinement
    let mean_sq = sum_sq / n as f32;
    let val = mean_sq + eps;
    let rsqrt = rsqrt_nr(val);

    // Step 3: Scale output
    i = 0;
    while i < n8 {
        let x0 = core::ptr::read(x.add(i));
        let x1 = core::ptr::read(x.add(i + 1));
        let x2 = core::ptr::read(x.add(i + 2));
        let x3 = core::ptr::read(x.add(i + 3));
        let x4 = core::ptr::read(x.add(i + 4));
        let x5 = core::ptr::read(x.add(i + 5));
        let x6 = core::ptr::read(x.add(i + 6));
        let x7 = core::ptr::read(x.add(i + 7));

        let w0 = core::ptr::read(w.add(i));
        let w1 = core::ptr::read(w.add(i + 1));
        let w2 = core::ptr::read(w.add(i + 2));
        let w3 = core::ptr::read(w.add(i + 3));
        let w4 = core::ptr::read(w.add(i + 4));
        let w5 = core::ptr::read(w.add(i + 5));
        let w6 = core::ptr::read(w.add(i + 6));
        let w7 = core::ptr::read(w.add(i + 7));

        core::ptr::write(out.add(i),     x0 * rsqrt * w0);
        core::ptr::write(out.add(i + 1), x1 * rsqrt * w1);
        core::ptr::write(out.add(i + 2), x2 * rsqrt * w2);
        core::ptr::write(out.add(i + 3), x3 * rsqrt * w3);
        core::ptr::write(out.add(i + 4), x4 * rsqrt * w4);
        core::ptr::write(out.add(i + 5), x5 * rsqrt * w5);
        core::ptr::write(out.add(i + 6), x6 * rsqrt * w6);
        core::ptr::write(out.add(i + 7), x7 * rsqrt * w7);
        i += 8;
    }

    // Scalar remainder
    while i < n {
        let x_val = core::ptr::read(x.add(i));
        let w_val = core::ptr::read(w.add(i));
        core::ptr::write(out.add(i), x_val * rsqrt * w_val);
        i += 1;
    }
}

/// Fast reciprocal square root with Newton-Raphson refinement.
///
/// Uses the Quake III method as initial estimate, then one NR step:
///   rsqrt_refined = 0.5 * rsqrt * (3 - x * rsqrt * rsqrt)
///
/// Accuracy: ~22 bits after refinement (sufficient for f32).
#[inline(always)]
fn rsqrt_nr(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }

    // Initial estimate via bit manipulation (Quake III)
    let half = 0.5 * x;
    let mut i = x.to_bits();
    i = 0x5f3759df - (i >> 1);
    let mut y = f32::from_bits(i);

    // Newton-Raphson refinement step
    y = y * (1.5 - half * y * y);
    // Second iteration for extra precision
    y = y * (1.5 - half * y * y);

    y
}

// COMPLETE: src/runtime/rmsnorm.rs | ~115 lines | key types: rmsnorm_forward, rsqrt_nr
