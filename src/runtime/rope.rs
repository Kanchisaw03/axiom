
use core::f32::consts::PI;

/// Precomputed Rotary Positional Embedding (RoPE) table.
///
/// Stores interleaved cos/sin values for all positions and dimensions.
/// Layout: for each pos p in 0..max_seq_len, for each dim i in 0..head_dim/2:
///   storage[p * head_dim + 2*i]     = cos(p * theta_i)
///   storage[p * head_dim + 2*i + 1] = sin(p * theta_i)
/// where theta_i = base^(-2i / head_dim)
///
/// # Invariants
/// - `storage` must hold at least `max_seq_len * head_dim` f32 values
/// - Precomputed once during init, read-only during inference
pub struct RoPETable {
    /// Pointer to interleaved cos/sin storage.
    pub cos_sin: *const f32,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// Head dimension (must be even).
    pub head_dim: usize,
    /// RoPE base frequency.
    pub base: f32,
}

impl RoPETable {
    /// Precompute the RoPE table.
    ///
    /// For each position and dimension pair, computes cos(pos * theta)
    /// and sin(pos * theta) using Taylor series (no libm dependency).
    ///
    /// # Arguments
    /// * `max_seq_len` - Maximum positions to precompute
    /// * `head_dim` - Dimension per head (must be even)
    /// * `base` - Base frequency (typically 10000.0 for LLaMA)
    /// * `storage` - Mutable storage for the table (must be >= max_seq_len * head_dim f32s)
    ///
    /// # Returns
    /// A RoPETable ready for use in attention computation.
    #[cold]
    pub fn precompute(
        max_seq_len: usize,
        head_dim: usize,
        base: f32,
        storage: *mut f32,
    ) -> Self {
        let half_dim = head_dim / 2;

        for pos in 0..max_seq_len {
            for i in 0..half_dim {
                // theta_i = base^(-2i / head_dim)
                let exponent = -2.0 * (i as f32) / (head_dim as f32);
                let theta_i = pow_approx(base, exponent);
                let angle = pos as f32 * theta_i;

                // Reduce angle to [-π, π] for Taylor accuracy
                let reduced = reduce_angle(angle);
                let cos_val = cos_taylor(reduced);
                let sin_val = sin_taylor(reduced);

                let idx = pos * head_dim + 2 * i;
                // SAFETY: storage is large enough (caller invariant).
                unsafe {
                    core::ptr::write(storage.add(idx), cos_val);
                    core::ptr::write(storage.add(idx + 1), sin_val);
                }
            }
        }

        crate::println!("[ROPE] Precomputed table: {} positions x {} dims, base={:.1}",
            max_seq_len, head_dim, base);

        RoPETable {
            cos_sin: storage as *const f32,
            max_seq_len,
            head_dim,
            base,
        }
    }

    /// Apply RoPE rotation to query and key vectors.
    ///
    /// For each head, processes pairs of elements (even, odd)
    /// and applies the complex rotation:
    ///   rotated_even = x_even * cos - x_odd * sin
    ///   rotated_odd  = x_even * sin + x_odd * cos
    ///
    /// # Arguments
    /// * `q` - Query vector [num_heads * head_dim] (modified in-place)
    /// * `k` - Key vector [num_kv_heads * head_dim] (modified in-place)
    /// * `pos` - Current position in the sequence
    /// * `num_heads` - Number of query heads
    /// * `num_kv_heads` - Number of key/value heads
    /// * `head_dim` - Dimension per head
    ///
    /// # Hot path — zero allocations.
    #[inline(always)]
    pub fn apply(
        &self,
        q: *mut f32,
        k: *mut f32,
        pos: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) {
        let half_dim = head_dim / 2;
        let table_offset = pos * head_dim;

        // Apply to Q (all heads)
        for h in 0..num_heads {
            let head_offset = h * head_dim;
            for i in 0..half_dim {
                let table_idx = table_offset + 2 * i;
                // SAFETY: table_idx is within the precomputed table bounds
                // (pos < max_seq_len and 2*i + 1 < head_dim).
                // head_offset + 2*i + 1 is within the Q buffer bounds.
                unsafe {
                    let cos_val = core::ptr::read(self.cos_sin.add(table_idx));
                    let sin_val = core::ptr::read(self.cos_sin.add(table_idx + 1));

                    let q_even_ptr = q.add(head_offset + 2 * i);
                    let q_odd_ptr = q.add(head_offset + 2 * i + 1);

                    let x_even = core::ptr::read(q_even_ptr);
                    let x_odd = core::ptr::read(q_odd_ptr);

                    core::ptr::write(q_even_ptr, x_even * cos_val - x_odd * sin_val);
                    core::ptr::write(q_odd_ptr, x_even * sin_val + x_odd * cos_val);
                }
            }
        }

        // Apply to K (KV heads)
        for h in 0..num_kv_heads {
            let head_offset = h * head_dim;
            for i in 0..half_dim {
                let table_idx = table_offset + 2 * i;
                // SAFETY: Same invariants as Q path above.
                unsafe {
                    let cos_val = core::ptr::read(self.cos_sin.add(table_idx));
                    let sin_val = core::ptr::read(self.cos_sin.add(table_idx + 1));

                    let k_even_ptr = k.add(head_offset + 2 * i);
                    let k_odd_ptr = k.add(head_offset + 2 * i + 1);

                    let x_even = core::ptr::read(k_even_ptr);
                    let x_odd = core::ptr::read(k_odd_ptr);

                    core::ptr::write(k_even_ptr, x_even * cos_val - x_odd * sin_val);
                    core::ptr::write(k_odd_ptr, x_even * sin_val + x_odd * cos_val);
                }
            }
        }
    }
}

/// Taylor series sine: sin(x) ≈ x - x³/6 + x⁵/120 - x⁷/5040
///
/// Accurate for |x| < π (use with `reduce_angle` first).
#[inline(always)]
fn sin_taylor(x: f32) -> f32 {
    let x2 = x * x;
    let x3 = x2 * x;
    let x5 = x3 * x2;
    let x7 = x5 * x2;
    x - x3 / 6.0 + x5 / 120.0 - x7 / 5040.0
}

/// Taylor series cosine: cos(x) ≈ 1 - x²/2 + x⁴/24 - x⁶/720
///
/// Accurate for |x| < π (use with `reduce_angle` first).
#[inline(always)]
fn cos_taylor(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x6 = x4 * x2;
    1.0 - x2 / 2.0 + x4 / 24.0 - x6 / 720.0
}

/// Reduce angle to [-π, π] range.
///
/// Uses precomputed 1/(2π) for efficient reduction.
#[inline(always)]
fn reduce_angle(x: f32) -> f32 {
    let inv_2pi: f32 = 1.0 / (2.0 * PI);
    let n = (x * inv_2pi + 0.5) as i32;
    x - n as f32 * 2.0 * PI
}

/// Approximate base^exponent using exp(exponent * ln(base)).
///
/// Uses the identity: aᵇ = e^(b·ln(a))
#[inline(always)]
fn pow_approx(base: f32, exponent: f32) -> f32 {
    exp_approx_rope(exponent * ln_approx(base))
}

/// Approximate natural logarithm.
///
/// Uses the decomposition: ln(x) = ln(2) * log2(x)
/// where log2(x) is extracted from the IEEE754 representation.
#[inline(always)]
fn ln_approx(x: f32) -> f32 {
    if x <= 0.0 {
        return f32::NEG_INFINITY;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as f32 - 127.0;
    let mant_bits = (bits & 0x007FFFFF) | 0x3F800000;
    let mant = f32::from_bits(mant_bits);
    // ln(mantissa) ≈ (mantissa - 1) polynomial
    let m = mant - 1.0;
    let ln_mant = m * (1.0 - m * (0.5 - m * (0.333333 - m * 0.25)));
    exp * 0.6931472 + ln_mant
}

/// Approximate exponential for RoPE precomputation.
#[inline(always)]
fn exp_approx_rope(x: f32) -> f32 {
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

// COMPLETE: src/runtime/rope.rs | ~210 lines | key types: RoPETable, precompute, apply, sin_taylor, cos_taylor
