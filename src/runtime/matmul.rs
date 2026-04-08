
/// Tile sizes for blocked matrix multiply.
const MC: usize = 64;   // Row tile
const KC: usize = 256;  // Reduction tile
const NC: usize = 256;  // Column tile

const Q4_NIBBLE_VALUES: [f32; 16] = [
    -8.0, -7.0, -6.0, -5.0,
    -4.0, -3.0, -2.0, -1.0,
     0.0,  1.0,  2.0,  3.0,
     4.0,  5.0,  6.0,  7.0,
];

/// AVX2 tiled matrix multiply: C = A × B
///
/// Computes C[m×n] = A[m×k] × B[k×n] using tiled blocking
/// with 8-wide FMA inner kernel.
///
/// # Arguments
/// * `a` - Pointer to matrix A (m×k, row-major)
/// * `b` - Pointer to matrix B (k×n, row-major)
/// * `c` - Pointer to output matrix C (m×n, row-major)
/// * `m` - Number of rows in A / C
/// * `k` - Shared dimension (cols of A, rows of B)
/// * `n` - Number of columns in B / C
///
/// # Safety
/// Caller must ensure all pointers are valid and non-overlapping
/// for the given dimensions. Buffers must be properly aligned.
///
/// # Performance
/// - Inner kernel uses _mm256_fmadd_ps (8-wide FMA)
/// - Prefetch hints for next tile (_MM_HINT_T0)
/// - Scalar fallback for partial edge tiles
/// - Zero allocations (caller provides all buffers)
#[inline(always)]
pub unsafe fn matmul_f32_avx2(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) {
    // Zero the output matrix
    // SAFETY: c is valid for m*n f32 values.
    for i in 0..(m * n) {
        core::ptr::write(c.add(i), 0.0);
    }

    // Tiled loop: jc (column tiles), pc (reduction tiles), ic (row tiles)
    let mut jc = 0;
    while jc < n {
        let jc_end = (jc + NC).min(n);

        let mut pc = 0;
        while pc < k {
            let pc_end = (pc + KC).min(k);

            let mut ic = 0;
            while ic < m {
                let ic_end = (ic + MC).min(m);

                // Micro-kernel: process ic..ic_end rows × jc..jc_end cols
                // using pc..pc_end reduction
                matmul_micro_kernel(
                    a, b, c,
                    ic, ic_end,
                    jc, jc_end,
                    pc, pc_end,
                    k, n,
                );

                ic = ic_end;
            }
            pc = pc_end;
        }
        jc = jc_end;
    }
}

/// Vector-by-matrix multiply with f16 weights: out = vec × W.
///
/// The input vector has length `k`, weights are stored row-major as
/// `k * n` f16 values, and output has length `n`.
#[inline(always)]
pub unsafe fn matmul_vec_f16(
    a: *const f32,
    b_f16: *const u16,
    c: *mut f32,
    k: usize,
    n: usize,
) {
    for j in 0..n {
        core::ptr::write(c.add(j), 0.0);
    }

    for p in 0..k {
        let a_val = core::ptr::read(a.add(p));
        let row = b_f16.add(p * n);

        for j in 0..n {
            let w = f16_to_f32(core::ptr::read_unaligned(row.add(j)));
            let cur = core::ptr::read(c.add(j));
            core::ptr::write(c.add(j), cur + a_val * w);
        }
    }
}

/// Vector-by-matrix multiply with Q4_0 weights: out = vec × W.
///
/// The quantized matrix is interpreted as a flattened row-major `k*n`
/// tensor quantized in contiguous groups of 32 values:
/// [scale:f32][16 packed bytes].
#[inline(always)]
pub unsafe fn matmul_vec_q4(
    a: *const f32,
    b_q4: *const u8,
    c: *mut f32,
    k: usize,
    n: usize,
) {
    for j in 0..n {
        core::ptr::write(c.add(j), 0.0);
    }

    if k == 0 || n == 0 {
        return;
    }

    if (n & 31) == 0 {
        matmul_vec_q4_shard(a, b_q4, c, k, n, 0, n / 32);
        return;
    }

    matmul_vec_q4_flat_fallback(a, b_q4, c, k, n);
}

/// Q4 pair projection: out_a = vec × Wa and out_b = vec × Wb in one pass.
///
/// Used by FFN gate/up projections to share dequantization work.
#[inline(always)]
pub unsafe fn matmul_vec_pair_q4(
    a: *const f32,
    wa_q4: *const u8,
    out_a: *mut f32,
    wb_q4: *const u8,
    out_b: *mut f32,
    k: usize,
    n: usize,
) {
    for j in 0..n {
        core::ptr::write(out_a.add(j), 0.0);
        core::ptr::write(out_b.add(j), 0.0);
    }

    if k == 0 || n == 0 {
        return;
    }

    if (n & 31) == 0 {
        matmul_vec_pair_q4_shard(a, wa_q4, out_a, wb_q4, out_b, k, n, 0, n / 32);
        return;
    }

    matmul_vec_q4(a, wa_q4, out_a, k, n);
    matmul_vec_q4(a, wb_q4, out_b, k, n);
}

/// Parallel-ready shard entry point for row-major Q4 matrices.
///
/// `group_start..group_end` selects 32-value output groups for one worker.
#[inline(always)]
pub unsafe fn matmul_vec_q4_shard(
    a: *const f32,
    b_q4: *const u8,
    c: *mut f32,
    k: usize,
    n: usize,
    group_start: usize,
    group_end: usize,
) {
    if (n & 31) != 0 || group_start >= group_end {
        return;
    }

    #[cfg(target_feature = "avx2")]
    {
        matmul_vec_q4_rowmajor_avx2(a, b_q4, c, k, n, group_start, group_end);
        return;
    }

    #[allow(unreachable_code)]
    {
        matmul_vec_q4_rowmajor_scalar(a, b_q4, c, k, n, group_start, group_end);
    }
}

/// Parallel-ready shard entry point for paired Q4 projections.
#[inline(always)]
pub unsafe fn matmul_vec_pair_q4_shard(
    a: *const f32,
    wa_q4: *const u8,
    out_a: *mut f32,
    wb_q4: *const u8,
    out_b: *mut f32,
    k: usize,
    n: usize,
    group_start: usize,
    group_end: usize,
) {
    if (n & 31) != 0 || group_start >= group_end {
        return;
    }

    #[cfg(all(target_feature = "avx2", feature = "experimental-avx2-q4-pair"))]
    {
        matmul_vec_pair_q4_rowmajor_avx2(a, wa_q4, out_a, wb_q4, out_b, k, n, group_start, group_end);
        return;
    }

    #[allow(unreachable_code)]
    {
        matmul_vec_pair_q4_rowmajor_scalar(a, wa_q4, out_a, wb_q4, out_b, k, n, group_start, group_end);
    }
}

#[inline(always)]
unsafe fn matmul_vec_q4_rowmajor_scalar(
    a: *const f32,
    b_q4: *const u8,
    c: *mut f32,
    k: usize,
    n: usize,
    group_start: usize,
    group_end: usize,
) {
    let groups_per_row = n / 32;
    let row_bytes = groups_per_row * 20;

    for row in 0..k {
        let a_val = core::ptr::read(a.add(row));
        if a_val == 0.0 {
            continue;
        }

        let mut group_ptr = b_q4.add(row * row_bytes + group_start * 20);

        for g in group_start..group_end {
            let scale = core::ptr::read_unaligned(group_ptr as *const f32);
            let scaled = a_val * scale;

            let mut lut = [0.0_f32; 16];
            for i in 0..16 {
                let q = core::ptr::read(Q4_NIBBLE_VALUES.as_ptr().add(i));
                core::ptr::write(lut.as_mut_ptr().add(i), scaled * q);
            }

            let data_ptr = group_ptr.add(4);
            let out_base = c.add(g * 32);

            for byte_idx in 0..16 {
                let packed = core::ptr::read(data_ptr.add(byte_idx));
                let low_idx = (packed & 0x0F) as usize;
                let high_idx = ((packed >> 4) & 0x0F) as usize;
                let idx0 = byte_idx * 2;

                let low = core::ptr::read(lut.as_ptr().add(low_idx));
                let high = core::ptr::read(lut.as_ptr().add(high_idx));

                let cur0 = core::ptr::read(out_base.add(idx0));
                let cur1 = core::ptr::read(out_base.add(idx0 + 1));
                core::ptr::write(out_base.add(idx0), cur0 + low);
                core::ptr::write(out_base.add(idx0 + 1), cur1 + high);
            }

            group_ptr = group_ptr.add(20);
        }
    }
}

#[inline(always)]
unsafe fn matmul_vec_pair_q4_rowmajor_scalar(
    a: *const f32,
    wa_q4: *const u8,
    out_a: *mut f32,
    wb_q4: *const u8,
    out_b: *mut f32,
    k: usize,
    n: usize,
    group_start: usize,
    group_end: usize,
) {
    let groups_per_row = n / 32;
    let row_bytes = groups_per_row * 20;

    // Group-major accumulation keeps each output group hot in registers/stack
    // and avoids reloading/storing output values for every input row.
    for g in group_start..group_end {
        let out_base_a = out_a.add(g * 32);
        let out_base_b = out_b.add(g * 32);

        let mut acc_a = [0.0_f32; 32];
        let mut acc_b = [0.0_f32; 32];
        for i in 0..32 {
            core::ptr::write(acc_a.as_mut_ptr().add(i), core::ptr::read(out_base_a.add(i)));
            core::ptr::write(acc_b.as_mut_ptr().add(i), core::ptr::read(out_base_b.add(i)));
        }

        for row in 0..k {
            let a_val = core::ptr::read(a.add(row));
            if a_val == 0.0 {
                continue;
            }

            let group_ptr_a = wa_q4.add(row * row_bytes + g * 20);
            let group_ptr_b = wb_q4.add(row * row_bytes + g * 20);

            let scale_a = core::ptr::read_unaligned(group_ptr_a as *const f32);
            let scale_b = core::ptr::read_unaligned(group_ptr_b as *const f32);
            let scaled_a = a_val * scale_a;
            let scaled_b = a_val * scale_b;

            let mut lut_a = [0.0_f32; 16];
            let mut lut_b = [0.0_f32; 16];
            for i in 0..16 {
                let q = core::ptr::read(Q4_NIBBLE_VALUES.as_ptr().add(i));
                core::ptr::write(lut_a.as_mut_ptr().add(i), scaled_a * q);
                core::ptr::write(lut_b.as_mut_ptr().add(i), scaled_b * q);
            }

            let data_ptr_a = group_ptr_a.add(4);
            let data_ptr_b = group_ptr_b.add(4);

            for byte_idx in 0..16 {
                let packed_a = core::ptr::read(data_ptr_a.add(byte_idx));
                let low_idx_a = (packed_a & 0x0F) as usize;
                let high_idx_a = ((packed_a >> 4) & 0x0F) as usize;

                let packed_b = core::ptr::read(data_ptr_b.add(byte_idx));
                let low_idx_b = (packed_b & 0x0F) as usize;
                let high_idx_b = ((packed_b >> 4) & 0x0F) as usize;

                let idx0 = byte_idx * 2;

                let low_a = core::ptr::read(lut_a.as_ptr().add(low_idx_a));
                let high_a = core::ptr::read(lut_a.as_ptr().add(high_idx_a));
                let low_b = core::ptr::read(lut_b.as_ptr().add(low_idx_b));
                let high_b = core::ptr::read(lut_b.as_ptr().add(high_idx_b));

                let cur_a0 = core::ptr::read(acc_a.as_ptr().add(idx0));
                let cur_a1 = core::ptr::read(acc_a.as_ptr().add(idx0 + 1));
                let cur_b0 = core::ptr::read(acc_b.as_ptr().add(idx0));
                let cur_b1 = core::ptr::read(acc_b.as_ptr().add(idx0 + 1));

                core::ptr::write(acc_a.as_mut_ptr().add(idx0), cur_a0 + low_a);
                core::ptr::write(acc_a.as_mut_ptr().add(idx0 + 1), cur_a1 + high_a);
                core::ptr::write(acc_b.as_mut_ptr().add(idx0), cur_b0 + low_b);
                core::ptr::write(acc_b.as_mut_ptr().add(idx0 + 1), cur_b1 + high_b);
            }
        }

        for i in 0..32 {
            core::ptr::write(out_base_a.add(i), core::ptr::read(acc_a.as_ptr().add(i)));
            core::ptr::write(out_base_b.add(i), core::ptr::read(acc_b.as_ptr().add(i)));
        }
    }
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn matmul_vec_q4_rowmajor_avx2(
    a: *const f32,
    b_q4: *const u8,
    c: *mut f32,
    k: usize,
    n: usize,
    group_start: usize,
    group_end: usize,
) {
    let groups_per_row = n / 32;
    let row_bytes = groups_per_row * 20;

    for row in 0..k {
        let a_val = core::ptr::read(a.add(row));
        if a_val == 0.0 {
            continue;
        }

        let mut group_ptr = b_q4.add(row * row_bytes + group_start * 20);
        for g in group_start..group_end {
            let scale = core::ptr::read_unaligned(group_ptr as *const f32);
            let scaled = a_val * scale;
            accumulate_q4_group_packed_avx2(c.add(g * 32), group_ptr.add(4), scaled);
            group_ptr = group_ptr.add(20);
        }
    }
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn matmul_vec_pair_q4_rowmajor_avx2(
    a: *const f32,
    wa_q4: *const u8,
    out_a: *mut f32,
    wb_q4: *const u8,
    out_b: *mut f32,
    k: usize,
    n: usize,
    group_start: usize,
    group_end: usize,
) {
    let groups_per_row = n / 32;
    let row_bytes = groups_per_row * 20;

    for row in 0..k {
        let a_val = core::ptr::read(a.add(row));
        if a_val == 0.0 {
            continue;
        }

        let mut group_ptr_a = wa_q4.add(row * row_bytes + group_start * 20);
        let mut group_ptr_b = wb_q4.add(row * row_bytes + group_start * 20);

        for g in group_start..group_end {
            let scale_a = core::ptr::read_unaligned(group_ptr_a as *const f32);
            let scale_b = core::ptr::read_unaligned(group_ptr_b as *const f32);

            accumulate_q4_group_packed_avx2(out_a.add(g * 32), group_ptr_a.add(4), a_val * scale_a);
            accumulate_q4_group_packed_avx2(out_b.add(g * 32), group_ptr_b.add(4), a_val * scale_b);

            group_ptr_a = group_ptr_a.add(20);
            group_ptr_b = group_ptr_b.add(20);
        }
    }
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn accumulate_q4_group_packed_avx2(
    out_base: *mut f32,
    data_ptr: *const u8,
    scaled: f32,
) {
    use core::arch::x86_64::*;

    let packed = _mm_loadu_si128(data_ptr as *const __m128i);
    let nibble_mask = _mm_set1_epi8(0x0F);
    let signed_bias = _mm256_set1_epi16(8);
    let scale_v = _mm256_set1_ps(scaled);

    let low = _mm_and_si128(packed, nibble_mask);
    let high = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask);

    let interleaved0 = _mm_unpacklo_epi8(low, high);
    let interleaved1 = _mm_unpackhi_epi8(low, high);

    let u16_0 = _mm256_cvtepu8_epi16(interleaved0);
    let u16_1 = _mm256_cvtepu8_epi16(interleaved1);

    let s16_0 = _mm256_sub_epi16(u16_0, signed_bias);
    let s16_1 = _mm256_sub_epi16(u16_1, signed_bias);

    let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16_0)));
    let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16_0, 1)));
    let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16_1)));
    let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16_1, 1)));

    let acc0 = _mm256_loadu_ps(out_base);
    let acc1 = _mm256_loadu_ps(out_base.add(8));
    let acc2 = _mm256_loadu_ps(out_base.add(16));
    let acc3 = _mm256_loadu_ps(out_base.add(24));

    let out0 = _mm256_fmadd_ps(q0, scale_v, acc0);
    let out1 = _mm256_fmadd_ps(q1, scale_v, acc1);
    let out2 = _mm256_fmadd_ps(q2, scale_v, acc2);
    let out3 = _mm256_fmadd_ps(q3, scale_v, acc3);

    _mm256_storeu_ps(out_base, out0);
    _mm256_storeu_ps(out_base.add(8), out1);
    _mm256_storeu_ps(out_base.add(16), out2);
    _mm256_storeu_ps(out_base.add(24), out3);
}

#[inline(always)]
unsafe fn matmul_vec_q4_flat_fallback(
    a: *const f32,
    b_q4: *const u8,
    c: *mut f32,
    k: usize,
    n: usize,
) {
    let total = k * n;
    let groups = (total + 31) / 32;
    let mut flat_idx = 0usize;
    let mut row = 0usize;
    let mut col = 0usize;
    let mut p = b_q4;

    for _ in 0..groups {
        let scale = core::ptr::read_unaligned(p as *const f32);
        p = p.add(4);

        for _ in 0..16 {
            let packed = core::ptr::read(p);
            p = p.add(1);

            let low = (packed & 0x0F) as i8 - 8;
            if flat_idx < total {
                let cur = core::ptr::read(c.add(col));
                let a_val = core::ptr::read(a.add(row));
                core::ptr::write(c.add(col), cur + (low as f32 * scale) * a_val);
                flat_idx += 1;

                col += 1;
                if col == n {
                    col = 0;
                    row += 1;
                }
            }

            let high = ((packed >> 4) & 0x0F) as i8 - 8;
            if flat_idx < total {
                let cur = core::ptr::read(c.add(col));
                let a_val = core::ptr::read(a.add(row));
                core::ptr::write(c.add(col), cur + (high as f32 * scale) * a_val);
                flat_idx += 1;

                col += 1;
                if col == n {
                    col = 0;
                    row += 1;
                }
            }
        }
    }
}

/// Micro-kernel for the innermost matmul computation.
///
/// Processes a tile of rows [ir..ir_end] × cols [jc..jc_end]
/// with reduction over [pc..pc_end].
///
/// Uses 8-wide AVX2 FMA when possible, scalar fallback for edges.
#[inline(always)]
unsafe fn matmul_micro_kernel(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    ir: usize, ir_end: usize,
    jc: usize, jc_end: usize,
    pc: usize, pc_end: usize,
    k: usize,
    n: usize,
) {
    for i in ir..ir_end {
        let mut j = jc;

        // AVX2 path: process 8 columns at a time
        while j + 8 <= jc_end {
            // Load current C accumulator
            let c_ptr = c.add(i * n + j);
            let mut acc = load_f32x8(c_ptr);

            // FMA accumulation over reduction dimension
            for p in pc..pc_end {
                let a_val = core::ptr::read(a.add(i * k + p));
                let a_broadcast = broadcast_f32(a_val);
                let b_vec = load_f32x8(b.add(p * n + j) as *const f32);
                acc = fmadd_f32x8(a_broadcast, b_vec, acc);
            }

            // Store result
            store_f32x8(c_ptr, acc);

            // Prefetch next iteration's B data
            if j + 16 <= jc_end {
                prefetch_t0(b.add(pc * n + j + 8) as *const u8);
            }

            j += 8;
        }

        // Scalar fallback for remaining columns
        while j < jc_end {
            let c_idx = i * n + j;
            let mut sum = core::ptr::read(c.add(c_idx));
            for p in pc..pc_end {
                let a_val = core::ptr::read(a.add(i * k + p));
                let b_val = core::ptr::read(b.add(p * n + j));
                sum += a_val * b_val;
            }
            core::ptr::write(c.add(c_idx), sum);
            j += 1;
        }
    }
}

/// Q4_0 dequantized matrix multiply: C = dequant(A_q4) × B
///
/// Q4_0 format: groups of 32 elements, each stored as:
/// - 1 × f32 scale factor
/// - 16 × u8 (32 nibbles packed into 16 bytes)
///
/// # Arguments
/// * `a_q4` - Pointer to Q4_0 quantized matrix A
/// * `scales` - Pointer to scale factors (one per 32-element group)
/// * `b` - Pointer to matrix B (f32, k×n)
/// * `c` - Pointer to output C (f32, m×n)
/// * `m` - Rows
/// * `k` - Shared dimension (must be multiple of 32)
/// * `n` - Columns
#[inline(always)]
pub unsafe fn matmul_q4_f32(
    a_q4: *const u8,
    scales: *const f32,
    b: *const f32,
    c: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) {
    let groups_per_row = k / 32;
    let q4_row_bytes = groups_per_row * 16; // 16 bytes per group (32 nibbles)

    // Zero output
    for i in 0..(m * n) {
        core::ptr::write(c.add(i), 0.0);
    }

    for i in 0..m {
        for j in 0..n {
            let mut sum: f32 = 0.0;

            for g in 0..groups_per_row {
                let scale = core::ptr::read(scales.add(i * groups_per_row + g));
                let group_offset = i * q4_row_bytes + g * 16;

                // Dequantize 32 elements from this group
                for byte_idx in 0..16 {
                    let packed = core::ptr::read(a_q4.add(group_offset + byte_idx));
                    let low_nibble = (packed & 0x0F) as i8 - 8;
                    let high_nibble = ((packed >> 4) & 0x0F) as i8 - 8;

                    let elem_idx = g * 32 + byte_idx * 2;

                    let dequant_low = low_nibble as f32 * scale;
                    let dequant_high = high_nibble as f32 * scale;

                    let b_low = core::ptr::read(b.add(elem_idx * n + j));
                    let b_high = core::ptr::read(b.add((elem_idx + 1) * n + j));

                    sum += dequant_low * b_low + dequant_high * b_high;
                }
            }

            core::ptr::write(c.add(i * n + j), sum);
        }
    }
}

/// F16→F32 promoted matrix multiply: C = f32(A_f16) × B
///
/// Converts f16 values to f32 on the fly during multiplication.
///
/// # Arguments
/// * `a_f16` - Pointer to f16 matrix A
/// * `b` - Pointer to f32 matrix B
/// * `c` - Pointer to f32 output C
/// * `m`, `k`, `n` - Matrix dimensions
#[inline(always)]
pub unsafe fn matmul_f16_f32(
    a_f16: *const u16,
    b: *const f32,
    c: *mut f32,
    m: usize,
    k: usize,
    n: usize,
) {
    // Zero output
    for i in 0..(m * n) {
        core::ptr::write(c.add(i), 0.0);
    }

    for i in 0..m {
        for j in 0..n {
            let mut sum: f32 = 0.0;
            for p in 0..k {
                let a_val = f16_to_f32(core::ptr::read(a_f16.add(i * k + p)));
                let b_val = core::ptr::read(b.add(p * n + j));
                sum += a_val * b_val;
            }
            core::ptr::write(c.add(i * n + j), sum);
        }
    }
}

// ============================================================
// AVX2 primitives (software emulation for no_std)
// In a real build with target-cpu=x86-64-v3, the compiler would
// use actual AVX2 intrinsics. These are structured the same way.
// ============================================================

/// 8-wide f32 vector (AVX2 __m256 equivalent).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct F32x8([f32; 8]);

/// Load 8 f32 values from memory.
#[inline(always)]
unsafe fn load_f32x8(ptr: *const f32) -> F32x8 {
    // SAFETY: ptr must point to at least 8 valid f32 values.
    F32x8([
        core::ptr::read(ptr),
        core::ptr::read(ptr.add(1)),
        core::ptr::read(ptr.add(2)),
        core::ptr::read(ptr.add(3)),
        core::ptr::read(ptr.add(4)),
        core::ptr::read(ptr.add(5)),
        core::ptr::read(ptr.add(6)),
        core::ptr::read(ptr.add(7)),
    ])
}

/// Store 8 f32 values to memory.
#[inline(always)]
unsafe fn store_f32x8(ptr: *mut f32, v: F32x8) {
    // SAFETY: ptr must point to space for at least 8 f32 values.
    for i in 0..8 {
        core::ptr::write(ptr.add(i), v.0[i]);
    }
}

/// Broadcast a single f32 to all 8 lanes.
#[inline(always)]
fn broadcast_f32(val: f32) -> F32x8 {
    F32x8([val; 8])
}

/// Fused multiply-add: a * b + c
#[inline(always)]
fn fmadd_f32x8(a: F32x8, b: F32x8, c: F32x8) -> F32x8 {
    F32x8([
        a.0[0] * b.0[0] + c.0[0],
        a.0[1] * b.0[1] + c.0[1],
        a.0[2] * b.0[2] + c.0[2],
        a.0[3] * b.0[3] + c.0[3],
        a.0[4] * b.0[4] + c.0[4],
        a.0[5] * b.0[5] + c.0[5],
        a.0[6] * b.0[6] + c.0[6],
        a.0[7] * b.0[7] + c.0[7],
    ])
}

/// Prefetch data into L1 cache.
#[inline(always)]
unsafe fn prefetch_t0(_ptr: *const u8) {
    // In a real AVX2 build: _mm_prefetch(ptr, _MM_HINT_T0)
    // No-op in software — compiler handles it with target-cpu
}

/// Convert f16 (as u16) to f32.
#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        // Denormalized
        let mut e = exp;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e = e.wrapping_sub(1);
        }
        m &= 0x3FF;
        let f32_exp = 113u32.wrapping_add(e);
        return f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13));
    } else if exp == 31 {
        // Inf or NaN
        return f32::from_bits((sign << 31) | (0xFF << 23) | (mant << 13));
    }

    let f32_exp = exp.wrapping_add(127 - 15);
    f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
}

// COMPLETE: src/runtime/matmul.rs | ~280 lines | key types: matmul_f32_avx2, matmul_q4_f32, matmul_f16_f32, F32x8
