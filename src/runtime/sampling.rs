
/// Xorshift64 pseudo-random number generator.
///
/// Fast, stateless PRNG suitable for sampling in a no_std environment.
/// Period: 2^64 - 1.
pub struct Xorshift64 {
    /// Current state (must be non-zero).
    state: u64,
}

impl Xorshift64 {
    /// Create a new PRNG with the given seed.
    ///
    /// # Arguments
    /// * `seed` - Initial state (0 is avoided by adding 1)
    #[inline(always)]
    pub fn new(seed: u64) -> Self {
        Xorshift64 {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    /// Generate the next u64 value.
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Generate a random f32 in [0, 1).
    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Token sampler with temperature, top-k, and top-p support.
///
/// # Invariants
/// - vocab_size must match the model's vocabulary
/// - All sampling operations are allocation-free
/// - Uses fixed-size arrays for sorting (max 512 candidates)
pub struct Sampler {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Temperature (0 = greedy, higher = more random).
    pub temperature: f32,
    /// Top-p (nucleus) threshold.
    pub top_p: f32,
    /// Top-k threshold (0 = disabled).
    pub top_k: usize,
    /// Random number generator.
    pub rng: Xorshift64,
}

impl Sampler {
    /// Create a new sampler.
    ///
    /// # Arguments
    /// * `vocab_size` - Size of the model vocabulary
    /// * `temperature` - Sampling temperature
    /// * `top_p` - Nucleus sampling threshold
    /// * `top_k` - Top-k filtering (0 = disabled)
    /// * `seed` - RNG seed
    pub fn new(vocab_size: usize, temperature: f32, top_p: f32, top_k: usize, seed: u64) -> Self {
        Sampler {
            vocab_size,
            temperature,
            top_p,
            top_k,
            rng: Xorshift64::new(seed),
        }
    }

    /// Sample a token from logits.
    ///
    /// Process:
    /// 1. If temperature == 0: return argmax (greedy)
    /// 2. Apply temperature scaling
    /// 3. Softmax
    /// 4. Top-k filtering (if enabled)
    /// 5. Top-p filtering (if enabled)
    /// 6. Sample from distribution
    ///
    /// # Arguments
    /// * `logits` - Raw logits from the model [vocab_size]
    ///
    /// # Returns
    /// Sampled token ID.
    ///
    /// # Hot path — zero allocations (uses fixed arrays).
    #[inline(always)]
    pub fn sample(&mut self, logits: *mut f32) -> u32 {
        let n = self.vocab_size;

        // Greedy decoding
        if self.temperature == 0.0 {
            return unsafe { argmax(logits, n) };
        }

        // Apply temperature
        unsafe {
            let inv_temp = 1.0 / self.temperature;
            for i in 0..n {
                let val = core::ptr::read(logits.add(i));
                core::ptr::write(logits.add(i), val * inv_temp);
            }
        }

        // Softmax
        unsafe { softmax_logits(logits, n); }

        // Top-k + top-p filtering with fixed-size index array
        // Use a fixed array of (probability, index) pairs
        const MAX_CANDIDATES: usize = 512;
        let mut candidates: [(f32, u32); MAX_CANDIDATES] = [(0.0, 0); MAX_CANDIDATES];
        let k = if self.top_k > 0 { self.top_k.min(MAX_CANDIDATES) } else { MAX_CANDIDATES.min(n) };

        // Partial selection: find top-k by probability
        unsafe {
            // Simple approach: find top-k candidates
            for i in 0..k {
                candidates[i] = (f32::NEG_INFINITY, 0);
            }

            for token in 0..n {
                let prob = core::ptr::read(logits.add(token));
                // Find minimum in candidates
                let mut min_idx = 0;
                let mut min_val = candidates[0].0;
                for j in 1..k {
                    if candidates[j].0 < min_val {
                        min_val = candidates[j].0;
                        min_idx = j;
                    }
                }
                if prob > min_val {
                    candidates[min_idx] = (prob, token as u32);
                }
            }

            // Sort candidates by probability (descending) — insertion sort for small k
            for i in 1..k {
                let key = candidates[i];
                let mut j = i;
                while j > 0 && candidates[j - 1].0 < key.0 {
                    candidates[j] = candidates[j - 1];
                    j -= 1;
                }
                candidates[j] = key;
            }
        }

        // Top-p filtering
        let mut cutoff_idx = k;
        if self.top_p < 1.0 {
            let mut cumsum: f32 = 0.0;
            for i in 0..k {
                cumsum += candidates[i].0;
                if cumsum >= self.top_p {
                    cutoff_idx = i + 1;
                    break;
                }
            }
        }

        // Renormalize
        let mut sum: f32 = 0.0;
        for i in 0..cutoff_idx {
            sum += candidates[i].0;
        }

        // Sample
        let mut r = self.rng.next_f32() * sum;
        for i in 0..cutoff_idx {
            r -= candidates[i].0;
            if r <= 0.0 {
                return candidates[i].1;
            }
        }

        // Fallback: return last candidate
        candidates[cutoff_idx.saturating_sub(1)].1
    }
}

/// Argmax over logits — returns token ID with highest value.
///
/// # Hot path — zero allocations.
#[inline(always)]
unsafe fn argmax(logits: *const f32, n: usize) -> u32 {
    let mut max_val = core::ptr::read(logits);
    let mut max_idx: u32 = 0;

    for i in 1..n {
        let val = core::ptr::read(logits.add(i));
        if val > max_val {
            max_val = val;
            max_idx = i as u32;
        }
    }

    max_idx
}

/// Softmax over logits in-place (numerically stable).
#[inline(always)]
unsafe fn softmax_logits(x: *mut f32, n: usize) {
    // Find max
    let mut max_val = core::ptr::read(x);
    for i in 1..n {
        let val = core::ptr::read(x.add(i));
        if val > max_val {
            max_val = val;
        }
    }

    // Exp and sum
    let mut sum: f32 = 0.0;
    for i in 0..n {
        let val = core::ptr::read(x.add(i));
        let exp_val = exp_approx_sample(val - max_val);
        core::ptr::write(x.add(i), exp_val);
        sum += exp_val;
    }

    // Normalize
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for i in 0..n {
            let val = core::ptr::read(x.add(i));
            core::ptr::write(x.add(i), val * inv_sum);
        }
    }
}

/// Approximate exponential for sampling.
#[inline(always)]
fn exp_approx_sample(x: f32) -> f32 {
    if x < -87.0 { return 0.0; }
    if x > 0.0 { return 1.0 + x + x * x * 0.5; }

    let log2e: f32 = 1.442695;
    let t = x * log2e;
    let i = t as i32;
    let f = t - i as f32;

    let p = 1.0 + f * (0.6931472 + f * (0.2402265 + f * (0.0555041 + f * 0.009618)));
    let exp_i = f32::from_bits(((i + 127) as u32) << 23);
    p * exp_i
}

// COMPLETE: src/runtime/sampling.rs | ~220 lines | key types: Sampler, Xorshift64, sample, argmax
