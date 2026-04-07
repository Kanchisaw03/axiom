
/// Maximum token length in bytes.
const MAX_TOKEN_LEN: usize = 32;
/// Maximum number of active tokens during BPE encoding.
const MAX_ACTIVE_TOKENS: usize = 512;
/// Maximum number of merge candidates.
const MAX_MERGE_CANDIDATES: usize = 512;

/// Entry in the tokenizer vocabulary.
///
/// Stored as a flat struct in the weight image's tokenizer section.
#[repr(C)]
pub struct TokenEntry {
    /// BPE merge score (lower = merge first).
    pub score: f32,
    /// Token bytes (null-terminated within MAX_TOKEN_LEN).
    pub token: [u8; MAX_TOKEN_LEN],
    /// Length of the token in bytes.
    pub len: u8,
    /// Padding to align.
    pub _pad: [u8; 3],
}

/// BPE tokenizer operating without heap allocation.
///
/// Uses fixed-size arrays for all operations. Loaded from the
/// tokenizer section of axiom_weights.img.
///
/// # Invariants
/// - vocab pointer must remain valid for kernel lifetime
/// - All encoding/decoding uses stack-allocated fixed arrays
/// - byte_tokens provides fallback for unknown bytes
pub struct Tokenizer {
    /// Pointer to the vocabulary array in the weight image.
    vocab: *const TokenEntry,
    /// Number of entries in the vocabulary.
    pub vocab_size: usize,
    /// BOS (beginning of sequence) token ID.
    pub bos_token: u32,
    /// EOS (end of sequence) token ID.
    pub eos_token: u32,
    /// Byte fallback tokens: token ID for each raw byte value.
    byte_tokens: [u32; 256],
}

impl Tokenizer {
    /// Load tokenizer from raw memory.
    ///
    /// The tokenizer data format in axiom_weights.img is:
    /// - [u32] vocab_size
    /// - [u32] bos_token_id
    /// - [u32] eos_token_id
    /// - [TokenEntry × vocab_size] vocabulary
    ///
    /// # Arguments
    /// * `data` - Pointer to the tokenizer data
    /// * `size` - Size of the tokenizer data in bytes
    ///
    /// # Safety
    /// - `data` must be valid for `size` bytes
    /// - Data must be in the expected format from pack_weights.py
    #[cold]
    pub unsafe fn from_raw(data: *const u8, size: usize) -> Self {
        if size < 12 {
            crate::println!("[TOKENIZER] FATAL: Tokenizer data too small: {} bytes", size);
            loop { x86_64::instructions::hlt(); }
        }

        // Parse header
        let vocab_size = core::ptr::read_unaligned(data as *const u32) as usize;
        let bos_token = core::ptr::read_unaligned(data.add(4) as *const u32);
        let eos_token = core::ptr::read_unaligned(data.add(8) as *const u32);

        let vocab_ptr = data.add(12) as *const TokenEntry;
        let entry_size = core::mem::size_of::<TokenEntry>();
        let expected_size = 12 + vocab_size * entry_size;

        if size < expected_size {
            crate::println!("[TOKENIZER] WARNING: Expected {}B but got {}B for vocab_size={}",
                expected_size, size, vocab_size);
        }

        // Build byte fallback table
        let mut byte_tokens = [0u32; 256];
        for b in 0..256u32 {
            // Search for single-byte tokens
            byte_tokens[b as usize] = 0; // fallback to token 0
            for t in 0..vocab_size {
                let entry = &*vocab_ptr.add(t);
                if entry.len == 1 && entry.token[0] == b as u8 {
                    byte_tokens[b as usize] = t as u32;
                    break;
                }
            }
        }

        crate::println!("[TOKENIZER] Loaded: vocab_size={} bos={} eos={}",
            vocab_size, bos_token, eos_token);

        Tokenizer {
            vocab: vocab_ptr,
            vocab_size,
            bos_token,
            eos_token,
            byte_tokens,
        }
    }

    /// Encode text to token IDs using BPE.
    ///
    /// # Algorithm
    /// 1. Initialize each byte as a separate token
    /// 2. Repeatedly find the best merge (lowest score pair)
    /// 3. Apply merge until no improvement
    ///
    /// Uses fixed-size arrays — no heap allocation.
    ///
    /// # Arguments
    /// * `text` - Input text bytes
    /// * `output` - Output token ID buffer
    ///
    /// # Returns
    /// Number of tokens written to output.
    pub fn encode(&self, text: &[u8], output: &mut [u32]) -> usize {
        if text.is_empty() {
            return 0;
        }

        // Initialize: each byte is a token
        let mut active: [u32; MAX_ACTIVE_TOKENS] = [0; MAX_ACTIVE_TOKENS];
        let mut active_len = text.len().min(MAX_ACTIVE_TOKENS);

        for i in 0..active_len {
            active[i] = self.byte_tokens[text[i] as usize];
        }

        // BPE merge loop
        loop {
            let mut best_score: f32 = f32::MAX;
            let mut best_idx: usize = usize::MAX;
            let mut best_token: u32 = 0;

            // Find best merge pair
            for i in 0..active_len.saturating_sub(1) {
                // Look up the merged pair in vocabulary
                if let Some((merged_token, score)) = self.find_merge(active[i], active[i + 1]) {
                    if score < best_score {
                        best_score = score;
                        best_idx = i;
                        best_token = merged_token;
                    }
                }
            }

            if best_idx == usize::MAX {
                break; // No more merges possible
            }

            // Apply merge: replace pair at best_idx with merged token
            active[best_idx] = best_token;
            // Shift remaining tokens left
            for j in (best_idx + 1)..(active_len - 1) {
                active[j] = active[j + 1];
            }
            active_len -= 1;
        }

        // Copy to output
        let copy_len = active_len.min(output.len());
        for i in 0..copy_len {
            output[i] = active[i];
        }

        copy_len
    }

    /// Decode a token ID to bytes.
    ///
    /// # Arguments
    /// * `token_id` - Token to decode
    /// * `output` - Output byte buffer
    ///
    /// # Returns
    /// Number of bytes written.
    pub fn decode(&self, token_id: u32, output: &mut [u8]) -> usize {
        if (token_id as usize) >= self.vocab_size {
            // Unknown token — return single byte fallback
            if !output.is_empty() {
                output[0] = b'?';
            }
            return 1;
        }

        // SAFETY: token_id is within vocab_size bounds.
        let entry = unsafe { &*self.vocab.add(token_id as usize) };
        let len = (entry.len as usize).min(output.len());
        output[..len].copy_from_slice(&entry.token[..len]);
        len
    }

    /// Find a merge for two adjacent tokens.
    ///
    /// Binary-searches the vocabulary for a token that equals
    /// the concatenation of the two input tokens' strings.
    ///
    /// # Returns
    /// `Some((merged_token_id, score))` if found, `None` otherwise.
    fn find_merge(&self, t1: u32, t2: u32) -> Option<(u32, f32)> {
        if (t1 as usize) >= self.vocab_size || (t2 as usize) >= self.vocab_size {
            return None;
        }

        // Get the strings for both tokens
        // SAFETY: t1 and t2 are within vocab bounds.
        let e1 = unsafe { &*self.vocab.add(t1 as usize) };
        let e2 = unsafe { &*self.vocab.add(t2 as usize) };

        let len1 = e1.len as usize;
        let len2 = e2.len as usize;
        let merged_len = len1 + len2;

        if merged_len > MAX_TOKEN_LEN {
            return None;
        }

        // Build merged string
        let mut merged = [0u8; MAX_TOKEN_LEN];
        merged[..len1].copy_from_slice(&e1.token[..len1]);
        merged[len1..merged_len].copy_from_slice(&e2.token[..len2]);

        // Linear search for merged token (could be binary search with sorted vocab)
        let mut best: Option<(u32, f32)> = None;
        for t in 0..self.vocab_size {
            // SAFETY: t is within vocab bounds.
            let entry = unsafe { &*self.vocab.add(t) };
            if entry.len as usize == merged_len {
                if &entry.token[..merged_len] == &merged[..merged_len] {
                    match best {
                        None => best = Some((t as u32, entry.score)),
                        Some((_, s)) if entry.score < s => {
                            best = Some((t as u32, entry.score));
                        }
                        _ => {}
                    }
                }
            }
        }

        best
    }
}

// COMPLETE: src/runtime/tokenizer.rs | ~210 lines | key types: Tokenizer, TokenEntry, encode, decode
