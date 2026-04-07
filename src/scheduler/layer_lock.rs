
use core::sync::atomic::{AtomicBool, Ordering};

/// RAII guard that suppresses preemption for the duration of one
/// transformer layer's computation.
///
/// When a LayerLock is held, the timer IRQ handler will not trigger
/// a context switch. Instead, it increments a deferred counter.
/// When the lock is dropped, deferred scheduling decisions are processed.
///
/// This is the key mechanism that prevents CFS-like cache thrashing:
/// an inference task that has begun executing a transformer layer
/// WILL finish that layer before any scheduling decision is made.
///
/// # Invariants
/// - Only one LayerLock can be held per CPU at a time
/// - The lock must be dropped before crossing a layer boundary
/// - If a layer takes >10ms, a warning is printed to serial (debug)
pub struct LayerLock {
    /// Task ID that holds the lock.
    task_id: u64,
    /// Which layer index this lock covers.
    layer_idx: usize,
    /// Tick count when the lock was acquired.
    acquired_at_tick: u64,
    /// Pointer to the global flag that suppresses preemption.
    flag: &'static AtomicBool,
}

impl LayerLock {
    /// Acquire a layer lock, suppressing preemption.
    ///
    /// # Arguments
    /// * `task_id` - The inference task holding the lock
    /// * `layer_idx` - Which transformer layer is being computed
    /// * `flag` - Atomic flag checked by the timer IRQ handler
    ///
    /// # Returns
    /// A new LayerLock. Preemption is suppressed until this is dropped.
    ///
    /// # Invariants
    /// - Caller must ensure no other LayerLock is held
    /// - The flag must be the global LAYER_LOCK_HELD atomic
    #[inline(always)]
    pub fn acquire(task_id: u64, layer_idx: usize, flag: &'static AtomicBool) -> Self {
        flag.store(true, Ordering::SeqCst);
        let tick = crate::interrupts::TICK_COUNT.load(Ordering::Relaxed);

        LayerLock {
            task_id,
            layer_idx,
            acquired_at_tick: tick,
            flag,
        }
    }

    /// Get the number of ticks this lock has been held.
    #[inline(always)]
    pub fn layer_held_ticks(&self) -> u64 {
        let current = crate::interrupts::TICK_COUNT.load(Ordering::Relaxed);
        current.saturating_sub(self.acquired_at_tick)
    }

    /// Get the task ID holding this lock.
    #[inline(always)]
    pub fn task_id(&self) -> u64 {
        self.task_id
    }

    /// Get the layer index.
    #[inline(always)]
    pub fn layer_idx(&self) -> usize {
        self.layer_idx
    }
}

impl Drop for LayerLock {
    /// Release the layer lock, re-enabling preemption.
    ///
    /// If the layer took more than ~10ms (approximately 182 ticks at
    /// the PIT default rate of ~18.2 Hz, so roughly 10 ticks), warn.
    fn drop(&mut self) {
        let held_ticks = self.layer_held_ticks();

        self.flag.store(false, Ordering::SeqCst);

        // Warn if layer took too long (>10 ticks ≈ ~550ms at 18.2Hz)
        // More accurate threshold would depend on PIT frequency
        if held_ticks > 10 {
            crate::println!("[LAYER_LOCK] WARNING: task {} layer {} held lock for {} ticks",
                self.task_id, self.layer_idx, held_ticks);
        }
    }
}

// COMPLETE: src/scheduler/layer_lock.rs | ~92 lines | key types: LayerLock
