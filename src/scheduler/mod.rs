
pub mod layer_lock;

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use lazy_static::lazy_static;
use spin::Mutex;

use layer_lock::LayerLock;

/// Unique identifier for an inference task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TaskId(pub u64);

/// Maximum number of concurrent inference tasks.
const MAX_TASKS: usize = 8;

/// Execution phase of an inference task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferencePhase {
    /// Processing input tokens (batch mode).
    Prefill {
        /// Current token index being processed.
        token_idx: u32,
        /// Total tokens in the prompt.
        total: u32,
    },
    /// Generating output tokens one at a time.
    Decode {
        /// Number of tokens generated so far.
        token_num: u32,
    },
    /// Inference is complete.
    Complete,
}

/// State of an inference task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    /// Task is ready to be scheduled.
    Ready,
    /// Task is currently executing on a CPU.
    Running,
    /// Task is waiting for weights to be streamed.
    WaitingForWeights {
        /// Which layer's weights are needed.
        layer: usize,
    },
    /// Task finished a layer, ready for next.
    LayerComplete {
        /// Which layer was just completed.
        layer: usize,
    },
    /// Task has finished all work.
    Done,
}

/// A single inference task tracked by the scheduler.
#[derive(Debug)]
pub struct InferenceTask {
    /// Unique identifier.
    pub id: TaskId,
    /// Model identifier (for multi-model support).
    pub model_id: u32,
    /// Current execution state.
    pub state: TaskState,
    /// Current transformer layer being processed.
    pub current_layer: usize,
    /// Total layers in the model.
    pub total_layers: usize,
    /// Current inference phase.
    pub current_phase: InferencePhase,
    /// Handle to this task's KV cache.
    pub kv_handle: Option<crate::memory::tensor::RegionHandle>,
    /// Tick when this task started.
    pub start_tick: u64,
    /// Tick when last layer completed.
    pub last_layer_tick: u64,
    /// Total tokens generated.
    pub tokens_generated: u32,
}

/// Scheduler statistics snapshot.
#[derive(Debug, Clone, Copy)]
pub struct SchedulerStats {
    /// Number of times preemption was deferred due to layer lock.
    pub preemptions_prevented: u64,
    /// Number of timer ticks processed.
    pub total_ticks: u64,
    /// Number of tasks submitted.
    pub tasks_submitted: u64,
    /// Number of tasks completed.
    pub tasks_completed: u64,
    /// Number of layer boundaries crossed.
    pub layer_boundaries: u64,
}

/// Inference-aware scheduler.
///
/// Uses fixed-size arrays (no heap allocation) to manage inference
/// tasks. The key invariant: a task that has begun executing a
/// transformer layer will finish that layer before any scheduling
/// decision is made.
///
/// # Invariants
/// - `layer_lock_held` is checked by the timer IRQ handler
/// - When held, preemptions are deferred (counter incremented)
/// - All methods are allocation-free
/// - Task array is fixed-size with Option wrapping
pub struct InferenceScheduler {
    /// Fixed-size task array.
    tasks: [Option<InferenceTask>; MAX_TASKS],
    /// Circular ready queue.
    ready_queue: [Option<TaskId>; MAX_TASKS],
    /// Ready queue head index.
    ready_head: usize,
    /// Ready queue tail index.
    ready_tail: usize,
    /// Next task ID to assign.
    next_task_id: u64,
    /// Statistics.
    stats: SchedulerStats,
}

/// Global flag: is a layer lock currently held?
///
/// Checked by the timer IRQ handler. If true, the timer defers
/// rescheduling and increments `PREEMPTION_DEFERRED` instead.
pub static LAYER_LOCK_HELD: AtomicBool = AtomicBool::new(false);

/// Counter of deferred preemptions.
///
/// Incremented when the timer fires while a layer lock is held.
/// Processed when the lock is released.
pub static PREEMPTION_DEFERRED: AtomicU32 = AtomicU32::new(0);

/// Total preemptions prevented (for benchmarking).
static PREEMPTIONS_PREVENTED: AtomicU64 = AtomicU64::new(0);

lazy_static! {
    /// Global inference scheduler instance.
    pub static ref SCHEDULER: Mutex<InferenceScheduler> = {
        Mutex::new(InferenceScheduler::new())
    };
}

impl InferenceScheduler {
    /// Create a new empty scheduler.
    #[cold]
    pub fn new() -> Self {
        InferenceScheduler {
            tasks: Default::default(),
            ready_queue: [None; MAX_TASKS],
            ready_head: 0,
            ready_tail: 0,
            next_task_id: 1,
            stats: SchedulerStats {
                preemptions_prevented: 0,
                total_ticks: 0,
                tasks_submitted: 0,
                tasks_completed: 0,
                layer_boundaries: 0,
            },
        }
    }

    /// Submit a new inference task.
    ///
    /// # Arguments
    /// * `model_id` - Model identifier
    /// * `total_layers` - Number of transformer layers
    /// * `kv_handle` - Optional handle to a pre-allocated KV cache
    ///
    /// # Returns
    /// `TaskId` for the submitted task.
    ///
    /// # Errors
    /// Returns None if the task array is full.
    pub fn submit_task(
        &mut self,
        model_id: u32,
        total_layers: usize,
        kv_handle: Option<crate::memory::tensor::RegionHandle>,
    ) -> Option<TaskId> {
        // Find an empty slot
        let slot = self.tasks.iter().position(|t| t.is_none())?;

        let id = TaskId(self.next_task_id);
        self.next_task_id += 1;

        let tick = crate::interrupts::TICK_COUNT.load(Ordering::Relaxed);

        self.tasks[slot] = Some(InferenceTask {
            id,
            model_id,
            state: TaskState::Ready,
            current_layer: 0,
            total_layers,
            current_phase: InferencePhase::Prefill { token_idx: 0, total: 0 },
            kv_handle,
            start_tick: tick,
            last_layer_tick: tick,
            tokens_generated: 0,
        });

        // Add to ready queue
        self.ready_queue[self.ready_tail] = Some(id);
        self.ready_tail = (self.ready_tail + 1) % MAX_TASKS;

        self.stats.tasks_submitted += 1;

        crate::println!("[SCHED] Task {} submitted (model={} layers={})",
            id.0, model_id, total_layers);

        Some(id)
    }

    /// Schedule the next ready task.
    ///
    /// Returns the TaskId of the task that should run next.
    /// Simple FIFO for now — AXIOM typically runs one task at a time.
    pub fn schedule(&mut self) -> Option<TaskId> {
        if self.ready_head == self.ready_tail {
            return None; // Empty queue
        }

        let task_id = self.ready_queue[self.ready_head]?;
        self.ready_queue[self.ready_head] = None;
        self.ready_head = (self.ready_head + 1) % MAX_TASKS;

        // Mark as running
        if let Some(task) = self.find_task_mut(task_id) {
            task.state = TaskState::Running;
        }

        Some(task_id)
    }

    /// Begin executing a transformer layer.
    ///
    /// Acquires a LayerLock, suppressing preemption until the layer
    /// completes. The lock is returned to the caller who must drop
    /// it when the layer computation finishes.
    ///
    /// # Arguments
    /// * `task_id` - The task beginning a layer
    /// * `layer_idx` - Which layer is starting
    ///
    /// # Returns
    /// A LayerLock that suppresses preemption while held.
    #[inline(always)]
    pub fn begin_layer(&mut self, task_id: TaskId, layer_idx: usize) -> LayerLock {
        if let Some(task) = self.find_task_mut(task_id) {
            task.current_layer = layer_idx;
            task.state = TaskState::Running;
        }

        LayerLock::acquire(task_id.0, layer_idx, &LAYER_LOCK_HELD)
    }

    /// Yield at a layer boundary.
    ///
    /// Called after dropping the LayerLock. Processes any deferred
    /// preemptions and allows other tasks to run if needed.
    ///
    /// # Arguments
    /// * `task_id` - The task yielding
    /// * `layer_idx` - Which layer just completed
    #[inline(always)]
    pub fn yield_at_layer_boundary(&mut self, task_id: TaskId, layer_idx: usize) {
        let tick = crate::interrupts::TICK_COUNT.load(Ordering::Relaxed);

        if let Some(task) = self.find_task_mut(task_id) {
            task.state = TaskState::LayerComplete { layer: layer_idx };
            task.last_layer_tick = tick;
        }

        self.stats.layer_boundaries += 1;

        // Process deferred preemptions
        let deferred = PREEMPTION_DEFERRED.swap(0, Ordering::SeqCst);
        if deferred > 0 {
            self.stats.preemptions_prevented += deferred as u64;
            PREEMPTIONS_PREVENTED.fetch_add(deferred as u64, Ordering::Relaxed);
        }
    }

    /// Notify that weights for a layer are ready.
    ///
    /// Transitions a task from WaitingForWeights to Ready.
    pub fn weight_layer_ready(&mut self, task_id: TaskId, layer_idx: usize) {
        if let Some(task) = self.find_task_mut(task_id) {
            if let TaskState::WaitingForWeights { layer } = task.state {
                if layer == layer_idx {
                    task.state = TaskState::Ready;
                    // Re-enqueue
                    self.ready_queue[self.ready_tail] = Some(task_id);
                    self.ready_tail = (self.ready_tail + 1) % MAX_TASKS;
                }
            }
        }
    }

    /// Mark a task as waiting for weights.
    pub fn task_waiting_for_weights(&mut self, task_id: TaskId, layer_idx: usize) {
        if let Some(task) = self.find_task_mut(task_id) {
            task.state = TaskState::WaitingForWeights { layer: layer_idx };
        }
    }

    /// Mark a task as complete.
    pub fn task_complete(&mut self, task_id: TaskId) {
        let tick_now = crate::interrupts::TICK_COUNT.load(Ordering::Relaxed);
        let mut completion: Option<(u64, u64)> = None;

        if let Some(task) = self.find_task_mut(task_id) {
            task.state = TaskState::Done;
            let duration_ticks = tick_now.saturating_sub(task.start_tick);
            completion = Some((task.tokens_generated as u64, duration_ticks));
        }

        if let Some((tokens_generated, duration_ticks)) = completion {
            self.stats.tasks_completed += 1;
            crate::println!("[SCHED] Task {} complete ({} tokens, {} ticks)",
                task_id.0, tokens_generated, duration_ticks);
        }
    }

    /// Handle a timer tick.
    ///
    /// Called from the timer IRQ handler. If a layer lock is held,
    /// defers the preemption. Otherwise, updates tick count and
    /// may reschedule.
    ///
    /// # Hot path — must be allocation-free.
    #[inline(always)]
    pub fn timer_tick(&mut self) {
        self.stats.total_ticks += 1;

        if LAYER_LOCK_HELD.load(Ordering::SeqCst) {
            // Layer lock is held — defer preemption
            PREEMPTION_DEFERRED.fetch_add(1, Ordering::SeqCst);
        }
        // No preemptive scheduling in single-task mode
    }

    /// Get scheduler statistics.
    pub fn get_stats(&self) -> SchedulerStats {
        let mut stats = self.stats;
        stats.preemptions_prevented = PREEMPTIONS_PREVENTED.load(Ordering::Relaxed);
        stats
    }

    /// Find a task by ID (mutable).
    fn find_task_mut(&mut self, task_id: TaskId) -> Option<&mut InferenceTask> {
        self.tasks.iter_mut()
            .filter_map(|t| t.as_mut())
            .find(|t| t.id == task_id)
    }

    /// Find a task by ID (immutable).
    fn find_task(&self, task_id: TaskId) -> Option<&InferenceTask> {
        self.tasks.iter()
            .filter_map(|t| t.as_ref())
            .find(|t| t.id == task_id)
    }
}

/// Called from the timer IRQ handler.
///
/// Must be extremely fast and allocation-free.
#[inline(always)]
pub fn timer_tick() {
    // Check layer lock without acquiring the scheduler mutex
    if LAYER_LOCK_HELD.load(Ordering::SeqCst) {
        PREEMPTION_DEFERRED.fetch_add(1, Ordering::SeqCst);
    }
}

/// Initialize the scheduler subsystem.
#[cold]
pub fn init() {
    // Force initialization of SCHEDULER lazy_static
    let _ = SCHEDULER.lock();
    crate::println!("[SCHED] Inference scheduler initialized (max {} tasks)", MAX_TASKS);
}

// COMPLETE: src/scheduler/mod.rs | ~310 lines | key types: InferenceScheduler, TaskId, InferenceTask, InferencePhase, TaskState, SchedulerStats
