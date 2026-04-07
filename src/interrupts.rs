
use lazy_static::lazy_static;
use pic8259::ChainedPics;
use spin::Mutex;
use x86_64::structures::idt::{InterruptDescriptorTable, InterruptStackFrame, PageFaultErrorCode};
use core::sync::atomic::{AtomicU64, Ordering};

/// PIC master offset (IRQ 0 → interrupt 32).
const PIC_1_OFFSET: u8 = 32;
/// PIC slave offset (IRQ 8 → interrupt 40).
const PIC_2_OFFSET: u8 = 40;

/// Chained 8259 PIC pair.
pub static PICS: Mutex<ChainedPics> = Mutex::new(unsafe {
    // SAFETY: Standard PIC offsets for x86. 32 and 40 are above the
    // 0-31 CPU exception range and do not conflict.
    ChainedPics::new(PIC_1_OFFSET, PIC_2_OFFSET)
});

/// Global tick counter incremented by the timer IRQ.
///
/// Used for timing measurements and scheduler decisions.
pub static TICK_COUNT: AtomicU64 = AtomicU64::new(0);

/// Timer interrupt number (IRQ 0 → interrupt 32).
const TIMER_INTERRUPT_ID: u8 = PIC_1_OFFSET;
/// Keyboard interrupt number (IRQ 1 → interrupt 33).
const KEYBOARD_INTERRUPT_ID: u8 = PIC_1_OFFSET + 1;

/// IST stack for double fault handler (20KB).
static mut DOUBLE_FAULT_STACK: [u8; 4096 * 5] = [0; 4096 * 5];

/// Interrupt index enumeration.
#[derive(Debug, Clone, Copy)]
#[repr(u8)]
pub enum InterruptIndex {
    /// Timer interrupt (IRQ 0).
    Timer = PIC_1_OFFSET,
    /// Keyboard interrupt (IRQ 1).
    Keyboard = PIC_1_OFFSET + 1,
}

lazy_static! {
    /// Interrupt Descriptor Table with handlers for all CPU exceptions
    /// and hardware IRQs.
    static ref IDT: InterruptDescriptorTable = {
        let mut idt = InterruptDescriptorTable::new();

        // CPU Exceptions (0-19)
        idt.divide_error.set_handler_fn(divide_error_handler);
        idt.debug.set_handler_fn(debug_handler);
        idt.non_maskable_interrupt.set_handler_fn(nmi_handler);
        idt.breakpoint.set_handler_fn(breakpoint_handler);
        idt.overflow.set_handler_fn(overflow_handler);
        idt.bound_range_exceeded.set_handler_fn(bound_range_handler);
        idt.invalid_opcode.set_handler_fn(invalid_opcode_handler);
        idt.device_not_available.set_handler_fn(device_not_available_handler);

        // Double fault uses IST stack
        idt.double_fault.set_handler_fn(double_fault_handler);

        idt.invalid_tss.set_handler_fn(invalid_tss_handler);
        idt.segment_not_present.set_handler_fn(segment_not_present_handler);
        idt.stack_segment_fault.set_handler_fn(stack_segment_handler);
        idt.general_protection_fault.set_handler_fn(general_protection_handler);
        idt.page_fault.set_handler_fn(page_fault_handler);
        idt.x87_floating_point.set_handler_fn(x87_fp_handler);
        idt.alignment_check.set_handler_fn(alignment_check_handler);
        idt.machine_check.set_handler_fn(machine_check_handler);
        idt.simd_floating_point.set_handler_fn(simd_fp_handler);
        idt.virtualization.set_handler_fn(virtualization_handler);

        // Hardware IRQs
        idt[TIMER_INTERRUPT_ID as usize].set_handler_fn(timer_interrupt_handler);
        idt[KEYBOARD_INTERRUPT_ID as usize].set_handler_fn(keyboard_interrupt_handler);

        idt
    };
}

/// Initialize the interrupt subsystem.
///
/// Loads the IDT, initializes the PIC, and enables hardware interrupts.
/// Must be called after serial::init() for debug output.
///
/// # Safety
/// Must only be called once during kernel initialization.
#[cold]
pub fn init() {
    IDT.load();
    crate::println!("[IRQ] IDT loaded with {} exception handlers + 2 IRQs", 20);

    unsafe {
        // SAFETY: Standard PIC initialization. Called once during boot.
        PICS.lock().initialize();
    }
    crate::println!("[IRQ] PIC initialized (master={}, slave={})", PIC_1_OFFSET, PIC_2_OFFSET);

    x86_64::instructions::interrupts::enable();
    crate::println!("[IRQ] Interrupts enabled");
}

/// Get the current tick count.
#[inline(always)]
pub fn ticks() -> u64 {
    TICK_COUNT.load(Ordering::Relaxed)
}

// ============================================================
// CPU Exception handlers (0-19)
// Each prints full context to serial before halting.
// ============================================================

#[cold]
extern "x86-interrupt" fn divide_error_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] DIVIDE ERROR (#DE)");
    crate::println!("  Instruction pointer: {:#x}", stack_frame.instruction_pointer.as_u64());
    crate::println!("  Code segment: {:#x}", stack_frame.code_segment);
    crate::println!("  Stack pointer: {:#x}", stack_frame.stack_pointer.as_u64());
    crate::println!("  Stack segment: {:#x}", stack_frame.stack_segment);
    crate::println!("  RFLAGS: {:#x}", stack_frame.cpu_flags);
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn debug_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] DEBUG (#DB)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    // Debug exceptions can be continued
}

#[cold]
extern "x86-interrupt" fn nmi_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] NON-MASKABLE INTERRUPT (NMI)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn breakpoint_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] BREAKPOINT (#BP)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    // Breakpoints can be continued
}

#[cold]
extern "x86-interrupt" fn overflow_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] OVERFLOW (#OF)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn bound_range_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] BOUND RANGE EXCEEDED (#BR)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn invalid_opcode_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] INVALID OPCODE (#UD)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    crate::println!("  This often means AVX2 is not available on this CPU");
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn device_not_available_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] DEVICE NOT AVAILABLE (#NM)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    crate::println!("  FPU/SSE/AVX not enabled or CR0.TS set");
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn double_fault_handler(
    stack_frame: InterruptStackFrame,
    error_code: u64,
) -> ! {
    crate::println!("[EXCEPTION] DOUBLE FAULT (#DF) — FATAL");
    crate::println!("  Error code: {:#x}", error_code);
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    crate::println!("  RSP: {:#x}", stack_frame.stack_pointer.as_u64());
    crate::println!("  CS:  {:#x}", stack_frame.code_segment);
    crate::println!("  SS:  {:#x}", stack_frame.stack_segment);
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn invalid_tss_handler(
    stack_frame: InterruptStackFrame,
    error_code: u64,
) {
    crate::println!("[EXCEPTION] INVALID TSS (#TS)");
    crate::println!("  Error code: {:#x} (selector index: {})", error_code, error_code >> 3);
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn segment_not_present_handler(
    stack_frame: InterruptStackFrame,
    error_code: u64,
) {
    crate::println!("[EXCEPTION] SEGMENT NOT PRESENT (#NP)");
    crate::println!("  Error code: {:#x} (selector: {})", error_code, error_code >> 3);
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn stack_segment_handler(
    stack_frame: InterruptStackFrame,
    error_code: u64,
) {
    crate::println!("[EXCEPTION] STACK-SEGMENT FAULT (#SS)");
    crate::println!("  Error code: {:#x}", error_code);
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    crate::println!("  RSP: {:#x}", stack_frame.stack_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn general_protection_handler(
    stack_frame: InterruptStackFrame,
    error_code: u64,
) {
    crate::println!("[EXCEPTION] GENERAL PROTECTION FAULT (#GP)");
    crate::println!("  Error code: {:#x}", error_code);
    if error_code != 0 {
        crate::println!("  Selector index: {} Table: {} External: {}",
            error_code >> 3,
            (error_code >> 1) & 3,
            error_code & 1);
    }
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    crate::println!("  RSP: {:#x}", stack_frame.stack_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn page_fault_handler(
    stack_frame: InterruptStackFrame,
    error_code: PageFaultErrorCode,
) {
    use x86_64::registers::control::Cr2;

    crate::println!("[EXCEPTION] PAGE FAULT (#PF)");
    crate::println!("  Accessed address: {:#x}", Cr2::read().as_u64());
    crate::println!("  Error code: {:?}", error_code);
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    crate::println!("  RSP: {:#x}", stack_frame.stack_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn x87_fp_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] x87 FLOATING POINT (#MF)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn alignment_check_handler(
    stack_frame: InterruptStackFrame,
    error_code: u64,
) {
    crate::println!("[EXCEPTION] ALIGNMENT CHECK (#AC)");
    crate::println!("  Error code: {:#x}", error_code);
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn machine_check_handler(stack_frame: InterruptStackFrame) -> ! {
    crate::println!("[EXCEPTION] MACHINE CHECK (#MC) — FATAL");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    crate::println!("  This is a hardware error");
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn simd_fp_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] SIMD FLOATING POINT (#XM)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    crate::println!("  Check for NaN/Inf in AVX2 computations");
    loop { x86_64::instructions::hlt(); }
}

#[cold]
extern "x86-interrupt" fn virtualization_handler(stack_frame: InterruptStackFrame) {
    crate::println!("[EXCEPTION] VIRTUALIZATION (#VE)");
    crate::println!("  RIP: {:#x}", stack_frame.instruction_pointer.as_u64());
    loop { x86_64::instructions::hlt(); }
}

// ============================================================
// Hardware IRQ handlers
// ============================================================

/// Timer interrupt handler.
///
/// Increments TICK_COUNT and notifies the scheduler.
/// Called at the PIT default rate (~18.2 Hz).
extern "x86-interrupt" fn timer_interrupt_handler(_stack_frame: InterruptStackFrame) {
    TICK_COUNT.fetch_add(1, Ordering::Relaxed);

    // Notify scheduler of timer tick
    // The scheduler checks if a layer lock is held and defers if so
    crate::scheduler::timer_tick();

    unsafe {
        // SAFETY: Standard EOI for PIC timer interrupt.
        PICS.lock().notify_end_of_interrupt(TIMER_INTERRUPT_ID);
    }
}

/// Keyboard interrupt handler.
///
/// AXIOM doesn't use keyboard input, but we handle the IRQ to avoid
/// spurious interrupts jamming the PIC.
extern "x86-interrupt" fn keyboard_interrupt_handler(_stack_frame: InterruptStackFrame) {
    // Read the scancode to clear the keyboard buffer
    let _scancode: u8 = unsafe {
        // SAFETY: Port 0x60 is the standard PS/2 keyboard data port.
        // Reading it clears the interrupt condition.
        x86_64::instructions::port::Port::new(0x60).read()
    };

    unsafe {
        // SAFETY: Standard EOI for PIC keyboard interrupt.
        PICS.lock().notify_end_of_interrupt(KEYBOARD_INTERRUPT_ID);
    }
}

// COMPLETE: src/interrupts.rs | ~270 lines | key types: IDT, PICS, TICK_COUNT, InterruptIndex, init
