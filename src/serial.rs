
use core::fmt;
use core::fmt::Write;
use lazy_static::lazy_static;
use spin::Mutex;
use uart_16550::SerialPort;

/// Base I/O port for COM1 UART 16550A.
const SERIAL_IO_PORT: u16 = 0x3F8;

lazy_static! {
    /// Global serial port protected by a spinlock.
    ///
    /// Must be initialized via `init()` before any output.
    /// All kernel debug output goes through this port.
    pub static ref SERIAL1: Mutex<SerialPort> = {
        let mut serial_port = unsafe {
            // SAFETY: 0x3F8 is the standard COM1 I/O port on x86.
            // We are in a bare-metal environment and own all hardware.
            SerialPort::new(SERIAL_IO_PORT)
        };
        serial_port.init();
        Mutex::new(serial_port)
    };
}

/// Initialize the serial port.
///
/// Must be called before any `print!` or `println!` macros.
/// Performs full UART initialization: disable IRQs, set baud rate
/// to 115200 (divisor=1), 8N1, FIFO enable, DTR/RTS enable.
/// This is handled by `uart_16550::SerialPort::init()`.
///
/// # Panics
/// Cannot panic — if serial init fails, there is no output mechanism.
#[cold]
pub fn init() {
    // Force lazy_static initialization by accessing it
    let _ = SERIAL1.lock();
}

/// Internal print function.
///
/// Acquires the serial mutex and writes formatted output.
/// If the mutex is already held (e.g., during a nested panic),
/// spins for a limited number of iterations before giving up
/// to avoid a deadlock.
///
/// # Invariants
/// - `init()` must have been called before this function
/// - Handles nested panic by attempting to recover
#[doc(hidden)]
pub fn _print(args: fmt::Arguments) {
    // Try to lock — may fail if we're in a panic during a print
    // Use try_lock to detect deadlock
    let mut attempts = 0u32;
    loop {
        if let Some(mut serial) = SERIAL1.try_lock() {
            let _ = serial.write_fmt(args);
            return;
        }
        attempts += 1;
        if attempts > 1000 {
            // Deadlock detected (nested panic during print) — give up
            return;
        }
        core::hint::spin_loop();
    }
}

/// Print to the serial console.
#[macro_export]
macro_rules! print {
    ($($arg:tt)*) => ($crate::serial::_print(format_args!($($arg)*)));
}

/// Print to the serial console with a newline.
#[macro_export]
macro_rules! println {
    () => ($crate::print!("\n"));
    ($($arg:tt)*) => ($crate::print!("{}\n", format_args!($($arg)*)));
}

/// Print to the serial console (explicit serial_ prefix variant).
#[macro_export]
macro_rules! serial_print {
    ($($arg:tt)*) => ($crate::serial::_print(format_args!($($arg)*)));
}

/// Print to the serial console with a newline (explicit serial_ prefix variant).
#[macro_export]
macro_rules! serial_println {
    () => ($crate::serial_print!("\n"));
    ($($arg:tt)*) => ($crate::serial_print!("{}\n", format_args!($($arg)*)));
}

// COMPLETE: src/serial.rs | ~97 lines | key types: SERIAL1, init, _print, print!, println!
