//! Panic hook: every panic is logged (target "panic") with its thread, location and backtrace.
//!
//! A panic inside [recoverable] (the engine queue's workers, the TUI's translation worker) is
//! only logged: whoever caught it reports the failure and the TUI keeps running. Any other panic
//! is fatal: the hook first runs the terminal restore registered by
//! [crate::capture::TerminalGuard] (so the message lands on the normal screen), then the previous
//! hook. A fatal panic on a thread other than the one that owns the terminal ends the process,
//! because the TUI cannot keep drawing on a terminal that was given back.

use std::cell::Cell;
use std::panic::{self, UnwindSafe};
use std::sync::{Arc, Mutex, Once};
use std::thread::{self, ThreadId};

/// Target of panic events.
pub const TARGET: &str = "panic";

thread_local! {
    static RECOVERABLE: Cell<u32> = const { Cell::new(0) };
}

/// catch_unwind that marks panics inside f as recoverable for the hook.
pub fn recoverable<R>(f: impl FnOnce() -> R + UnwindSafe) -> thread::Result<R> {
    struct Leave;
    impl Drop for Leave {
        fn drop(&mut self) {
            RECOVERABLE.with(|c| c.set(c.get().saturating_sub(1)));
        }
    }
    RECOVERABLE.with(|c| c.set(c.get() + 1));
    let _leave = Leave;
    panic::catch_unwind(f)
}

/// True while the current thread runs inside [recoverable].
pub fn in_recoverable() -> bool {
    RECOVERABLE.with(|c| c.get() > 0)
}

type Restore = Arc<dyn Fn() + Send + Sync>;

/// The terminal restore and the thread that owns the terminal.
static RESTORE: Mutex<Option<(ThreadId, Restore)>> = Mutex::new(None);

pub(crate) fn set_restore(f: Restore) {
    *RESTORE.lock().unwrap_or_else(|e| e.into_inner()) = Some((thread::current().id(), f));
}

pub(crate) fn clear_restore() {
    *RESTORE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Install the hook (once; [crate::init] does it).
pub fn install() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let prev = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            let recoverable = in_recoverable();
            let me = thread::current();
            let msg = info
                .payload_as_str()
                .unwrap_or("<non-string panic payload>");
            let location = info.location().map(|l| l.to_string()).unwrap_or_default();
            let backtrace = std::backtrace::Backtrace::force_capture();
            tracing::error!(
                target: TARGET,
                thread = me.name().unwrap_or("<unnamed>"),
                location = %location,
                recoverable,
                backtrace = %backtrace,
                "{msg}"
            );
            if recoverable {
                return;
            }
            let restore = RESTORE.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some((_, f)) = &restore {
                f();
            }
            prev(info);
            if let Some((ui, _)) = restore
                && ui != me.id()
            {
                std::process::exit(101);
            }
        }));
    });
}
