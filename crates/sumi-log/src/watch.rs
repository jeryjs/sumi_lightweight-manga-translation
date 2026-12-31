//! Change notification for ring readers (the TUI's Logs view).
//!
//! [Watch] runs one thread that blocks on [Ring::wait] and calls a callback when records newer
//! than the last notification exist, at most once per interval: a burst of thousands of records
//! becomes one wake-up, so a reader redraws at a bounded rate whatever the log volume. The
//! interval can change while running (fast while the reader is on screen, slow while hidden).
//! The thread never logs, so it cannot feed itself.

use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::Ring;

/// Longest single block; a stop wakes the thread at once, so this only bounds a lost wake-up.
const IDLE: Duration = Duration::from_secs(3600);

struct Shared {
    stop: AtomicBool,
    every_ms: AtomicU64,
    /// the pause between two notifications waits here (a stop interrupts it)
    pause: Mutex<()>,
    resume: Condvar,
}

fn ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

/// Calls a callback after new ring records, coalesced to one call per interval. The thread blocks
/// (no polling) until a record or a stop arrives. Dropping it stops and joins the thread at once.
pub struct Watch {
    shared: Arc<Shared>,
    ring: Arc<Ring>,
    thread: Option<JoinHandle<()>>,
}

impl Watch {
    /// Watch ring for records pushed from now on; notify runs on the watch thread.
    pub fn start(
        ring: Arc<Ring>,
        every: Duration,
        notify: impl Fn() + Send + 'static,
    ) -> io::Result<Self> {
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            every_ms: AtomicU64::new(ms(every)),
            pause: Mutex::new(()),
            resume: Condvar::new(),
        });
        let (s, r) = (shared.clone(), ring.clone());
        let thread = std::thread::Builder::new()
            .name("sumi-log-watch".into())
            .spawn(move || {
                let mut seen = r.seq();
                loop {
                    let now = r.wait_while(IDLE, |n| n <= seen && !s.stop.load(Ordering::Acquire));
                    if s.stop.load(Ordering::Acquire) {
                        return;
                    }
                    if now <= seen {
                        continue;
                    }
                    seen = now;
                    notify();
                    // records pushed meanwhile make the next wait return at once
                    let every = Duration::from_millis(s.every_ms.load(Ordering::Relaxed));
                    if !every.is_zero() {
                        let g = s.pause.lock().unwrap_or_else(|e| e.into_inner());
                        let _ = s
                            .resume
                            .wait_timeout_while(g, every, |_| !s.stop.load(Ordering::Acquire));
                    }
                }
            })?;
        Ok(Self {
            shared,
            ring,
            thread: Some(thread),
        })
    }

    /// Change the minimum time between two notifications.
    pub fn set_every(&self, every: Duration) {
        self.shared.every_ms.store(ms(every), Ordering::Relaxed);
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let _g = self.shared.pause.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.resume.notify_all();
        }
        self.ring.wake();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LogRecord;
    use std::sync::atomic::AtomicUsize;
    use std::time::Instant;
    use tracing::Level;

    fn counter() -> (Arc<AtomicUsize>, impl Fn() + Send + 'static) {
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = n.clone();
        (n, move || {
            n2.fetch_add(1, Ordering::SeqCst);
        })
    }

    fn wait_for(n: &AtomicUsize, want: usize) {
        let t = Instant::now();
        while n.load(Ordering::SeqCst) < want && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_burst_is_one_notification_and_later_records_notify_again() {
        let ring = Ring::new(100_000);
        ring.push(LogRecord::new(Level::INFO, "t", "before start"));
        let (n, f) = counter();
        let w = Watch::start(ring.clone(), Duration::from_millis(300), f).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(n.load(Ordering::SeqCst), 0, "older records do not notify");
        for i in 0..10_000 {
            ring.push(LogRecord::new(Level::INFO, "t", format!("burst {i}")));
        }
        wait_for(&n, 1);
        std::thread::sleep(Duration::from_millis(100));
        // the burst took far less than the 300 ms interval
        assert!(
            n.load(Ordering::SeqCst) <= 2,
            "{}",
            n.load(Ordering::SeqCst)
        );
        let before = n.load(Ordering::SeqCst);
        w.set_every(Duration::ZERO);
        std::thread::sleep(Duration::from_millis(350));
        ring.push(LogRecord::new(Level::WARN, "t", "later"));
        wait_for(&n, before + 1);
        assert!(n.load(Ordering::SeqCst) > before);
    }

    #[test]
    fn drop_stops_promptly_and_silences() {
        let ring = Ring::new(16);
        let (n, f) = counter();
        let w = Watch::start(ring.clone(), Duration::from_secs(5), f).unwrap();
        ring.push(LogRecord::new(Level::INFO, "t", "x"));
        wait_for(&n, 1);
        // the thread is now inside a 5 s pause; drop must not wait for it
        let t = Instant::now();
        drop(w);
        assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
        let after = n.load(Ordering::SeqCst);
        ring.push(LogRecord::new(Level::INFO, "t", "y"));
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(n.load(Ordering::SeqCst), after);
    }
}
