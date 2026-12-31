//! Live system gauges for the Status tab: GPU memory and load (nvidia-smi on GPU 0, the probe the
//! tier auto-pick uses), physical RAM and the resident set of this process. A sampler thread polls
//! once a second, only while the tab is shown and not paused, keeps a short history for trend
//! lines and wakes the UI after each sample. Once nvidia-smi fails it is not asked again.

use std::collections::VecDeque;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use sumi_engine::sysmem::{self, Ram};

use super::shell::Waker;

/// sample interval
pub const EVERY: Duration = Duration::from_secs(1);
/// samples kept for the trend lines
pub const KEEP: usize = 120;

/// GPU 0 now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gpu {
    pub used_mib: u64,
    pub total_mib: u64,
    /// utilisation in percent (None: not reported)
    pub util: Option<u8>,
}

/// The latest sample and the recent trend.
#[derive(Debug, Clone, Default)]
pub struct History {
    pub gpu: Option<Gpu>,
    /// nvidia-smi failed: no GPU gauge (it is not asked again)
    pub no_gpu: bool,
    pub ram: Option<Ram>,
    pub rss_mib: Option<u64>,
    /// VRAM used (MiB), oldest first
    pub vram: VecDeque<u64>,
    /// RAM used (MiB), oldest first
    pub ram_used: VecDeque<u64>,
}

fn push_cap(q: &mut VecDeque<u64>, v: u64) {
    if q.len() == KEEP {
        q.pop_front();
    }
    q.push_back(v);
}

impl History {
    fn push(&mut self, gpu: Option<Gpu>, ram: Option<Ram>, rss_mib: Option<u64>) {
        self.gpu = gpu;
        self.ram = ram;
        self.rss_mib = rss_mib;
        if let Some(g) = gpu {
            push_cap(&mut self.vram, g.used_mib);
        }
        if let Some(r) = ram {
            push_cap(&mut self.ram_used, r.used_mib());
        }
    }
}

/// One nvidia-smi csv line: "4089, 12227, 0" (utilisation may be "[N/A]").
pub fn parse_gpu(line: &str) -> Option<Gpu> {
    let mut it = line.split(',').map(str::trim);
    let used_mib = it.next()?.parse().ok()?;
    let total_mib = it.next()?.parse().ok()?;
    let util = it.next().and_then(|u| u.parse().ok());
    Some(Gpu {
        used_mib,
        total_mib,
        util,
    })
}

fn query_gpu() -> Option<Gpu> {
    let o = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    parse_gpu(String::from_utf8_lossy(&o.stdout).lines().next()?)
}

#[derive(Default)]
struct Shared {
    stop: AtomicBool,
    visible: AtomicBool,
    paused: AtomicBool,
    data: Mutex<History>,
}

/// The sampler thread; dropping it stops and joins the thread.
pub struct Sampler {
    sh: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Sampler {
    /// Start hidden: nothing is sampled until [Sampler::set_visible].
    pub fn start(waker: Waker) -> std::io::Result<Self> {
        Self::with(waker, query_gpu)
    }

    fn with(waker: Waker, gpu: fn() -> Option<Gpu>) -> std::io::Result<Self> {
        let sh = Arc::new(Shared::default());
        let s = sh.clone();
        let thread = std::thread::Builder::new()
            .name("sumi-sysinfo".into())
            .spawn(move || run(&s, &waker, gpu))?;
        Ok(Self {
            sh,
            thread: Some(thread),
        })
    }

    /// The tab is shown (sample now and every second) or hidden (stop sampling).
    pub fn set_visible(&self, on: bool) {
        self.sh.visible.store(on, Ordering::Relaxed);
    }

    /// Pause or resume; returns true when live again.
    pub fn toggle(&self) -> bool {
        let paused = !self.sh.paused.load(Ordering::Relaxed);
        self.sh.paused.store(paused, Ordering::Relaxed);
        !paused
    }

    pub fn live(&self) -> bool {
        !self.sh.paused.load(Ordering::Relaxed)
    }

    pub fn history(&self) -> History {
        self.sh.data.lock().expect("sysinfo lock").clone()
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(s: &Shared, w: &Waker, gpu: fn() -> Option<Gpu>) {
    let mut no_gpu = false;
    let mut last: Option<Instant> = None;
    while !s.stop.load(Ordering::Relaxed) {
        let active = s.visible.load(Ordering::Relaxed) && !s.paused.load(Ordering::Relaxed);
        if !active {
            // sample at once when shown or resumed
            last = None;
        } else if last.is_none_or(|t| t.elapsed() >= EVERY) {
            last = Some(Instant::now());
            let g = if no_gpu { None } else { gpu() };
            no_gpu |= g.is_none();
            let (ram, rss) = (sysmem::ram(), sysmem::process_rss_mib());
            {
                let mut h = s.data.lock().expect("sysinfo lock");
                h.no_gpu = no_gpu;
                h.push(g, ram, rss);
            }
            w.wake();
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::super::shell::{Msg, channel_pair};
    use super::*;

    #[test]
    fn parses_nvidia_smi() {
        assert_eq!(
            parse_gpu("4089, 12227, 0"),
            Some(Gpu {
                used_mib: 4089,
                total_mib: 12227,
                util: Some(0)
            })
        );
        assert_eq!(parse_gpu("4089, 12227, [N/A]").and_then(|g| g.util), None);
        assert_eq!(parse_gpu("No devices were found"), None);
    }

    #[test]
    fn history_keeps_the_last_samples() {
        let mut h = History::default();
        let g = Gpu {
            used_mib: 1,
            total_mib: 2,
            util: None,
        };
        for _ in 0..KEEP + 10 {
            h.push(Some(g), None, None);
        }
        assert_eq!(h.vram.len(), KEEP);
        assert!(h.ram_used.is_empty());
    }

    #[test]
    fn samples_only_while_visible_and_live() {
        let (w, rx) = channel_pair();
        let s = Sampler::with(w, || {
            Some(Gpu {
                used_mib: 1,
                total_mib: 2,
                util: None,
            })
        })
        .expect("start");
        assert!(
            rx.recv_timeout(Duration::from_millis(300)).is_err(),
            "hidden"
        );
        s.set_visible(true);
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(2)),
            Ok(Msg::Wake)
        ));
        let h = s.history();
        assert_eq!(h.gpu.map(|g| g.used_mib), Some(1));
        assert_eq!(h.vram.len(), 1);
        assert!(!s.toggle(), "paused");
        while rx.recv_timeout(Duration::from_millis(100)).is_ok() {}
        assert!(
            rx.recv_timeout(Duration::from_millis(1300)).is_err(),
            "paused"
        );
        let t = Instant::now();
        drop(s);
        assert!(t.elapsed() < Duration::from_millis(500), "drop joins fast");
    }

    #[test]
    fn a_failed_gpu_probe_is_not_retried() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let (w, rx) = channel_pair();
        let s = Sampler::with(w, || {
            CALLS.fetch_add(1, Ordering::Relaxed);
            None
        })
        .expect("start");
        s.set_visible(true);
        for _ in 0..2 {
            assert!(rx.recv_timeout(Duration::from_secs(2)).is_ok());
        }
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        assert!(s.history().no_gpu);
    }
}
