//! Background translation job: loads the engine once on the worker thread and streams events.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::Instant;

use sumi::engine::{BatchEvent, EngineHost, PipelineOptions};
use sumi_runtime::runtime::DevicePref;

#[derive(Debug)]
pub enum Event {
    Loading,
    Loaded {
        secs: f64,
        devices: String,
    },
    PageStart {
        index: usize,
    },
    Stage {
        index: usize,
        stage: &'static str,
    },
    PageDone {
        index: usize,
        secs: f64,
        blocks: usize,
    },
    PageFailed {
        index: usize,
        error: String,
    },
    Finished {
        ok: usize,
        failed: usize,
        secs: f64,
        cancelled: bool,
    },
    Fatal(String),
}

pub struct Job {
    pub rx: Receiver<Event>,
    cancel: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Job {
    pub fn spawn(
        pages: Vec<PathBuf>,
        out_dir: PathBuf,
        opts: PipelineOptions,
        pref: DevicePref,
    ) -> Self {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        let handle = std::thread::Builder::new()
            .name("sumi-worker".into())
            .spawn(move || {
                let fatal = tx.clone();
                let r = sumi_log::panic::recoverable(std::panic::AssertUnwindSafe(|| {
                    run(pages, out_dir, opts, pref, tx, c)
                }));
                if r.is_err() {
                    let _ = fatal.send(Event::Fatal(
                        "the translation worker panicked; details are in the log".into(),
                    ));
                }
            })
            .expect("spawn worker thread");
        Self {
            rx,
            cancel,
            handle: Some(handle),
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn is_running(&self) -> bool {
        self.handle.as_ref().is_some_and(|h| !h.is_finished())
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn run(
    pages: Vec<PathBuf>,
    out_dir: PathBuf,
    opts: PipelineOptions,
    pref: DevicePref,
    tx: Sender<Event>,
    cancel: Arc<AtomicBool>,
) {
    let t_all = Instant::now();
    let _ = tx.send(Event::Loading);
    let t = Instant::now();
    let host = match EngineHost::load(&opts, pref) {
        Ok(h) => h,
        Err(e) => {
            let _ = tx.send(Event::Fatal(format!("{e:#}")));
            return;
        }
    };
    let _ = tx.send(Event::Loaded {
        secs: t.elapsed().as_secs_f64(),
        devices: host.device_summary(),
    });
    let (ok, failed) = host.run_batch(&pages, &out_dir, &opts, &cancel, &mut |ev| match ev {
        BatchEvent::Start { index, .. } => {
            let _ = tx.send(Event::PageStart { index });
        }
        BatchEvent::Stage { index, stage } => {
            let _ = tx.send(Event::Stage { index, stage });
        }
        BatchEvent::Done {
            index, info, secs, ..
        } => {
            let _ = tx.send(Event::PageDone {
                index,
                secs,
                blocks: info
                    .blocks
                    .iter()
                    .filter(|b| !b.translation.is_empty())
                    .count(),
            });
        }
        BatchEvent::Failed { index, error, .. } => {
            let _ = tx.send(Event::PageFailed { index, error });
        }
    });
    let _ = tx.send(Event::Finished {
        ok,
        failed,
        secs: t_all.elapsed().as_secs_f64(),
        cancelled: cancel.load(Ordering::Relaxed),
    });
}
