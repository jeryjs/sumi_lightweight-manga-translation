//! Background translation job: loads models once on a worker thread and streams events.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::Instant;

use sumi::pipeline::{Pipeline, PipelineOptions};
use sumi::runtime::DevicePref;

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
            .spawn(move || run(pages, out_dir, opts, pref, tx, c))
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
    let mut pipeline = match Pipeline::new(&opts, pref) {
        Ok(p) => p,
        Err(e) => {
            let _ = tx.send(Event::Fatal(format!("{e:#}")));
            return;
        }
    };
    let _ = tx.send(Event::Loaded {
        secs: t.elapsed().as_secs_f64(),
        devices: pipeline.device_summary(pref),
    });
    let (mut ok, mut failed) = (0, 0);
    let mut cancelled = false;
    for (index, page) in pages.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let _ = tx.send(Event::PageStart { index });
        let t = Instant::now();
        let txs = tx.clone();
        let mut cb = move |stage: &'static str, _secs: f64| {
            let _ = txs.send(Event::Stage { index, stage });
        };
        match pipeline.process_page_with(page, &out_dir, &opts, &mut cb) {
            Ok(info) => {
                ok += 1;
                let _ = tx.send(Event::PageDone {
                    index,
                    secs: t.elapsed().as_secs_f64(),
                    blocks: info
                        .blocks
                        .iter()
                        .filter(|b| !b.translation.is_empty())
                        .count(),
                });
            }
            Err(e) => {
                failed += 1;
                let _ = tx.send(Event::PageFailed {
                    index,
                    error: format!("{e:#}"),
                });
            }
        }
    }
    let _ = tx.send(Event::Finished {
        ok,
        failed,
        secs: t_all.elapsed().as_secs_f64(),
        cancelled,
    });
}
