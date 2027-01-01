//! One persistent engine worker for the TUI: a thread that owns the loaded [`EngineHost`] across
//! batches. A batch reuses the loaded engine when the engine-relevant settings (device, preset,
//! per-stage overrides, translator, source language) are unchanged, and reloads it otherwise.
//! Events go into the shell's channel, so the UI wakes on them instead of polling.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::Instant;

use sumi::engine::{BatchEvent, EngineHost, PipelineOptions};
use sumi_runtime::runtime::DevicePref;

use super::shell::{Msg, Waker};

#[derive(Debug)]
pub enum EngineEvent {
    Loading,
    Loaded {
        secs: f64,
        devices: String,
        /// CUDA requested but some stage fell back to CPU
        cuda_warning: Option<String>,
    },
    /// the loaded engine was reused for this batch
    Reused {
        devices: String,
    },
    /// the batch runs on the in-process API server's engine, after every API job
    Shared {
        device: String,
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

enum Cmd {
    Run {
        pages: Vec<PathBuf>,
        out_dir: PathBuf,
        opts: PipelineOptions,
        pref: DevicePref,
    },
    /// drop the loaded engine (frees VRAM, e.g. before the in-process server takes the GPU)
    Unload,
}

pub struct EngineWorker {
    tx: Option<Sender<Cmd>>,
    cancel: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

/// Everything that decides how the engine is built; a batch with the same key reuses it.
fn engine_key(opts: &PipelineOptions, pref: DevicePref) -> String {
    format!(
        "{}|{}|{}|{}|{:?}|{:?}|{}",
        pref.as_str(),
        opts.tier,
        opts.backend,
        opts.lang,
        sumi::models::overrides(),
        sumi::config::translate_cfg(),
        sumi::config::models_dir().display()
    )
}

impl EngineWorker {
    pub fn start(waker: Waker) -> Self {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        let handle = std::thread::Builder::new()
            .name("sumi-engine-worker".into())
            .spawn(move || serve(rx, waker, c))
            .expect("spawn engine worker");
        Self {
            tx: Some(tx),
            cancel,
            handle: Some(handle),
        }
    }

    pub fn run(
        &self,
        pages: Vec<PathBuf>,
        out_dir: PathBuf,
        opts: PipelineOptions,
        pref: DevicePref,
    ) {
        self.cancel.store(false, Ordering::Relaxed);
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::Run {
                pages,
                out_dir,
                opts,
                pref,
            });
        }
    }

    pub fn unload(&self) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::Unload);
        }
    }

    /// Stop after the current page.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for EngineWorker {
    fn drop(&mut self) {
        self.cancel();
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn serve(rx: Receiver<Cmd>, waker: Waker, cancel: Arc<AtomicBool>) {
    let mut loaded: Option<(String, EngineHost)> = None;
    let send = |ev: EngineEvent| waker.send(Msg::Engine(ev));
    while let Ok(cmd) = rx.recv() {
        match cmd {
            Cmd::Unload => loaded = None,
            Cmd::Run {
                pages,
                out_dir,
                opts,
                pref,
            } => {
                let r = sumi_log::panic::recoverable(std::panic::AssertUnwindSafe(|| {
                    batch(&mut loaded, &pages, &out_dir, &opts, pref, &cancel, &send)
                }));
                if r.is_err() {
                    // state after a panic is unknown: reload next time
                    loaded = None;
                    send(EngineEvent::Fatal(
                        "the translation worker panicked; details are in the log".into(),
                    ));
                }
                waker.wake();
            }
        }
    }
}

fn batch(
    loaded: &mut Option<(String, EngineHost)>,
    pages: &[PathBuf],
    out_dir: &std::path::Path,
    opts: &PipelineOptions,
    pref: DevicePref,
    cancel: &AtomicBool,
    send: &dyn Fn(EngineEvent),
) {
    let t_all = Instant::now();
    let key = engine_key(opts, pref);
    if loaded.as_ref().is_some_and(|(k, _)| *k == key) {
        let devices = loaded
            .as_ref()
            .map(|(_, h)| h.device_summary())
            .unwrap_or_default();
        tracing::info!(%devices, "engine reused");
        send(EngineEvent::Reused { devices });
    } else {
        // free the old engine's VRAM before loading the new one
        *loaded = None;
        send(EngineEvent::Loading);
        let t = Instant::now();
        match EngineHost::load(opts, pref) {
            Ok(h) => {
                send(EngineEvent::Loaded {
                    secs: t.elapsed().as_secs_f64(),
                    devices: h.device_summary(),
                    cuda_warning: h.cuda_fallback_warning(),
                });
                *loaded = Some((key, h));
            }
            Err(e) => {
                send(EngineEvent::Fatal(format!("{e:#}")));
                return;
            }
        }
    }
    let Some((_, host)) = loaded.as_ref() else {
        return;
    };
    let (ok, failed) = host.run_batch(pages, out_dir, opts, cancel, &mut |ev| match ev {
        BatchEvent::Start { index, .. } => send(EngineEvent::PageStart { index }),
        BatchEvent::Stage { index, stage } => send(EngineEvent::Stage { index, stage }),
        BatchEvent::Done {
            index, info, secs, ..
        } => send(EngineEvent::PageDone {
            index,
            secs,
            blocks: info
                .blocks
                .iter()
                .filter(|b| !b.translation.is_empty())
                .count(),
        }),
        BatchEvent::Failed { index, error, .. } => send(EngineEvent::PageFailed { index, error }),
    });
    send(EngineEvent::Finished {
        ok,
        failed,
        secs: t_all.elapsed().as_secs_f64(),
        cancelled: cancel.load(Ordering::Relaxed),
    });
}
