//! The API server started from the TUI ("Serve API", D40): in-process (`sumi_server::launch::
//! start`), no child process. Start and stop run off the UI thread; a feed thread turns the
//! server's typed job events into [`ServerMsg`]s. [`Requests`] is the row model of the Requests
//! tab. While the server runs, the TUI's own batches go to its GPU queue at local priority
//! (after every API job) instead of a second engine.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

use sumi::engine::{BatchEvent, Devices, PipelineOptions, run_batch_on};
use sumi_server::ServerHandle;
use sumi_server::events::{JobEvent, JobSummary, Kind, Receiver, RecvError, Source};

use super::engine::EngineEvent;
use super::shell::{Msg, Waker};

#[derive(Debug)]
pub enum ServerMsg {
    Started(Result<Box<Running>, String>),
    Stopped(Result<(), String>),
    /// full state after subscribing or after lagging behind
    Sync(Vec<JobSummary>),
    Job(JobEvent),
}

/// A server that just started (its pairing code was built on the start thread: it writes the PNG).
#[derive(Debug)]
pub struct Running {
    pub handle: ServerHandle,
    /// the shared-GPU hint (stages on CUDA + a local LLM endpoint), if it applies
    pub hint: Option<String>,
}

/// What the shell does with the Requests tab after a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Show,
    Hide,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Starting,
    Running,
    Stopping,
}

/// The server as the TUI sees it.
pub struct ServerUi {
    pub phase: Phase,
    /// URL on this machine once running (loopback for a wildcard bind)
    pub url: String,
    /// the listen address and where host and port came from
    pub bind: String,
    pub token: String,
    pub device: String,
    /// the pairing QR (D45) once running
    pub pairing: Option<sumi_server::pairing::Pairing>,
    /// false: `[serve] show_token = false` / `--token-hidden`: no QR on screen
    pub show_token: bool,
    handle: Option<Box<ServerHandle>>,
}

impl ServerUi {
    pub fn running(&self) -> bool {
        self.phase == Phase::Running
    }

    pub fn state(&self) -> Option<&Arc<sumi_server::State>> {
        self.handle.as_ref().map(|h| &h.state)
    }

    /// The address a phone uses: the first pairing URL when a LAN address was found, else the
    /// local URL (loopback for a wildcard bind).
    pub fn phone_url(&self) -> String {
        match &self.pairing {
            Some(p) if p.lan => p.urls.first().cloned().unwrap_or_else(|| self.url.clone()),
            _ => self.url.clone(),
        }
    }
}

/// Start in the background: flags -> resolved config -> load + bind. Reports [`ServerMsg`].
pub fn start(args: Vec<String>, waker: Waker) -> ServerUi {
    let w = waker.clone();
    std::thread::Builder::new()
        .name("sumi-serve-start".into())
        .spawn(move || {
            let r = (|| -> anyhow::Result<Running> {
                // the file this TUI runs with (`--config` included), as `sumi serve` does
                let label = sumi::config::active_path().display().to_string();
                let host = sumi::engine::serve_host(label)?;
                let p = sumi_server::launch::prepare(args, &host)?
                    .ok_or_else(|| anyhow::anyhow!("--help is not a server option here"))?;
                let local_llm = p.console.local_llm.clone();
                let handle = sumi_server::launch::start(p)?;
                let cuda = sumi_server::colocated::on_cuda(
                    handle.state.devices.iter().map(|(_, d)| d.as_str()),
                );
                let hint = sumi_server::colocated::message(cuda, &local_llm);
                Ok(Running { handle, hint })
            })();
            match r {
                Ok(h) => {
                    feed(
                        Arc::downgrade(&h.handle.state),
                        h.handle.state.jobs.subscribe(),
                        w.clone(),
                    );
                    w.send(Msg::Server(ServerMsg::Started(Ok(Box::new(h)))));
                }
                Err(e) => w.send(Msg::Server(ServerMsg::Started(Err(format!("{e:#}"))))),
            }
        })
        .expect("spawn server start");
    ServerUi {
        phase: Phase::Starting,
        url: String::new(),
        bind: String::new(),
        token: String::new(),
        device: String::new(),
        pairing: None,
        show_token: false,
        handle: None,
    }
}

/// Graceful stop on a thread (joins the server and frees the models).
pub fn stop(ui: &mut ServerUi, waker: &Waker) {
    let Some(h) = ui.handle.take() else { return };
    ui.phase = Phase::Stopping;
    let w = waker.clone();
    std::thread::Builder::new()
        .name("sumi-serve-stop".into())
        .spawn(move || {
            let r = h.stop().map_err(|e| format!("{e:#}"));
            w.send(Msg::Server(ServerMsg::Stopped(r)));
        })
        .expect("spawn server stop");
}

/// Shut down synchronously (quitting the TUI).
pub fn shutdown(ui: Option<ServerUi>) {
    if let Some(h) = ui.and_then(|mut u| u.handle.take()) {
        let _ = h.stop();
    }
}

/// Apply a started message; true when the server is now running.
pub fn on_started(ui: &mut ServerUi, r: Box<Running>) {
    let Running { handle: h, hint: _ } = *r;
    ui.url = h.url.clone();
    ui.token = h.token.clone();
    ui.device = h.state.settings.device.clone();
    ui.bind = h.bind_desc.clone();
    ui.pairing = Some(h.pairing.clone());
    ui.show_token = h.show_token;
    ui.phase = Phase::Running;
    ui.handle = Some(Box::new(h));
}

/// Subscribe first, then snapshot: no event between the two is lost.
fn feed(st: Weak<sumi_server::State>, mut rx: Receiver<JobEvent>, w: Waker) {
    std::thread::Builder::new()
        .name("sumi-serve-feed".into())
        .spawn(move || {
            let sync = |w: &Waker| match st.upgrade() {
                Some(s) => {
                    w.send(Msg::Server(ServerMsg::Sync(s.snapshot())));
                    true
                }
                None => false,
            };
            if !sync(&w) {
                return;
            }
            loop {
                match rx.blocking_recv() {
                    Ok(ev) => w.send(Msg::Server(ServerMsg::Job(ev))),
                    Err(RecvError::Lagged(_)) => {
                        if !sync(&w) {
                            return;
                        }
                    }
                    Err(RecvError::Closed) => return,
                }
            }
        })
        .expect("spawn server feed");
}

// ---------------------------------------------------------------- local batches

/// Run a TUI batch on the server's queue at local priority; reports [`EngineEvent`]s like the
/// engine worker does.
pub fn run_local_batch(
    st: Arc<sumi_server::State>,
    pages: Vec<PathBuf>,
    out_dir: PathBuf,
    opts: PipelineOptions,
    cancel: Arc<AtomicBool>,
    waker: Waker,
) {
    std::thread::Builder::new()
        .name("sumi-local-batch".into())
        .spawn(move || {
            let send = |ev: EngineEvent| waker.send(Msg::Engine(ev));
            let t = Instant::now();
            let Some(q) = st.queue() else {
                send(EngineEvent::Fatal("the server is stopping".into()));
                return;
            };
            // the devices each stage of the server's engine actually loaded on
            let devices = Devices::from_engine(&st.devices);
            send(EngineEvent::Shared {
                device: devices.detect.clone(),
            });
            drop(st);
            let (ok, failed) = run_batch_on(
                &|img, o| q.submit_local(img, o),
                &devices,
                &pages,
                &out_dir,
                &opts,
                &cancel,
                &mut |ev| match ev {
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
                    BatchEvent::Failed { index, error, .. } => {
                        send(EngineEvent::PageFailed { index, error })
                    }
                },
            );
            send(EngineEvent::Finished {
                ok,
                failed,
                secs: t.elapsed().as_secs_f64(),
                cancelled: cancel.load(Ordering::Relaxed),
            });
        })
        .expect("spawn local batch");
}

// ---------------------------------------------------------------- Requests model

/// One server job as a row of the Requests tab.
#[derive(Debug, Clone)]
pub struct Row {
    pub id: String,
    pub request_id: String,
    pub created: Instant,
    pub source: String,
    pub opts: String,
    pub state: &'static str,
    pub stage: Option<String>,
    pub queue_position: Option<u32>,
    pub blocks: usize,
    pub patches: usize,
    pub timings_ms: BTreeMap<String, f64>,
    pub error: Option<String>,
    /// when it started running / finished (live elapsed until then)
    pub started: Option<Instant>,
    pub ended: Option<Instant>,
    pub evicted: bool,
    /// (at, text) for the expanded view
    pub events: Vec<(Instant, String)>,
}

impl Row {
    /// The sumi-log job key (the job span's id field: the first 12 characters).
    pub fn log_key(&self) -> &str {
        self.id.get(..12).unwrap_or(&self.id)
    }

    pub fn elapsed(&self, now: Instant) -> f64 {
        self.ended
            .unwrap_or(now)
            .duration_since(self.created)
            .as_secs_f64()
    }
}

fn source_text(s: &Source) -> String {
    match s {
        Source::Upload => "upload".into(),
        Source::Url(u) => u.clone(),
    }
}

fn describe(k: &Kind) -> String {
    match k {
        Kind::Created { source, opts, .. } => format!("created ({}) {opts}", source_text(source)),
        Kind::Restarted => "restarted".into(),
        Kind::Queued { pos } => format!("queued #{pos}"),
        Kind::Stage { stage } => format!("stage {stage}"),
        Kind::Blocks { n } => format!("{n} blocks"),
        Kind::Patch => "patch".into(),
        Kind::Done {
            timings_ms,
            untranslated,
            ..
        } => format!(
            "done in {:.0} ms{}",
            timings_ms.get("total").copied().unwrap_or(0.0),
            if *untranslated > 0 {
                format!(" · partial: {untranslated} lines untranslated (not cached)")
            } else {
                String::new()
            }
        ),
        Kind::Failed {
            code,
            message,
            stage,
        } => format!(
            "failed [{code}] at {}: {message}",
            stage.as_deref().unwrap_or("-")
        ),
        Kind::Cancelled => "cancelled".into(),
        Kind::Moved { from } => format!("fetched; was {}", from.get(..12).unwrap_or(from)),
        Kind::Evicted => "evicted from the cache".into(),
    }
}

/// Rows of every job seen since the server started (oldest first).
#[derive(Default)]
pub struct Requests {
    pub rows: Vec<Row>,
}

impl Requests {
    fn find(&mut self, id: &str) -> Option<&mut Row> {
        self.rows.iter_mut().find(|r| r.id == id)
    }

    pub fn sync(&mut self, snap: Vec<JobSummary>) {
        for s in snap {
            let terminal = matches!(s.state, "done" | "failed" | "cancelled");
            let now = Instant::now();
            let fresh = Row {
                id: s.id.clone(),
                request_id: s.request_id,
                created: s.created,
                source: source_text(&s.source),
                opts: s.opts,
                state: s.state,
                stage: s.stage,
                queue_position: s.queue_position,
                blocks: s.blocks,
                patches: s.patches,
                timings_ms: s.timings_ms,
                error: s.error.map(|(c, m)| format!("[{c}] {m}")),
                started: (s.state != "queued").then_some(s.created),
                ended: terminal.then_some(now),
                evicted: false,
                events: Vec::new(),
            };
            match self.find(&s.id) {
                // keep the event history and times already seen; take the current state
                Some(r) => {
                    let (events, started, ended) =
                        (std::mem::take(&mut r.events), r.started, r.ended);
                    *r = Row {
                        events,
                        started: started.or(fresh.started),
                        ended: ended.or(fresh.ended),
                        ..fresh
                    };
                }
                None => self.rows.push(fresh),
            }
        }
        self.rows.sort_by_key(|r| r.created);
    }

    pub fn apply(&mut self, ev: JobEvent) {
        if let Kind::Created { source, opts, .. } = &ev.kind
            && self.find(&ev.id).is_none()
        {
            self.rows.push(Row {
                id: ev.id.clone(),
                request_id: ev.request_id.clone(),
                created: ev.at,
                source: source_text(source),
                opts: opts.clone(),
                state: "queued",
                stage: None,
                queue_position: None,
                blocks: 0,
                patches: 0,
                timings_ms: BTreeMap::new(),
                error: None,
                started: None,
                ended: None,
                evicted: false,
                events: Vec::new(),
            });
        }
        if let Kind::Moved { from } = &ev.kind
            && let Some(r) = self.find(from)
        {
            r.id = ev.id.clone();
        }
        let text = describe(&ev.kind);
        let Some(r) = self.find(&ev.id) else { return };
        if !ev.request_id.is_empty() {
            r.request_id = ev.request_id.clone();
        }
        match ev.kind {
            Kind::Restarted => {
                r.state = "queued";
                r.stage = None;
                r.blocks = 0;
                r.patches = 0;
                r.error = None;
                r.timings_ms.clear();
                r.created = ev.at;
                r.started = None;
                r.ended = None;
            }
            Kind::Queued { pos } => {
                r.state = "queued";
                r.queue_position = Some(pos);
            }
            Kind::Stage { stage } => {
                if stage != "fetch" {
                    r.started.get_or_insert(ev.at);
                }
                r.state = "running";
                r.queue_position = None;
                r.stage = Some(stage);
            }
            Kind::Blocks { n } => r.blocks = n,
            Kind::Patch => r.patches += 1,
            Kind::Done { timings_ms, .. } => {
                r.state = "done";
                r.timings_ms = timings_ms;
                r.ended = Some(ev.at);
            }
            Kind::Failed { code, message, .. } => {
                r.state = "failed";
                r.error = Some(format!("[{code}] {message}"));
                r.ended = Some(ev.at);
            }
            Kind::Cancelled => {
                r.state = "cancelled";
                r.ended = Some(ev.at);
            }
            Kind::Evicted => r.evicted = true,
            Kind::Created { .. } | Kind::Moved { .. } => {}
        }
        // patches are frequent; the count says enough
        if !matches!(text.as_str(), "patch") {
            r.events.push((ev.at, text));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(id: &str, kind: Kind) -> JobEvent {
        JobEvent {
            id: id.into(),
            request_id: "r1".into(),
            at: Instant::now(),
            kind,
        }
    }

    #[test]
    fn rows_follow_the_job_lifecycle() {
        let mut q = Requests::default();
        q.apply(ev(
            "u1",
            Kind::Created {
                source: Source::Url("http://x/p.png".into()),
                position: None,
                opts: "detect ja->en webp".into(),
                depth: None,
            },
        ));
        q.apply(ev(
            "u1",
            Kind::Stage {
                stage: "fetch".into(),
            },
        ));
        q.apply(ev("img123456789abc", Kind::Moved { from: "u1".into() }));
        q.apply(ev("img123456789abc", Kind::Queued { pos: 2 }));
        q.apply(ev(
            "img123456789abc",
            Kind::Stage {
                stage: "ocr".into(),
            },
        ));
        q.apply(ev("img123456789abc", Kind::Blocks { n: 7 }));
        q.apply(ev("img123456789abc", Kind::Patch));
        let mut t = BTreeMap::new();
        t.insert("total".to_string(), 812.0);
        q.apply(ev(
            "img123456789abc",
            Kind::Done {
                timings_ms: t,
                untranslated: 0,
                context_used: None,
            },
        ));
        assert_eq!(q.rows.len(), 1);
        let r = &q.rows[0];
        assert_eq!(r.id, "img123456789abc");
        assert_eq!(r.log_key(), "img123456789");
        assert_eq!((r.state, r.blocks, r.patches), ("done", 7, 1));
        assert!(r.started.is_some() && r.ended.is_some());
        assert_eq!(r.source, "http://x/p.png");
        let texts: Vec<&str> = r.events.iter().map(|e| e.1.as_str()).collect();
        assert_eq!(
            texts,
            [
                "created (http://x/p.png) detect ja->en webp",
                "stage fetch",
                "fetched; was u1",
                "queued #2",
                "stage ocr",
                "7 blocks",
                "done in 812 ms"
            ]
        );
    }

    #[test]
    fn sync_keeps_history_and_restart_resets() {
        let mut q = Requests::default();
        q.apply(ev(
            "a",
            Kind::Created {
                source: Source::Upload,
                position: None,
                opts: String::new(),
                depth: None,
            },
        ));
        q.apply(ev(
            "a",
            Kind::Failed {
                code: "internal".into(),
                message: "boom".into(),
                stage: Some("ocr".into()),
            },
        ));
        assert_eq!(q.rows[0].error.as_deref(), Some("[internal] boom"));
        q.sync(vec![JobSummary {
            id: "a".into(),
            request_id: "r2".into(),
            created: q.rows[0].created,
            source: Source::Upload,
            position: None,
            opts: String::new(),
            state: "failed",
            stage: Some("ocr".into()),
            queue_position: None,
            blocks: 0,
            patches: 0,
            timings_ms: BTreeMap::new(),
            untranslated: 0,
            error: Some(("internal".into(), "boom".into())),
        }]);
        assert_eq!(q.rows[0].events.len(), 2, "history kept across a resync");
        assert_eq!(q.rows[0].request_id, "r2");
        q.apply(ev("a", Kind::Restarted));
        let r = &q.rows[0];
        assert_eq!(
            (r.state, r.error.is_none(), r.ended.is_none()),
            ("queued", true, true)
        );
    }
}
