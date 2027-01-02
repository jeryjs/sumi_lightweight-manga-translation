//! State shared by the views and overlays, and the actions on it. Nothing here blocks the UI
//! thread: file pickers, the GPU probe, downloads, the catalogue refresh and clipboard reads
//! run on their own threads and report back as [`Msg`]s through the [`Waker`].

use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use sumi::engine::{PipelineOptions, default_out_dir};
use sumi::models::{self, DlEvent, ModelStatus, Need};
use sumi_engine::catalog::Model;
use sumi_runtime::runtime::DevicePref;

use super::engine::{EngineEvent, EngineWorker};
use super::inputs::InputSet;
use super::server::{self as srv, Requests, ServerMsg, ServerUi, Tab};
use super::shell::{Msg, Waker};
use super::toast::{Kind, Toasts};

pub const DEVICES: &[&str] = &["auto", "cuda", "cpu"];
pub const LANGS: &[&str] = &["auto", "ja", "zh"];

#[derive(Debug, Clone, Default)]
pub struct PageState {
    pub name: String,
    pub stage: Option<&'static str>,
    pub done: Option<f64>,
    pub blocks: usize,
    pub error: Option<String>,
}

/// A model row's place in the download queue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DlState {
    Idle,
    /// position in the queue, 1 = next
    Queued(usize),
    /// percent of the current file
    Running(u8),
    Failed(String),
}

/// The current (or last) batch.
pub struct Batch {
    pub pages: Vec<PageState>,
    pub started: Instant,
    pub finished: bool,
}

/// Which native picker answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pick {
    Files,
    Folder,
    Output,
    ModelsDir,
}

#[derive(Debug)]
pub enum DlMsg {
    /// the worker took this item off the queue
    Started(String),
    Ev(DlEvent),
    /// an item ended: None = ok, Some(error); a cancelled item reports "cancelled"
    Ended(String, Option<String>),
    /// the queue ran dry and the worker stopped
    Finished,
}

/// One queued download: a catalogue model or the platform ONNX Runtime (U9).
#[derive(Debug, Clone)]
pub enum DlItem {
    Model(Box<Model>),
    Ort,
}

impl DlItem {
    pub fn id(&self) -> &str {
        match self {
            DlItem::Model(m) => &m.id,
            DlItem::Ort => sumi_runtime::ortfetch::ID,
        }
    }
}

/// The download queue (U9): Get on several models queues them; one worker thread fetches them in
/// order. Queued items can be removed; the current one is cancelled with its own flag, so the
/// rest of the queue continues.
pub struct Download {
    /// the whole queue: stop after the current item, drop the rest
    cancel_all: Arc<AtomicBool>,
    /// the item being fetched
    cancel_item: Arc<Mutex<Arc<AtomicBool>>>,
    queue: Arc<Mutex<VecDeque<DlItem>>>,
    pub current: String,
    pub file: String,
    pub done: u64,
    pub total: u64,
    /// ids that ended with an error this session (shown per row, cleared on a new Get)
    pub failed: Vec<(String, String)>,
    /// ids finished ok in this queue run
    pub ok: Vec<String>,
}

impl Download {
    fn spawn(first: Vec<DlItem>, waker: Waker) -> Self {
        let cancel_all = Arc::new(AtomicBool::new(false));
        let cancel_item = Arc::new(Mutex::new(Arc::new(AtomicBool::new(false))));
        let queue = Arc::new(Mutex::new(first.into_iter().collect::<VecDeque<_>>()));
        let (c_all, c_item, q) = (cancel_all.clone(), cancel_item.clone(), queue.clone());
        let dir = sumi::config::models_dir();
        let root = sumi::config::project_root();
        std::thread::Builder::new()
            .name("sumi-download".into())
            .spawn(move || {
                loop {
                    if c_all.load(Ordering::Relaxed) {
                        break;
                    }
                    let Some(item) = q.lock().expect("download queue").pop_front() else {
                        break;
                    };
                    let flag = Arc::new(AtomicBool::new(false));
                    *c_item.lock().expect("download flag") = flag.clone();
                    let id = item.id().to_string();
                    waker.send(Msg::Download(DlMsg::Started(id.clone())));
                    let w = waker.clone();
                    let mut on = |ev: DlEvent| {
                        log_download(&ev);
                        w.send(Msg::Download(DlMsg::Ev(ev)));
                    };
                    let r = match &item {
                        DlItem::Model(m) => {
                            tracing::info!(target: "sumi::download", model = %m.id, dir = %m.path(&dir).display(), "downloading");
                            models::fetch_model(m, &dir, &flag, &mut on)
                        }
                        DlItem::Ort => {
                            tracing::info!(target: "sumi::download", model = %id, version = sumi_runtime::ortfetch::VERSION, "downloading");
                            sumi_runtime::ortfetch::fetch_ort(&root, &flag, &mut on).map(|_| ())
                        }
                    };
                    let err = match r {
                        Ok(()) => {
                            tracing::info!(target: "sumi::download", model = %id, "downloaded (sha256 verified)");
                            None
                        }
                        Err(_) if flag.load(Ordering::Relaxed) => {
                            tracing::info!(target: "sumi::download", model = %id, "download cancelled");
                            Some("cancelled".to_string())
                        }
                        Err(e) => {
                            let e = format!("{e:#}");
                            tracing::warn!(target: "sumi::download", model = %id, error = %e, "download failed");
                            Some(e)
                        }
                    };
                    waker.send(Msg::Download(DlMsg::Ended(id, err)));
                }
                waker.send(Msg::Download(DlMsg::Finished));
            })
            .expect("spawn download thread");
        Self {
            cancel_all,
            cancel_item,
            queue,
            current: String::new(),
            file: String::new(),
            done: 0,
            total: 0,
            failed: Vec::new(),
            ok: Vec::new(),
        }
    }

    /// A queue without its worker (tests: queue bookkeeping, row states, drawing).
    #[cfg(test)]
    pub fn idle_queue(items: Vec<DlItem>) -> Self {
        Self {
            cancel_all: Arc::new(AtomicBool::new(false)),
            cancel_item: Arc::new(Mutex::new(Arc::new(AtomicBool::new(false)))),
            queue: Arc::new(Mutex::new(items.into_iter().collect())),
            current: String::new(),
            file: String::new(),
            done: 0,
            total: 0,
            failed: Vec::new(),
            ok: Vec::new(),
        }
    }

    /// Stop the current item and drop everything queued.
    pub fn cancel(&self) {
        self.cancel_all.store(true, Ordering::Relaxed);
        self.queue.lock().expect("download queue").clear();
        self.cancel_item
            .lock()
            .expect("download flag")
            .store(true, Ordering::Relaxed);
    }

    /// Append items not queued or running yet; returns how many were added.
    fn push(&self, items: Vec<DlItem>) -> usize {
        let mut q = self.queue.lock().expect("download queue");
        let mut n = 0;
        for it in items {
            if it.id() != self.current && !q.iter().any(|x| x.id() == it.id()) {
                q.push_back(it);
                n += 1;
            }
        }
        n
    }

    /// Ids waiting, in order.
    pub fn queued(&self) -> Vec<String> {
        self.queue
            .lock()
            .expect("download queue")
            .iter()
            .map(|i| i.id().to_string())
            .collect()
    }

    /// Cancel one id: the running item stops (the queue goes on), a queued one is removed.
    fn cancel_one(&self, id: &str) -> bool {
        if id == self.current {
            self.cancel_item
                .lock()
                .expect("download flag")
                .store(true, Ordering::Relaxed);
            return true;
        }
        let mut q = self.queue.lock().expect("download queue");
        let n = q.len();
        q.retain(|i| i.id() != id);
        q.len() != n
    }
}

/// Download progress for the log: one line per file (byte progress stays in the Models overlay).
fn log_download(ev: &DlEvent) {
    if let DlEvent::File {
        key,
        path,
        index,
        count,
        size,
    } = ev
    {
        tracing::info!(
            target: "sumi::download",
            model = %key,
            file = %path,
            size = %sumi_runtime::models::human(*size),
            "file {}/{}",
            index + 1,
            count
        );
    }
}

/// What [`State::start`] did.
#[derive(Debug, PartialEq, Eq)]
pub enum Start {
    Started,
    /// runtime or required models missing: the caller shows the Models overlay
    Blocked,
    NotReady,
}

pub struct State {
    pub inputs: InputSet,
    pub out_dir: PathBuf,
    pub device: usize,
    pub opts: PipelineOptions,
    /// None while nvidia-smi is still being asked
    pub gpus: Option<Vec<String>>,
    pub models: Vec<ModelStatus>,
    pub ort: Option<PathBuf>,
    pub cuda: bool,
    pub dl: Option<Download>,
    /// failures of the last download queue (per-row marks until the next Get)
    pub dl_failed: Vec<(String, String)>,
    engine: Option<EngineWorker>,
    pub batch: Option<Batch>,
    /// device summary of the loaded engine
    pub loaded: Option<String>,
    /// the in-process API server (Serve API)
    pub server: Option<ServerUi>,
    /// jobs of the running server, for the Requests tab
    pub requests: Requests,
    /// cancel flag of a batch running on the server's queue
    local_cancel: Option<Arc<AtomicBool>>,
    /// transient messages (bottom-right toasts)
    pub toasts: Toasts,
    /// the model selection does not resolve (full error text)
    pub model_err: Option<String>,
    /// overrides replaced by the preset pick for this language (one line each)
    pub model_warn: Vec<String>,
    /// a native picker is open
    pub picking: bool,
    pub waker: Waker,
    pub quit: bool,
    /// Translator overlay tests this session: profile -> (what was tested, passed)
    pub tested: std::collections::HashMap<String, (u64, bool)>,
    /// the shared-GPU hint was shown this session (it is shown once)
    pub gpu_hint_shown: bool,
}

impl State {
    pub fn new(
        opts: PipelineOptions,
        pref: DevicePref,
        out: Option<PathBuf>,
        inputs: Vec<PathBuf>,
        waker: Waker,
    ) -> Self {
        let mut set = InputSet::default();
        set.add(inputs);
        let w = waker.clone();
        std::thread::Builder::new()
            .name("sumi-gpu-probe".into())
            .spawn(move || w.send(Msg::Gpus(detect_gpus())))
            .expect("spawn gpu probe");
        let mut st = Self {
            inputs: set,
            out_dir: out.unwrap_or_else(default_out_dir),
            device: DEVICES
                .iter()
                .position(|d| *d == pref.as_str())
                .unwrap_or(0),
            toasts: Toasts::default(),
            model_err: None,
            model_warn: Vec::new(),
            opts,
            gpus: None,
            models: Vec::new(),
            ort: None,
            cuda: false,
            dl: None,
            dl_failed: Vec::new(),
            engine: None,
            batch: None,
            loaded: None,
            server: None,
            requests: Requests::default(),
            local_cancel: None,
            picking: false,
            waker,
            quit: false,
            tested: Default::default(),
            gpu_hint_shown: false,
        };
        st.refresh_models();
        st
    }

    /// The shared-GPU hint (once per session) when this engine's stages loaded on CUDA and a
    /// routed translator endpoint is on this machine; `devices` is `device[..]: detect=cuda ...`.
    fn gpu_hint(&mut self, devices: &str) {
        if self.gpu_hint_shown {
            return;
        }
        let cuda = sumi_server::colocated::on_cuda(
            devices
                .split_whitespace()
                .filter_map(|kv| kv.split_once('=').map(|(_, v)| v)),
        );
        let local = sumi::config::translate_settings()
            .map(|t| sumi_server::colocated::local_endpoints(&t))
            .unwrap_or_default();
        if let Some(m) = sumi_server::colocated::message(cuda, &local) {
            self.gpu_hint_shown = true;
            self.say(Kind::Warn, m);
        }
    }

    /// A transient message (toast); every caller states its kind.
    /// A toast; it is logged too (target `sumi::tui`), so the Logs tab holds every message.
    pub fn say(&mut self, kind: Kind, text: impl Into<String>) {
        let text = text.into();
        match kind {
            Kind::Error => tracing::error!(target: "sumi::tui", "{text}"),
            Kind::Warn => tracing::warn!(target: "sumi::tui", "{text}"),
            Kind::Info | Kind::Ok => tracing::info!(target: "sumi::tui", "{text}"),
        }
        self.toasts.push(kind, text);
    }

    /// Cancel a job of the in-process server (Requests context menu).
    pub fn cancel_job(&mut self, id: &str) {
        let Some(s) = self.server.as_ref().and_then(|s| s.state().cloned()) else {
            return;
        };
        let short = id.get(..12).unwrap_or(id).to_string();
        if sumi_server::cancel_now(&s, id) {
            self.say(Kind::Ok, format!("cancelled job {short}"));
        } else {
            self.say(Kind::Warn, format!("job {short} already ended"));
        }
    }

    pub fn running(&self) -> bool {
        self.batch.as_ref().is_some_and(|b| !b.finished)
    }

    /// Something is moving on screen (clocks, gauges): the shell keeps a slow tick.
    pub fn animating(&self) -> bool {
        self.running() || self.dl.is_some()
    }

    pub fn can_start(&self) -> bool {
        !self.running() && !self.inputs.is_empty() && self.dl.is_none() && self.blocker().is_none()
    }

    /// Model / runtime status for the current settings (stats files: call on change only).
    pub fn refresh_models(&mut self) {
        self.models = models::status(&self.opts);
        // why the selection does not resolve (the Models block shows it instead of going blank)
        self.model_err = models::selection_error(&self.opts);
        self.model_warn = models::warnings(&self.opts);
        self.ort = sumi_runtime::runtime::ort_dll_path();
        self.cuda = sumi_runtime::runtime::cuda_runtime_present();
    }

    /// Why translation can't start right now (missing runtime / needed models), if anything.
    pub fn blocker(&self) -> Option<String> {
        if self.ort.is_none() {
            return Some("ONNX Runtime missing · press m".into());
        }
        let miss = self
            .models
            .iter()
            .filter(|m| m.need == Need::Required && !m.present)
            .count();
        if miss > 0 {
            return Some(format!("{miss} required model(s) missing · press m"));
        }
        // D50: lite-4g / mobile-8g with no endpoint and no opt-in local model
        self.models
            .iter()
            .any(|m| {
                m.model.stage == sumi_engine::catalog::Stage::Translate
                    && m.need == Need::Optional
                    && m.why.contains("opt-in")
                    && !m.present
            })
            .then(|| "no translator: add an endpoint (t) or get the offline one (m)".into())
    }

    pub fn add_inputs(&mut self, paths: Vec<PathBuf>) {
        if self.running() || paths.is_empty() {
            return;
        }
        let n = self.inputs.add(paths);
        if n == 0 {
            self.say(Kind::Warn, "no new images found in drop");
        } else {
            self.say(Kind::Ok, format!("+{n} page(s)"));
        }
    }

    /// Open a native picker on its own thread; the answer arrives as [`Msg::Picked`].
    pub fn pick(&mut self, what: Pick) {
        if self.picking {
            return;
        }
        self.picking = true;
        self.say(Kind::Info, "waiting for the file dialog…");
        let w = self.waker.clone();
        let out = self.out_dir.clone();
        std::thread::Builder::new()
            .name("sumi-picker".into())
            .spawn(move || {
                let r = match what {
                    Pick::Files => rfd::FileDialog::new()
                        .set_title("sumi — pick manga pages")
                        .add_filter("images", super::inputs::IMAGE_EXTS)
                        .pick_files(),
                    Pick::Folder => rfd::FileDialog::new()
                        .set_title("sumi — pick a chapter folder")
                        .pick_folders(),
                    Pick::Output => rfd::FileDialog::new()
                        .set_title("sumi — output folder")
                        .set_directory(&out)
                        .pick_folder()
                        .map(|d| vec![d]),
                    Pick::ModelsDir => rfd::FileDialog::new()
                        .set_title("sumi — models folder")
                        .pick_folder()
                        .map(|d| vec![d]),
                };
                w.send(Msg::Picked(what, r));
            })
            .expect("spawn picker thread");
    }

    pub fn on_picked(&mut self, what: Pick, r: Option<Vec<PathBuf>>) {
        self.picking = false;
        let Some(v) = r else {
            self.say(Kind::Info, "nothing picked");
            return;
        };
        match what {
            Pick::Files | Pick::Folder => self.add_inputs(v),
            Pick::Output => {
                if let Some(d) = v.into_iter().next() {
                    self.say(Kind::Ok, format!("output: {}", d.display()));
                    self.out_dir = d;
                }
            }
            Pick::ModelsDir => {
                if let Some(d) = v.into_iter().next() {
                    self.set_models_dir(Some(d));
                }
            }
        }
    }

    pub fn set_models_dir(&mut self, d: Option<PathBuf>) {
        let (k, m) = match sumi::config::save_models_dir(d.as_deref()) {
            Ok(p) => (
                Kind::Ok,
                format!(
                    "models folder: {} (saved to {})",
                    sumi::config::models_dir().display(),
                    p.display()
                ),
            ),
            Err(e) => (Kind::Error, format!("could not save models folder: {e:#}")),
        };
        self.say(k, m);
        self.refresh_models();
    }

    pub fn start(&mut self) -> Start {
        if !self.running() && self.blocker().is_some() {
            self.refresh_models();
            if let Some(b) = self.blocker() {
                self.say(Kind::Warn, b);
                return Start::Blocked;
            }
        }
        if !self.can_start() {
            return Start::NotReady;
        }
        let pages = self.inputs.pages();
        self.batch = Some(Batch {
            pages: pages
                .iter()
                .map(|p| PageState {
                    name: p
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    ..Default::default()
                })
                .collect(),
            started: Instant::now(),
            finished: false,
        });
        let pref: DevicePref = DEVICES[self.device].parse().unwrap_or(DevicePref::Auto);
        self.say(Kind::Info, "starting…");
        // one engine owner: while the API server runs, pages go to its queue after API jobs
        if let Some(s) = self.server.as_ref().and_then(|s| s.state().cloned()) {
            let c = Arc::new(AtomicBool::new(false));
            self.local_cancel = Some(c.clone());
            srv::run_local_batch(
                s,
                pages,
                self.out_dir.clone(),
                self.opts.clone(),
                c,
                self.waker.clone(),
            );
            return Start::Started;
        }
        self.local_cancel = None;
        let waker = self.waker.clone();
        self.engine
            .get_or_insert_with(|| EngineWorker::start(waker))
            .run(pages, self.out_dir.clone(), self.opts.clone(), pref);
        Start::Started
    }

    pub fn cancel(&mut self) -> bool {
        if let Some(c) = &self.local_cancel
            && self.running()
        {
            c.store(true, Ordering::Relaxed);
            self.say(Kind::Warn, "cancelling after current page…");
            return true;
        }
        match &self.engine {
            Some(e) if self.running() => {
                e.cancel();
                self.say(Kind::Warn, "cancelling after current page…");
                true
            }
            _ => false,
        }
    }

    pub fn on_engine(&mut self, ev: EngineEvent) {
        fn page(b: &mut Option<Batch>, i: usize) -> Option<&mut PageState> {
            b.as_mut().and_then(|b| b.pages.get_mut(i))
        }
        match ev {
            EngineEvent::Loading => self.say(Kind::Info, "loading models…"),
            EngineEvent::Loaded {
                secs,
                devices,
                cuda_warning,
            } => {
                self.say(Kind::Ok, format!("models loaded in {secs:.1}s"));
                if let Some(w) = cuda_warning {
                    self.say(Kind::Warn, w);
                }
                self.gpu_hint(&devices);
                self.loaded = Some(devices);
            }
            EngineEvent::Reused { devices } => {
                self.say(Kind::Info, "models already loaded");
                self.loaded = Some(devices);
            }
            EngineEvent::Shared { device } => {
                self.say(
                    Kind::Info,
                    format!("on the API server's engine ({device}), after API jobs"),
                );
            }
            EngineEvent::PageStart { index } => {
                if let Some(p) = page(&mut self.batch, index) {
                    p.stage = Some("start");
                }
            }
            EngineEvent::Stage { index, stage } => {
                if let Some(p) = page(&mut self.batch, index) {
                    p.stage = Some(stage);
                }
            }
            EngineEvent::PageDone {
                index,
                secs,
                blocks,
            } => {
                if let Some(p) = page(&mut self.batch, index) {
                    p.done = Some(secs);
                    p.blocks = blocks;
                }
            }
            EngineEvent::PageFailed { index, error } => {
                if let Some(p) = page(&mut self.batch, index) {
                    p.error = Some(error);
                }
            }
            EngineEvent::Finished {
                ok,
                failed,
                secs,
                cancelled,
            } => {
                if let Some(b) = &mut self.batch {
                    b.finished = true;
                }
                let k = Kind::batch(ok, failed, cancelled);
                self.say(
                    k,
                    format!(
                        "{} {ok} ok, {failed} failed in {secs:.1}s",
                        if cancelled {
                            "cancelled —"
                        } else {
                            "done —"
                        }
                    ),
                );
            }
            EngineEvent::Fatal(e) => {
                if let Some(b) = &mut self.batch {
                    b.finished = true;
                }
                self.loaded = None;
                self.say(Kind::Error, format!("error: {e}"));
            }
        }
    }

    /// Download these models (re-exports without a URL are reported, not fetched): starts the
    /// queue, or appends to the running one.
    pub fn download(&mut self, list: Vec<Model>) {
        let (get, skip): (Vec<Model>, Vec<Model>) =
            list.into_iter().partition(|m| !m.urls.is_empty());
        if let Some(m) = skip.first() {
            self.say(Kind::Warn, format!("{}: {}", m.id, models::export_hint(m)));
        }
        self.enqueue(
            get.into_iter()
                .map(|m| DlItem::Model(Box::new(m)))
                .collect(),
        );
    }

    /// Fetch ONNX Runtime for this platform into runtime/ort (U9).
    pub fn download_ort(&mut self) {
        if sumi_runtime::ortfetch::pin().is_none() {
            self.say(
                Kind::Warn,
                format!(
                    "no ONNX Runtime download for this platform: {}",
                    sumi_runtime::runtime::ort_missing_hint()
                ),
            );
            return;
        }
        self.enqueue(vec![DlItem::Ort]);
    }

    fn enqueue(&mut self, items: Vec<DlItem>) {
        if items.is_empty() {
            return;
        }
        if self.running() {
            self.say(Kind::Warn, "a job is running: download after it finishes");
            return;
        }
        let ids: Vec<String> = items.iter().map(|i| i.id().to_string()).collect();
        match &mut self.dl {
            Some(d) => {
                d.failed.retain(|(k, _)| !ids.contains(k));
                let n = d.push(items);
                if n > 0 {
                    self.say(Kind::Info, format!("queued {}", ids.join(", ")));
                }
            }
            None => {
                self.say(Kind::Info, format!("downloading {}…", ids.join(", ")));
                let mut d = Download::spawn(items, self.waker.clone());
                d.failed = std::mem::take(&mut self.dl_failed);
                d.failed.retain(|(k, _)| !ids.contains(k));
                self.dl = Some(d);
            }
        }
    }

    /// Stop one queued or running download (the rest of the queue continues).
    pub fn cancel_one(&mut self, id: &str) {
        if let Some(d) = &self.dl
            && d.cancel_one(id)
        {
            self.say(Kind::Warn, format!("{id}: cancelled"));
        }
    }

    /// Where a model stands in the download queue, for its row.
    pub fn dl_state(&self, id: &str) -> DlState {
        if let Some(d) = &self.dl {
            if d.current == id {
                return DlState::Running(
                    (d.done * 100).checked_div(d.total).unwrap_or(0).min(100) as u8
                );
            }
            if let Some(i) = d.queued().iter().position(|k| k == id) {
                return DlState::Queued(i + 1);
            }
        }
        let failed = self.dl.as_ref().map_or(&self.dl_failed, |d| &d.failed);
        match failed.iter().find(|(k, _)| k == id) {
            Some((_, e)) => DlState::Failed(e.clone()),
            None => DlState::Idle,
        }
    }

    /// Whether model `id` can be deleted now, or why not.
    pub fn delete_block(&self, id: &str) -> Option<&'static str> {
        if matches!(self.dl_state(id), DlState::Running(_) | DlState::Queued(_)) {
            return Some("in the download queue");
        }
        if self.running() && self.in_use(id) {
            return Some("in use by the running job");
        }
        if self.server.as_ref().is_some_and(|s| s.running()) && self.in_use(id) {
            return Some("in use by the API server");
        }
        None
    }

    /// The model is part of the current selection (needed now).
    fn in_use(&self, id: &str) -> bool {
        self.models
            .iter()
            .any(|m| m.model.id == id && m.need == Need::Required)
    }

    /// Delete an installed model's files (and its folder when nothing else is left in it). The
    /// idle engine is unloaded first so no file is held open.
    pub fn delete_model(&mut self, id: &str) {
        if let Some(why) = self.delete_block(id) {
            self.say(Kind::Warn, format!("{id}: not deleted, {why}"));
            return;
        }
        let Some(m) = self.models.iter().find(|m| m.model.id == id).cloned() else {
            return;
        };
        if let Some(e) = &self.engine {
            e.unload();
            self.loaded = None;
        }
        let r = models::delete_model(&m.model, &sumi::config::models_dir());
        self.refresh_models();
        match r {
            Ok(freed) => {
                tracing::info!(target: "sumi::download", model = %id, freed = %models::human(freed), "deleted");
                self.say(Kind::Ok, format!("deleted {id} ({})", models::human(freed)));
            }
            Err(e) => self.say(Kind::Error, format!("{id}: {e:#}")),
        }
    }

    /// Missing models that are needed for the current settings.
    pub fn missing(&self, required_only: bool) -> Vec<Model> {
        self.models
            .iter()
            .filter(|m| {
                !m.present
                    && if required_only {
                        m.need == Need::Required
                    } else {
                        m.need != Need::Unused
                    }
            })
            .map(|m| m.model.clone())
            .collect()
    }

    pub fn on_download(&mut self, m: DlMsg) {
        let Some(d) = &mut self.dl else { return };
        match m {
            DlMsg::Started(id) => {
                d.current = id;
                d.file.clear();
                d.done = 0;
                d.total = 0;
            }
            DlMsg::Ev(DlEvent::File {
                path, index, count, ..
            }) => {
                d.file = format!("{path} ({}/{count})", index + 1);
            }
            DlMsg::Ev(DlEvent::Bytes { done, total, .. }) => {
                d.done = done;
                d.total = total;
            }
            DlMsg::Ev(DlEvent::Done { .. }) => {}
            DlMsg::Ended(id, err) => {
                d.current.clear();
                match err {
                    None => d.ok.push(id),
                    Some(e) if e == "cancelled" => {}
                    Some(e) => d.failed.push((id, e)),
                }
                // installed state per row follows each item, not only the end of the queue
                self.refresh_models();
            }
            DlMsg::Finished => {
                let cancelled = d.cancel_all.load(Ordering::Relaxed);
                let Some(d) = self.dl.take() else { return };
                self.dl_failed = d.failed;
                self.refresh_models();
                let (k, m) = if cancelled {
                    (Kind::Warn, "downloads cancelled".to_string())
                } else if !self.dl_failed.is_empty() {
                    (
                        Kind::Error,
                        format!(
                            "download failed: {}",
                            self.dl_failed
                                .iter()
                                .map(|(k, e)| format!("{k}: {e}"))
                                .collect::<Vec<_>>()
                                .join("; ")
                        ),
                    )
                } else if let Some(b) = self.blocker() {
                    (Kind::Warn, b)
                } else {
                    (Kind::Ok, "models ready ✓".to_string())
                };
                self.say(k, m);
            }
        }
    }

    pub fn cancel_download(&mut self) {
        if let Some(d) = &self.dl {
            d.cancel();
            self.say(Kind::Warn, "cancelling downloads…");
        }
    }

    /// Start or stop the in-process API server (off the UI thread; answers as [`Msg::Server`]).
    pub fn toggle_server(&mut self) {
        let local_batch = self.running() && self.local_cancel.is_some();
        let batch = self.running();
        match &mut self.server {
            Some(s) if s.running() => {
                if local_batch {
                    self.say(
                        Kind::Warn,
                        "a batch is using the server's engine: cancel it first",
                    );
                    return;
                }
                srv::stop(s, &self.waker);
                self.say(Kind::Info, "stopping the server…");
            }
            Some(_) => {}
            None => {
                if batch {
                    self.say(Kind::Warn, "wait for the batch to finish before serving");
                    return;
                }
                // protocol v1 server (D35); casing and SFX are per-job options in the protocol
                // no --host / --port: the bind follows env HOST / PORT, then [serve], then
                // 0.0.0.0:5031, exactly as `sumi serve` (launch::listen)
                let mut args: Vec<String> = [
                    "--backend",
                    self.opts.backend.as_str(),
                    "--source-lang",
                    self.opts.lang.as_str(),
                ]
                .map(String::from)
                .to_vec();
                if DEVICES[self.device] == "cpu" {
                    args.push("--no-gpu".into());
                }
                // token and caches live under the project data folder, not the launch cwd
                args.push("--data-dir".into());
                args.push(
                    sumi::config::project_root()
                        .join("data")
                        .join("server")
                        .display()
                        .to_string(),
                );
                // the server owns the GPU: free our engine first
                if let Some(e) = &self.engine {
                    e.unload();
                    self.loaded = None;
                }
                self.requests = Requests::default();
                self.say(Kind::Info, "starting the server…");
                self.server = Some(srv::start(args, self.waker.clone()));
            }
        }
    }

    /// A message of the in-process server; tells the shell to show or hide the Requests tab.
    pub fn on_server(&mut self, m: ServerMsg) -> Option<Tab> {
        match m {
            ServerMsg::Started(Ok(h)) => {
                let hint = h.hint.clone();
                let s = self.server.as_mut()?;
                srv::on_started(s, h);
                let msg = format!("serving {} ({})", s.bind, s.device);
                self.say(Kind::Ok, msg);
                if let Some(m) = hint.filter(|_| !self.gpu_hint_shown) {
                    self.gpu_hint_shown = true;
                    self.say(Kind::Warn, m);
                }
                Some(Tab::Show)
            }
            ServerMsg::Started(Err(e)) => {
                self.server = None;
                self.say(Kind::Error, format!("failed to start server: {e}"));
                None
            }
            ServerMsg::Stopped(r) => {
                self.server = None;
                match r {
                    Ok(()) => self.say(Kind::Info, "server stopped"),
                    Err(e) => self.say(Kind::Error, format!("server stopped with an error: {e}")),
                }
                Some(Tab::Hide)
            }
            ServerMsg::Sync(v) => {
                self.requests.sync(v);
                None
            }
            ServerMsg::Job(ev) => {
                self.requests.apply(ev);
                None
            }
        }
    }

    /// Slow tick: live request timers while a server job is open.
    pub fn tick(&mut self) -> bool {
        self.server.is_some() && self.requests.rows.iter().any(|r| r.ended.is_none())
    }

    /// Read the system clipboard on a thread; the text arrives as [`Msg::Clipboard`].
    pub fn request_clipboard(&self) {
        let w = self.waker.clone();
        std::thread::Builder::new()
            .name("sumi-clipboard".into())
            .spawn(move || w.send(Msg::Clipboard(read_clipboard())))
            .expect("spawn clipboard thread");
    }

    pub fn shutdown(&mut self) {
        if let Some(d) = &self.dl {
            d.cancel();
        }
        if let Some(c) = &self.local_cancel {
            c.store(true, Ordering::Relaxed);
        }
        srv::shutdown(self.server.take());
        // joins the worker after the current page
        drop(self.engine.take());
    }
}

/// Clipboard text through the platform tool (no extra crate; stdio never reaches the TUI).
fn read_clipboard() -> Option<String> {
    #[cfg(windows)]
    let cands: &[(&str, &[&str])] = &[(
        "powershell",
        &[
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-Clipboard -Raw",
        ],
    )];
    #[cfg(target_os = "macos")]
    let cands: &[(&str, &[&str])] = &[("pbpaste", &[])];
    #[cfg(all(unix, not(target_os = "macos")))]
    let cands: &[(&str, &[&str])] = &[
        ("wl-paste", &["--no-newline"]),
        ("xclip", &["-selection", "clipboard", "-o"]),
        ("xsel", &["--clipboard", "--output"]),
    ];
    cands.iter().find_map(|(cmd, args)| {
        Command::new(cmd)
            .args(*args)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
    })
}

/// GPU names via nvidia-smi (empty when unavailable).
fn detect_gpus() -> Vec<String> {
    Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(|l| {
                    // "0, NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12227 MiB" -> "#0 RTX 5070 Ti Laptop GPU · 12 GB"
                    let p: Vec<&str> = l.split(',').map(str::trim).collect();
                    match p.as_slice() {
                        [i, name, mem] => {
                            let gb = mem
                                .trim_end_matches(" MiB")
                                .parse::<f64>()
                                .map_or(String::new(), |m| format!(" · {:.0} GB", m / 1024.0));
                            format!(
                                "#{i} {}{gb}",
                                name.trim_start_matches("NVIDIA ")
                                    .trim_start_matches("GeForce ")
                            )
                        }
                        _ => l.trim().to_string(),
                    }
                })
                .filter(|l| !l.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

pub fn open_path(p: &std::path::Path) {
    let _ = std::fs::create_dir_all(p);
    #[cfg(windows)]
    let prog = "explorer";
    #[cfg(target_os = "macos")]
    let prog = "open";
    #[cfg(all(unix, not(target_os = "macos")))]
    let prog = "xdg-open";
    let _ = Command::new(prog)
        .arg(p)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

#[cfg(test)]
mod log_tests {
    use super::*;

    /// Model downloads reach the log (and so the Logs tab): one line per file.
    #[test]
    fn download_files_are_logged() {
        use tracing_subscriber::prelude::*;
        let ring = sumi_log::Ring::new(16);
        let sub = tracing_subscriber::registry().with(sumi_log::RingLayer::new(ring.clone()));
        tracing::subscriber::with_default(sub, || {
            log_download(&DlEvent::File {
                key: "ocr-x".into(),
                path: "model.onnx".into(),
                index: 0,
                count: 2,
                size: 2_500_000,
            });
            log_download(&DlEvent::Bytes {
                key: "ocr-x".into(),
                done: 1,
                total: 2,
            });
        });
        let r = ring.since(0, 16);
        assert_eq!(r.len(), 1, "byte progress stays out of the log");
        assert_eq!(r[0].target, "sumi::download");
        assert_eq!(r[0].message, "file 1/2");
        assert_eq!(r[0].field("model"), Some("ocr-x"));
        assert_eq!(r[0].field("size"), Some("2.5 MB"));
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    fn model(id: &str) -> Model {
        sumi_engine::catalog::Catalog::embedded()
            .get(id)
            .cloned()
            .expect("catalogue id")
    }

    fn item(id: &str) -> DlItem {
        DlItem::Model(Box::new(model(id)))
    }

    #[test]
    fn push_skips_running_and_queued_ids() {
        let mut d = Download::idle_queue(vec![item("inpaint-nano")]);
        d.current = "translate".into();
        let n = d.push(vec![
            item("inpaint-nano"),
            item("translate"),
            item("lglayout"),
            DlItem::Ort,
        ]);
        assert_eq!(n, 2);
        assert_eq!(d.queued(), ["inpaint-nano", "lglayout", "onnxruntime"]);
    }

    #[test]
    fn cancel_one_removes_queued_or_flags_the_current() {
        let mut d = Download::idle_queue(vec![item("inpaint-nano"), item("lglayout")]);
        d.current = "translate".into();
        assert!(d.cancel_one("lglayout"));
        assert_eq!(d.queued(), ["inpaint-nano"]);
        // the current item gets its own flag; the queue and the whole-queue flag stay
        assert!(d.cancel_one("translate"));
        assert!(d.cancel_item.lock().unwrap().load(Ordering::Relaxed));
        assert!(!d.cancel_all.load(Ordering::Relaxed));
        assert_eq!(d.queued(), ["inpaint-nano"]);
        assert!(!d.cancel_one("not-there"));
        d.cancel();
        assert!(d.queued().is_empty() && d.cancel_all.load(Ordering::Relaxed));
    }

    fn state() -> State {
        let (w, _rx) = super::super::shell::channel_pair();
        State::new(
            PipelineOptions::default(),
            DevicePref::Cpu,
            None,
            Vec::new(),
            w,
        )
    }

    #[test]
    fn rows_show_queue_state_and_deletes_are_guarded() {
        let mut st = state();
        let mut d = Download::idle_queue(vec![item("lglayout")]);
        d.current = "inpaint-nano".into();
        d.done = 50;
        d.total = 200;
        d.failed.push(("translate".into(), "HTTP 404".into()));
        st.dl = Some(d);
        assert_eq!(st.dl_state("inpaint-nano"), DlState::Running(25));
        assert_eq!(st.dl_state("lglayout"), DlState::Queued(1));
        assert_eq!(st.dl_state("translate"), DlState::Failed("HTTP 404".into()));
        assert_eq!(st.dl_state("ocr-hayai"), DlState::Idle);
        assert!(st.delete_block("lglayout").is_some());
        assert!(st.delete_block("inpaint-nano").is_some());
        assert_eq!(st.delete_block("ocr-hayai"), None);
    }

    #[test]
    fn delete_removes_only_catalogued_files() {
        let root = std::env::temp_dir().join(format!("sumi-del-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let m = model("inpaint-nano");
        let dir = m.path(&root);
        std::fs::create_dir_all(&dir).unwrap();
        for f in &m.files {
            let p = dir.join(&f.path);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"1234").unwrap();
        }
        let freed = models::delete_model(&m, &root).unwrap();
        assert_eq!(freed, 4 * m.files.len() as u64);
        assert!(!dir.exists(), "empty model folder removed");
        // a user file in the folder survives, and so does the folder
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(&m.files[0].path), b"x").unwrap();
        std::fs::write(dir.join("notes.txt"), b"mine").unwrap();
        models::delete_model(&m, &root).unwrap();
        assert!(dir.join("notes.txt").is_file());
        assert!(!dir.join(&m.files[0].path).exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
