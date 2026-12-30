//! TUI state, hit-testing and input handling.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use crossterm::event::{
    Event as CEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
    MouseEventKind,
};
use ratatui::layout::{Position, Rect};

use sumi::config::Config;
use sumi::engine::{PipelineOptions, default_out_dir};
use sumi_runtime::runtime::DevicePref;

use super::inputs::{InputSet, parse_dropped};
use super::models_dialog::{Download, MHit};
use super::select_dialog::{SHit, Select};
use super::worker::{Event, Job};

/// Clickable things, registered by the renderer each frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Hit {
    DropZone,
    TreeRow(usize),
    RemoveRoot(usize),
    PickFiles,
    PickFolder,
    ClearInputs,
    PickOutput,
    OpenOutput,
    Device(usize),
    Backend(usize),
    Toggle(Opt),
    Start,
    Cancel,
    Serve,
    Quit,
    Models(MHit),
    Select(SHit),
    Lang(usize),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Opt {
    Sfx,
    Uppercase,
    Debug,
    Meta,
}

pub const DEVICES: &[&str] = &["auto", "cuda", "cpu"];
pub const BACKENDS: &[&str] = &["local", "openai"];
pub const LANGS: &[&str] = &["auto", "ja", "zh"];

#[derive(Debug, Clone, Default)]
pub struct PageState {
    pub name: String,
    pub stage: Option<&'static str>,
    pub done: Option<f64>,
    pub blocks: usize,
    pub error: Option<String>,
}

pub struct App {
    pub inputs: InputSet,
    pub out_dir: PathBuf,
    pub device: usize,
    pub backend: usize,
    pub opts: PipelineOptions,
    pub gpus: Vec<String>,
    pub hits: Vec<(Rect, Hit)>,
    pub hover: Option<Hit>,
    pub tree_scroll: usize,
    pub job: Option<Job>,
    pub pages: Vec<PageState>,
    pub status: String,
    pub loaded: Option<String>,
    pub started: Option<Instant>,
    pub finished: bool,
    pub server: Option<(Child, String)>,
    pub serve_port: u16,
    pub quit: bool,
    pub models: Vec<sumi::models::ModelStatus>,
    pub ort: Option<PathBuf>,
    pub cuda: bool,
    pub models_open: bool,
    pub models_sel: usize,
    pub dl: Option<Download>,
    /// model selection screen (open when Some)
    pub select: Option<Select>,
}

impl App {
    pub fn new(
        cfg: &Config,
        opts: PipelineOptions,
        pref: DevicePref,
        out: Option<PathBuf>,
        inputs: Vec<PathBuf>,
    ) -> Self {
        let mut set = InputSet::default();
        set.add(inputs);
        let mut app = Self {
            inputs: set,
            out_dir: out.unwrap_or_else(default_out_dir),
            device: DEVICES
                .iter()
                .position(|d| *d == pref.as_str())
                .unwrap_or(0),
            backend: BACKENDS
                .iter()
                .position(|b| *b == opts.backend)
                .unwrap_or(0),
            opts,
            gpus: detect_gpus(),
            hits: Vec::new(),
            hover: None,
            tree_scroll: 0,
            job: None,
            pages: Vec::new(),
            status: if cfg.translate.backend == "openai" {
                "translator: OpenAI-compatible endpoint".into()
            } else {
                "ready — drop pages to begin".into()
            },
            loaded: None,
            started: None,
            finished: false,
            server: None,
            serve_port: sumi_server::DEFAULT_PORT,
            quit: false,
            models: Vec::new(),
            ort: None,
            cuda: false,
            models_open: false,
            models_sel: 0,
            dl: None,
            select: None,
        };
        app.refresh_models();
        if let Some(b) = app.blocker() {
            app.status = b;
            app.models_open = true;
        }
        app
    }

    pub fn running(&self) -> bool {
        // the Finished/Fatal event is authoritative; the thread may still be unwinding
        self.job.as_ref().is_some_and(|j| j.is_running()) && !self.finished
    }

    pub fn can_start(&self) -> bool {
        !self.running() && !self.inputs.is_empty() && self.dl.is_none() && self.blocker().is_none()
    }

    pub fn hit_at(&self, x: u16, y: u16) -> Option<Hit> {
        // last registered wins (buttons drawn over panes)
        self.hits
            .iter()
            .rev()
            .find(|(r, _)| r.contains(Position { x, y }))
            .map(|(_, h)| *h)
    }

    // ---------------------------------------------------------------- events

    pub fn on_event(&mut self, ev: CEvent) {
        match ev {
            CEvent::Key(k) if k.kind != KeyEventKind::Release => {
                if self.select.is_some() {
                    self.select_key(k)
                } else if self.models_open {
                    self.models_key(k)
                } else {
                    self.on_key(k)
                }
            }
            CEvent::Mouse(m) => self.on_mouse(m),
            CEvent::Paste(text) => self.add_inputs(parse_dropped(&text)),
            _ => {}
        }
    }

    fn on_key(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        match k.code {
            // terminals report Ctrl+Enter as Enter+CONTROL, or as Ctrl+J (LF) on some hosts
            KeyCode::Enter if ctrl => self.start(),
            KeyCode::Char('j') if ctrl => self.start(),
            KeyCode::Char('c') if ctrl => self.quit = true,
            KeyCode::Char('q') | KeyCode::Esc if !self.running() => self.quit = true,
            KeyCode::Esc => self.cancel(),
            KeyCode::Char('o') => self.pick_files(),
            KeyCode::Char('f') => self.pick_folder(),
            KeyCode::Char('d') => self.pick_output(),
            KeyCode::Char('s') => self.toggle_server(),
            KeyCode::Char('x') if !self.running() => self.inputs.clear(),
            KeyCode::Char('t') => {
                self.status = format!(
                    "theme: {}  (set [ui] theme in sumi.toml to keep it)",
                    super::theme::cycle()
                )
            }
            KeyCode::Char('m') => self.open_models(),
            KeyCode::Char('M') => self.open_select(),
            KeyCode::Up => self.tree_scroll = self.tree_scroll.saturating_sub(1),
            KeyCode::Down => self.tree_scroll += 1,
            _ => {}
        }
    }

    fn on_mouse(&mut self, m: MouseEvent) {
        match m.kind {
            MouseEventKind::Moved => self.hover = self.hit_at(m.column, m.row),
            MouseEventKind::ScrollUp => self.tree_scroll = self.tree_scroll.saturating_sub(2),
            MouseEventKind::ScrollDown => self.tree_scroll += 2,
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some(h) = self.hit_at(m.column, m.row) {
                    self.click(h);
                }
            }
            _ => {}
        }
    }

    fn click(&mut self, h: Hit) {
        let busy = self.running();
        match h {
            Hit::DropZone | Hit::PickFiles if !busy => self.pick_files(),
            Hit::PickFolder if !busy => self.pick_folder(),
            Hit::ClearInputs if !busy => self.inputs.clear(),
            Hit::TreeRow(root) => self.inputs.toggle(root),
            Hit::RemoveRoot(root) if !busy => self.inputs.remove_root(root),
            Hit::PickOutput if !busy => self.pick_output(),
            Hit::OpenOutput => open_path(&self.out_dir),
            Hit::Device(i) if !busy => self.device = i,
            Hit::Backend(i) if !busy => {
                self.backend = i;
                self.opts.backend = BACKENDS[i].into();
            }
            Hit::Toggle(o) if !busy => {
                let v = match o {
                    Opt::Sfx => &mut self.opts.sfx,
                    Opt::Uppercase => &mut self.opts.uppercase,
                    Opt::Debug => &mut self.opts.debug,
                    Opt::Meta => &mut self.opts.meta,
                };
                *v = !*v;
            }
            Hit::Models(m) => self.models_click(m),
            Hit::Select(s) => self.select_click(s),
            Hit::Lang(i) if !busy => self.opts.lang = LANGS[i].to_string(),
            Hit::Start => self.start(),
            Hit::Cancel => self.cancel(),
            Hit::Serve => self.toggle_server(),
            Hit::Quit => self.quit = true,
            _ => {}
        }
    }

    // ---------------------------------------------------------------- actions

    fn add_inputs(&mut self, paths: Vec<PathBuf>) {
        if self.running() || paths.is_empty() {
            return;
        }
        let n = self.inputs.add(paths);
        self.status = if n == 0 {
            "no new images found in drop".into()
        } else {
            format!("+{n} page(s)")
        };
    }

    fn pick_files(&mut self) {
        if let Some(v) = rfd::FileDialog::new()
            .set_title("sumi — pick manga pages")
            .add_filter("images", super::inputs::IMAGE_EXTS)
            .pick_files()
        {
            self.add_inputs(v);
        }
    }

    fn pick_folder(&mut self) {
        if let Some(v) = rfd::FileDialog::new()
            .set_title("sumi — pick a chapter folder")
            .pick_folders()
        {
            self.add_inputs(v);
        }
    }

    fn pick_output(&mut self) {
        if let Some(d) = rfd::FileDialog::new()
            .set_title("sumi — output folder")
            .set_directory(&self.out_dir)
            .pick_folder()
        {
            self.out_dir = d;
        }
    }

    pub fn start(&mut self) {
        if !self.running()
            && let Some(b) = self.blocker()
        {
            self.status = b;
            self.open_models();
            return;
        }
        if !self.can_start() {
            return;
        }
        let pages = self.inputs.pages();
        self.pages = pages
            .iter()
            .map(|p| PageState {
                name: p
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                ..Default::default()
            })
            .collect();
        let pref: DevicePref = DEVICES[self.device].parse().unwrap_or(DevicePref::Auto);
        self.loaded = None;
        self.finished = false;
        self.started = Some(Instant::now());
        self.status = "loading models…".into();
        self.job = Some(Job::spawn(
            pages,
            self.out_dir.clone(),
            self.opts.clone(),
            pref,
        ));
    }

    fn cancel(&mut self) {
        if let Some(j) = &self.job {
            j.cancel();
            self.status = "cancelling after current page…".into();
        }
    }

    fn toggle_server(&mut self) {
        if let Some((mut child, _)) = self.server.take() {
            let _ = child.kill();
            let _ = child.wait();
            self.status = "server stopped".into();
            return;
        }
        let Ok(exe) = std::env::current_exe() else {
            return;
        };
        let mut cmd = Command::new(exe);
        // protocol v1 server (D35); casing and SFX are per-job options in the protocol
        cmd.args([
            "serve",
            "--port",
            &self.serve_port.to_string(),
            "--backend",
            BACKENDS[self.backend],
            "--source-lang",
            self.opts.lang.as_str(),
        ]);
        if DEVICES[self.device] == "cpu" {
            cmd.arg("--no-gpu");
        }
        match cmd
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => {
                let url = format!("http://127.0.0.1:{}", self.serve_port);
                self.status = format!("server starting on {url}");
                self.server = Some((c, url));
            }
            Err(e) => self.status = format!("failed to start server: {e}"),
        }
    }

    /// Drain worker events and reap the server process; call once per frame.
    pub fn tick(&mut self) {
        self.tick_download();
        self.tick_select();
        if let Some((child, _)) = &mut self.server
            && let Ok(Some(st)) = child.try_wait()
        {
            self.status = format!("server exited ({st})");
            self.server = None;
        }
        let Some(job) = &self.job else { return };
        let events: Vec<Event> = job.rx.try_iter().collect();
        for ev in events {
            match ev {
                Event::Loading => self.status = "loading models…".into(),
                Event::Loaded { secs, devices } => {
                    self.status = format!("models loaded in {secs:.1}s");
                    self.loaded = Some(devices);
                }
                Event::PageStart { index, .. } => {
                    if let Some(p) = self.pages.get_mut(index) {
                        p.stage = Some("start");
                    }
                }
                Event::Stage { index, stage, .. } => {
                    if let Some(p) = self.pages.get_mut(index) {
                        p.stage = Some(stage);
                    }
                }
                Event::PageDone {
                    index,
                    secs,
                    blocks,
                    ..
                } => {
                    if let Some(p) = self.pages.get_mut(index) {
                        p.done = Some(secs);
                        p.blocks = blocks;
                    }
                }
                Event::PageFailed { index, error } => {
                    if let Some(p) = self.pages.get_mut(index) {
                        p.error = Some(error);
                    }
                }
                Event::Finished {
                    ok,
                    failed,
                    secs,
                    cancelled,
                } => {
                    self.finished = true;
                    self.status = format!(
                        "{} {ok} ok, {failed} failed in {secs:.1}s",
                        if cancelled {
                            "cancelled —"
                        } else {
                            "done —"
                        }
                    );
                }
                Event::Fatal(e) => {
                    self.finished = true;
                    self.status = format!("error: {e}");
                }
            }
        }
    }

    pub fn shutdown(&mut self) {
        if let Some(d) = &self.dl {
            d.cancel();
        }
        if let Some((mut c, _)) = self.server.take() {
            let _ = c.kill();
        }
        if let Some(j) = &self.job {
            j.cancel();
        }
    }
}

/// GPU names via nvidia-smi (empty when unavailable).
fn detect_gpus() -> Vec<String> {
    Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader",
        ])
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
    let _ = Command::new("explorer")
        .arg(p)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    #[cfg(target_os = "macos")]
    let _ = Command::new("open")
        .arg(p)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = Command::new("xdg-open")
        .arg(p)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}
