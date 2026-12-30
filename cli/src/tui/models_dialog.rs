//! Models dialog: status of every model for the current settings, downloads with progress,
//! the models folder (persisted to sumi.toml) and ONNX Runtime / CUDA status.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Gauge, Paragraph};

use sumi::models::{self, DlEvent, Need};
use sumi_engine::catalog::Model;

use super::app::{App, Hit};
use super::theme as t;
use super::ui::button;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MHit {
    Open,
    Close,
    Row(usize),
    Get(usize),
    GetAll,
    Cancel,
    PickDir,
    DefaultDir,
    OpenDir,
    Rescan,
}

enum Msg {
    Ev(DlEvent),
    Failed(String, String),
    Finished,
}

pub struct Download {
    rx: Receiver<Msg>,
    cancel: Arc<AtomicBool>,
    pub current: String,
    pub file: String,
    pub done: u64,
    pub total: u64,
    failed: Vec<String>,
}

impl Download {
    fn spawn(list: Vec<Model>) -> Self {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        let dir = sumi::config::models_dir();
        std::thread::Builder::new()
            .name("sumi-download".into())
            .spawn(move || {
                for m in list {
                    if c.load(Ordering::Relaxed) {
                        break;
                    }
                    let txe = tx.clone();
                    if let Err(e) = models::fetch_model(&m, &dir, &c, &mut |ev| {
                        let _ = txe.send(Msg::Ev(ev));
                    }) {
                        let _ = tx.send(Msg::Failed(m.id.clone(), format!("{e:#}")));
                    }
                }
                let _ = tx.send(Msg::Finished);
            })
            .expect("spawn download thread");
        Self {
            rx,
            cancel,
            current: String::new(),
            file: String::new(),
            done: 0,
            total: 0,
            failed: Vec::new(),
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Keep the end of a long path / text: `…tail`.
pub fn tail(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max || max < 2 {
        return s.to_string();
    }
    let t: String = s.chars().skip(n + 1 - max).collect();
    format!("…{t}")
}

impl App {
    pub fn refresh_models(&mut self) {
        self.models = models::status(&self.opts);
        self.ort = sumi_runtime::runtime::ort_dll_path();
        self.cuda = sumi_runtime::runtime::cuda_runtime_present();
    }

    /// Why translation can't start right now (missing runtime / needed models), if anything.
    pub fn blocker(&self) -> Option<String> {
        if self.ort.is_none() {
            return Some("ONNX Runtime missing · press m".into());
        }
        let miss: Vec<&str> = self
            .models
            .iter()
            .filter(|m| m.need == Need::Required && !m.present)
            .map(|m| m.model.id.as_str())
            .collect();
        (!miss.is_empty()).then(|| format!("{} required model(s) missing · press m", miss.len()))
    }

    pub fn open_models(&mut self) {
        self.refresh_models();
        self.models_open = true;
    }

    /// Download these models (re-exports without a URL are reported, not fetched).
    pub fn download(&mut self, list: Vec<Model>) {
        if self.dl.is_some() || self.running() {
            return;
        }
        let (get, skip): (Vec<Model>, Vec<Model>) =
            list.into_iter().partition(|m| !m.urls.is_empty());
        if let Some(m) = skip.first() {
            self.status = format!("{}: {}", m.id, models::export_hint(m));
        }
        if get.is_empty() {
            return;
        }
        let ids: Vec<&str> = get.iter().map(|m| m.id.as_str()).collect();
        self.status = format!("downloading {}…", ids.join(", "));
        self.dl = Some(Download::spawn(get));
    }

    fn set_models_dir(&mut self, d: Option<PathBuf>) {
        self.status = match sumi::config::save_models_dir(d.as_deref()) {
            Ok(p) => format!(
                "models folder: {} (saved to {})",
                sumi::config::models_dir().display(),
                p.display()
            ),
            Err(e) => format!("could not save models folder: {e:#}"),
        };
    }

    pub fn models_click(&mut self, m: MHit) {
        let idle = self.dl.is_none() && !self.running();
        match m {
            MHit::Open => self.open_models(),
            MHit::Close => self.models_open = false,
            MHit::Row(i) => self.models_sel = i,
            MHit::Get(i) => {
                self.models_sel = i;
                if let Some(k) = self
                    .models
                    .get(i)
                    .filter(|m| !m.present)
                    .map(|m| m.model.clone())
                {
                    self.download(vec![k]);
                }
            }
            MHit::GetAll => {
                let keys: Vec<Model> = self
                    .models
                    .iter()
                    .filter(|m| !m.present && m.need != Need::Unused)
                    .map(|m| m.model.clone())
                    .collect();
                self.download(keys);
            }
            MHit::Cancel => {
                if let Some(d) = &self.dl {
                    d.cancel();
                    self.status = "cancelling download…".into();
                }
            }
            MHit::PickDir if idle => {
                if let Some(d) = rfd::FileDialog::new()
                    .set_title("sumi — models folder")
                    .pick_folder()
                {
                    self.set_models_dir(Some(d));
                }
            }
            MHit::DefaultDir if idle => self.set_models_dir(None),
            MHit::OpenDir => super::app::open_path(&sumi::config::models_dir()),
            MHit::Rescan => self.status = "models rescanned".into(),
            _ => {}
        }
        self.refresh_models();
    }

    pub fn models_key(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        match k.code {
            KeyCode::Char('c') if ctrl => self.quit = true,
            KeyCode::Esc | KeyCode::Char('m') | KeyCode::Char('q') => self.models_open = false,
            KeyCode::Char('a') => self.models_click(MHit::GetAll),
            KeyCode::Char('M') => self.open_select(),
            KeyCode::Char('r') => self.models_click(MHit::Rescan),
            KeyCode::Char('p') => self.models_click(MHit::PickDir),
            KeyCode::Char('x') => self.models_click(MHit::Cancel),
            KeyCode::Enter => self.models_click(MHit::Get(self.models_sel)),
            KeyCode::Up => self.models_sel = self.models_sel.saturating_sub(1),
            KeyCode::Down => {
                self.models_sel = (self.models_sel + 1).min(self.models.len().saturating_sub(1))
            }
            _ => {}
        }
    }

    /// Drain download progress; call once per frame.
    pub fn tick_download(&mut self) {
        let Some(d) = &mut self.dl else { return };
        let mut finished = false;
        let msgs: Vec<Msg> = d.rx.try_iter().collect();
        for m in msgs {
            match m {
                Msg::Ev(DlEvent::File {
                    key,
                    path,
                    index,
                    count,
                    ..
                }) => {
                    d.current = key;
                    d.file = format!("{path} ({}/{count})", index + 1);
                }
                Msg::Ev(DlEvent::Bytes { done, total, .. }) => {
                    d.done = done;
                    d.total = total;
                }
                Msg::Ev(DlEvent::Done { .. }) => {}
                Msg::Failed(key, e) => d.failed.push(format!("{key}: {e}")),
                Msg::Finished => finished = true,
            }
        }
        if finished {
            let failed = std::mem::take(&mut d.failed);
            let cancelled = d.cancel.load(Ordering::Relaxed);
            self.dl = None;
            self.refresh_models();
            self.status = if cancelled {
                "download cancelled".into()
            } else if !failed.is_empty() {
                format!("download failed: {}", failed.join("; "))
            } else {
                self.blocker().unwrap_or_else(|| "models ready ✓".into())
            };
        }
    }
}

pub fn draw(f: &mut Frame, app: &mut App, area: Rect) {
    let w = area.width.saturating_sub(6).min(112);
    let h = (app.models.len() as u16 + 17).min(area.height.saturating_sub(2));
    let r = Rect::new(
        area.x + (area.width - w) / 2,
        area.y + area.height.saturating_sub(h) / 2,
        w,
        h,
    );
    f.render_widget(Clear, r);
    let blk = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(t::border(true))
        .title(Line::from(vec![
            Span::styled(" ", t::muted()),
            Span::styled("Models", t::title()),
            Span::raw(" "),
        ]))
        .style(t::panel());
    let inner = blk.inner(r);
    f.render_widget(blk, r);
    let (x0, iw) = (inner.x + 1, inner.width.saturating_sub(2));
    let idle = app.dl.is_none() && !app.running();
    let mut y = inner.y;

    // folder
    let dir = sumi::config::models_dir().display().to_string();
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled("Folder  ", t::muted()),
            Span::styled(tail(&dir, iw.saturating_sub(8) as usize), t::title()),
        ])),
        Rect::new(x0, y, iw, 1),
    );
    y += 1;
    let mut x = x0 + 8;
    x += button(
        f,
        app,
        (x, y),
        "Change…  p",
        Hit::Models(MHit::PickDir),
        idle,
        false,
    ) + 1;
    x += button(
        f,
        app,
        (x, y),
        "Default",
        Hit::Models(MHit::DefaultDir),
        idle,
        false,
    ) + 1;
    x += button(
        f,
        app,
        (x, y),
        "Open ↗",
        Hit::Models(MHit::OpenDir),
        true,
        false,
    ) + 1;
    button(
        f,
        app,
        (x, y),
        "Rescan  r",
        Hit::Models(MHit::Rescan),
        true,
        false,
    );
    y += 2;

    // one row per model
    let rows = app.models.clone();
    for (i, m) in rows.iter().enumerate() {
        if y + 8 >= inner.bottom() {
            break;
        }
        let row = Rect::new(x0, y, iw, 1);
        if app.models_sel == i || app.hover == Some(Hit::Models(MHit::Row(i))) {
            f.render_widget(
                Paragraph::new("").style(Style::default().bg(t::faint_c())),
                row,
            );
        }
        let unused = m.need == Need::Unused;
        let (icon, ist) = match (m.present, m.need) {
            (true, _) => ("✓", Style::default().fg(t::ok())),
            (false, Need::Required) => ("✕", t::accent()),
            (false, Need::Optional) => ("○", Style::default().fg(t::warn())),
            (false, Need::Unused) => ("·", t::faint()),
        };
        let tag = match m.need {
            Need::Required => t::title(),
            Need::Optional => Style::default().fg(t::warn()),
            Need::Unused => t::faint(),
        };
        let line = Line::from(vec![
            Span::styled(format!(" {icon} "), ist),
            Span::styled(
                format!("{:<20}", m.model.id),
                if unused { t::muted() } else { t::title() },
            ),
            Span::styled(format!("{:<9}", m.need.label()), tag),
            Span::styled(
                format!("{:>8}  ", format!("~{} MB", m.model.size_mb)),
                t::muted(),
            ),
            Span::styled(
                m.model.description.clone(),
                if unused {
                    t::faint()
                } else {
                    Style::default().fg(t::text())
                },
            ),
        ]);
        f.render_widget(
            Paragraph::new(line),
            Rect::new(x0, y, iw.saturating_sub(9), 1),
        );
        app.hits.push((row, Hit::Models(MHit::Row(i))));
        if !m.present {
            button(
                f,
                app,
                (x0 + iw.saturating_sub(8), y),
                "⇩ Get",
                Hit::Models(MHit::Get(i)),
                idle,
                m.need == Need::Required,
            );
        }
        y += 1;
    }

    // details of the selected model
    y += 1;
    if let Some(m) = rows.get(app.models_sel) {
        let details = [
            ("needed", format!("{} ({})", m.need.label(), m.why)),
            (
                "source",
                m.model
                    .urls
                    .first()
                    .cloned()
                    .unwrap_or_else(|| models::export_hint(&m.model)),
            ),
            (
                "files",
                format!(
                    "{}  →  {}",
                    m.model
                        .files
                        .iter()
                        .map(|f| f.path.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                    m.dir.display()
                ),
            ),
        ];
        for (k, v) in details {
            if y >= inner.bottom().saturating_sub(4) {
                break;
            }
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(format!("{k:<8}"), t::muted()),
                    Span::styled(
                        tail(&v, iw.saturating_sub(8) as usize),
                        Style::default().fg(t::secondary()),
                    ),
                ])),
                Rect::new(x0, y, iw, 1),
            );
            y += 1;
        }
    }

    // runtime
    y += 1;
    if y + 2 < inner.bottom() {
        let ort = match &app.ort {
            Some(p) => Line::from(vec![
                Span::styled("runtime ", t::muted()),
                Span::styled("✓ ONNX Runtime  ", Style::default().fg(t::ok())),
                Span::styled(
                    tail(&p.display().to_string(), iw.saturating_sub(26) as usize),
                    t::faint(),
                ),
            ]),
            None => Line::from(vec![
                Span::styled("runtime ", t::muted()),
                Span::styled(
                    "✕ ONNX Runtime not found: put onnxruntime.dll next to sumi.exe or in runtime/ort/",
                    t::accent(),
                ),
            ]),
        };
        f.render_widget(Paragraph::new(ort), Rect::new(x0, y, iw, 1));
        let cuda = if app.cuda {
            Span::styled(
                "✓ CUDA + cuDNN found: GPU stages enabled",
                Style::default().fg(t::ok()),
            )
        } else {
            Span::styled(
                "○ CUDA/cuDNN not found: running on CPU (slow: ~16 s/page) · see README → GPU",
                Style::default().fg(t::warn()),
            )
        };
        f.render_widget(
            Paragraph::new(Line::from(vec![Span::styled("gpu     ", t::muted()), cuda])),
            Rect::new(x0, y + 1, iw, 1),
        );
    }

    // progress + actions
    let by = inner.bottom().saturating_sub(1);
    if let Some(d) = &app.dl {
        let ratio = if d.total > 0 {
            (d.done as f64 / d.total as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        f.render_widget(
            Gauge::default()
                .ratio(ratio)
                .label(format!(
                    "{} · {} · {} / {}",
                    d.current,
                    d.file,
                    models::human(d.done),
                    models::human(d.total)
                ))
                .gauge_style(Style::default().fg(t::accent_c()).bg(t::faint_c())),
            Rect::new(x0, by.saturating_sub(1), iw, 1),
        );
    }
    let (n_miss, mb) = app
        .models
        .iter()
        .filter(|m| !m.present && m.need != Need::Unused)
        .fold((0usize, 0u32), |a, m| (a.0 + 1, a.1 + m.model.size_mb));
    let mut x = x0;
    if app.dl.is_some() {
        x += button(
            f,
            app,
            (x, by),
            "■ Cancel download  x",
            Hit::Models(MHit::Cancel),
            true,
            true,
        ) + 2;
    } else {
        let label = if n_miss == 0 {
            "✓ Everything needed is installed".to_string()
        } else {
            format!("⇩ Download missing ({n_miss} · ~{mb} MB)  a")
        };
        x += button(
            f,
            app,
            (x, by),
            &label,
            Hit::Models(MHit::GetAll),
            idle && n_miss > 0,
            true,
        ) + 2;
    }
    button(
        f,
        app,
        (x, by),
        "Close  Esc",
        Hit::Models(MHit::Close),
        true,
        false,
    );
}
