//! Models overlay (`m`): status of every model for the current settings, downloads with
//! progress, the models folder (persisted to sumi.toml) and ONNX Runtime / CUDA status.
//! Content scrolls; the action bar stays pinned at the bottom.

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Gauge;

use sumi::models::{self, Need};

use super::super::commands::{Cmd, Scope, labeled};
use super::super::shell::{Effect, Layer, centered, overlay_box};
use super::super::state::{Pick, State, open_path};
use super::super::theme as t;
use super::super::widgets::{Btn, Flow, Scroll, Ui, line, row_bg, scrollbar, tail};
use super::select::Select;

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    PickDir,
    DefaultDir,
    OpenDir,
    Rescan,
    Row(usize),
    Get(usize),
    GetAll,
    Cancel,
    Close,
    Body,
}

pub struct Models {
    sel: usize,
    scroll: Scroll,
    ui: Ui<A>,
    area: Rect,
}

impl Models {
    pub fn open(st: &mut State) -> Self {
        st.refresh_models();
        Self {
            sel: 0,
            scroll: Scroll::default(),
            ui: Ui::default(),
            area: Rect::default(),
        }
    }

    fn idle(st: &State) -> bool {
        st.dl.is_none() && !st.running() && !st.picking
    }

    fn act(&mut self, a: A, st: &mut State) -> Option<Effect> {
        let idle = Self::idle(st);
        match a {
            A::PickDir if idle => st.pick(Pick::ModelsDir),
            A::DefaultDir if idle => st.set_models_dir(None),
            A::OpenDir => open_path(&sumi::config::models_dir()),
            A::Rescan => {
                st.refresh_models();
                st.status = "models rescanned".into();
            }
            A::Row(i) => self.sel = i,
            A::Get(i) => {
                self.sel = i;
                if let Some(m) = st
                    .models
                    .get(i)
                    .filter(|m| !m.present)
                    .map(|m| m.model.clone())
                {
                    st.download(vec![m]);
                }
            }
            A::GetAll => {
                let list = st.missing(false);
                st.download(list);
            }
            A::Cancel => st.cancel_download(),
            A::Close => return Some(Effect::Close),
            _ => return None,
        }
        Some(Effect::Redraw)
    }
}

impl Layer for Models {
    fn scope(&self) -> Scope {
        Scope::Models
    }

    fn bounds(&self) -> Option<Rect> {
        Some(self.area)
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, st: &State) {
        self.area = centered(area, 112, st.models.len() as u16 + 17);
        let inner = overlay_box(
            f,
            self.area,
            "Models",
            "Esc close · Tab move · wheel scroll",
        );
        self.ui.begin();
        let x0 = inner.x + 1;
        let iw = inner.width.saturating_sub(2);
        let idle = Self::idle(st);
        // pinned bottom: download gauge + actions
        let by = inner.bottom().saturating_sub(1);
        let body = Rect::new(
            x0,
            inner.y,
            iw,
            inner
                .height
                .saturating_sub(if st.dl.is_some() { 3 } else { 2 }),
        );
        self.ui.scroll_region(body, A::Body);
        if let Some(vy) = self.ui.focused_vy() {
            self.scroll.reveal(vy, 1);
        }
        let mut scroll = self.scroll;
        let mut fl = Flow::new(
            Rect::new(body.x, body.y, body.width.saturating_sub(1), body.height),
            &mut scroll,
        );
        let w = fl.area.width;

        // folder
        let dir = sumi::config::models_dir().display().to_string();
        if let Some(r) = fl.next(1) {
            line(
                f,
                r,
                Line::from(vec![
                    Span::styled("Folder  ", t::muted()),
                    Span::styled(tail(&dir, w.saturating_sub(8) as usize), t::title()),
                ]),
            );
        }
        let vy = fl.vy();
        let btns = [
            (
                labeled("Change…", Scope::Models, Cmd::ModelsDir),
                A::PickDir,
                idle,
            ),
            ("Default".to_string(), A::DefaultDir, idle),
            ("Open ↗".to_string(), A::OpenDir, true),
            (
                labeled("Rescan", Scope::Models, Cmd::Rescan),
                A::Rescan,
                true,
            ),
        ];
        match fl.next(1) {
            Some(r) => {
                let mut x = r.x + 8;
                for (l, a, en) in &btns {
                    x += Btn::new(l, *a)
                        .enabled(*en)
                        .vy(vy)
                        .draw(f, &mut self.ui, x, r.y)
                        + 1;
                }
            }
            None => {
                for (l, a, en) in &btns {
                    Btn::new(l, *a).enabled(*en).vy(vy).hidden(&mut self.ui);
                }
            }
        }
        fl.gap(1);

        // one row per model
        for (i, m) in st.models.iter().enumerate() {
            let vy = fl.vy();
            let get = (!m.present).then(|| {
                Btn::new("⇩ Get", A::Get(i))
                    .enabled(idle)
                    .primary(m.need == Need::Required)
                    .vy(vy)
            });
            let Some(r) = fl.next(1) else {
                if let Some(b) = get {
                    b.hidden(&mut self.ui);
                }
                continue;
            };
            row_bg(f, r, self.sel == i || self.ui.hovered(A::Row(i)));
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
            line(
                f,
                Rect::new(r.x, r.y, r.width.saturating_sub(9), 1),
                Line::from(vec![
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
                ]),
            );
            self.ui.hit(r, A::Row(i));
            if let Some(b) = get {
                b.draw(f, &mut self.ui, r.x + r.width.saturating_sub(8), r.y);
            }
        }
        fl.gap(1);

        // details of the selected model
        if let Some(m) = st.models.get(self.sel) {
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
                if let Some(r) = fl.next(1) {
                    line(
                        f,
                        r,
                        Line::from(vec![
                            Span::styled(format!("{k:<8}"), t::muted()),
                            Span::styled(
                                tail(&v, w.saturating_sub(8) as usize),
                                Style::default().fg(t::secondary()),
                            ),
                        ]),
                    );
                }
            }
        }
        fl.gap(1);

        // runtime
        if let Some(r) = fl.next(1) {
            let l = match &st.ort {
                Some(p) => Line::from(vec![
                    Span::styled("runtime ", t::muted()),
                    Span::styled("✓ ONNX Runtime  ", Style::default().fg(t::ok())),
                    Span::styled(
                        tail(&p.display().to_string(), w.saturating_sub(26) as usize),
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
            line(f, r, l);
        }
        if let Some(r) = fl.next(1) {
            let cuda = if st.cuda {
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
            line(
                f,
                r,
                Line::from(vec![Span::styled("gpu     ", t::muted()), cuda]),
            );
        }
        fl.finish();
        self.scroll = scroll;
        scrollbar(f, body, &self.scroll);

        // pinned: progress + actions
        if let Some(d) = &st.dl {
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
        let (n_miss, mb) = st
            .models
            .iter()
            .filter(|m| !m.present && m.need != Need::Unused)
            .fold((0usize, 0u32), |a, m| (a.0 + 1, a.1 + m.model.size_mb));
        let mut x = x0;
        if st.dl.is_some() {
            let l = labeled("■ Cancel download", Scope::Models, Cmd::CancelDownload);
            x += Btn::new(&l, A::Cancel)
                .primary(true)
                .draw(f, &mut self.ui, x, by)
                + 2;
        } else {
            let l = if n_miss == 0 {
                "✓ Everything needed is installed".to_string()
            } else {
                labeled(
                    &format!("⇩ Download missing ({n_miss} · ~{mb} MB)"),
                    Scope::Models,
                    Cmd::GetMissing,
                )
            };
            x += Btn::new(&l, A::GetAll)
                .enabled(idle && n_miss > 0)
                .primary(true)
                .draw(f, &mut self.ui, x, by)
                + 2;
        }
        Btn::new("Close  Esc", A::Close).draw(f, &mut self.ui, x, by);
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect> {
        match c {
            Cmd::Close => Some(Effect::Close),
            Cmd::GetMissing => self.act(A::GetAll, st),
            Cmd::Rescan => self.act(A::Rescan, st),
            Cmd::ModelsDir => self.act(A::PickDir, st),
            Cmd::CancelDownload => self.act(A::Cancel, st),
            Cmd::ChooseModels if !st.running() && st.dl.is_none() => {
                Some(Effect::Replace(Box::new(Select::open(st))))
            }
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, st: &mut State) -> Option<Effect> {
        let n = st.models.len();
        match k.code {
            KeyCode::Up => self.sel = self.sel.saturating_sub(1),
            KeyCode::Down => self.sel = (self.sel + 1).min(n.saturating_sub(1)),
            KeyCode::PageUp => {
                self.scroll.by(-5);
            }
            KeyCode::PageDown => {
                self.scroll.by(5);
            }
            _ => return None,
        }
        // keep the selected row visible: rows start at virtual row 3
        self.scroll.reveal(3 + self.sel as u16, 1);
        Some(Effect::Redraw)
    }

    fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect> {
        match m.kind {
            MouseEventKind::Moved => self.ui.hover_at(m.column, m.row).then_some(Effect::Redraw),
            MouseEventKind::ScrollUp => self.scroll.by(-2).then_some(Effect::Redraw),
            MouseEventKind::ScrollDown => self.scroll.by(2).then_some(Effect::Redraw),
            MouseEventKind::Down(MouseButton::Left) => {
                let a = self.ui.at(m.column, m.row)?;
                if !matches!(a, A::Row(_)) {
                    self.ui.focus = Some(a);
                }
                self.act(a, st)
            }
            _ => None,
        }
    }

    fn focus(&mut self, back: bool) -> bool {
        self.ui.cycle(back)
    }

    fn activate(&mut self, st: &mut State) -> Option<Effect> {
        match self.ui.focus {
            Some(a) => self.act(a, st),
            None => self.act(A::Get(self.sel), st),
        }
    }
}
