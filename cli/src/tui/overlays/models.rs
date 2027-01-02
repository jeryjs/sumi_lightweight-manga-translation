//! Manage tab of the Choose models dialog (`m`): status of every model for the current settings, a download
//! queue (Get on several models fetches them in order, progress per row, ✕ cancels one), Delete for installed
//! models (confirmed; not while queued or in use by a running job/server), the models folder (persisted to
//! sumi.toml) and ONNX Runtime (fetched for the platform when missing) / CUDA status.
//! Content scrolls; the action bar stays pinned at the bottom.

use super::super::toast::Kind;
use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Gauge;

use sumi::models::{self, Need};

use super::super::commands::{Cmd, Scope, labeled};
use super::super::shell::Effect;
use super::super::state::{DlState, Pick, State, open_path};
use super::super::theme as t;
use super::super::widgets::{Btn, Flow, Scroll, ScrollOp, Ui, line, row_bg, tail};

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    PickDir,
    DefaultDir,
    OpenDir,
    Rescan,
    Row(usize),
    Get(usize),
    /// cancel a queued / running item
    Unqueue(usize),
    /// ask to delete, then confirm / keep
    Delete(usize),
    ConfirmDelete,
    KeepModel,
    GetOrt,
    GetAll,
    Cancel,
    Close,
    Body,
}

#[derive(Default)]
pub struct Models {
    sel: usize,
    /// row whose Delete waits for confirmation
    confirm: Option<usize>,
    scroll: Scroll,
    ui: Ui<A>,
}

impl Models {
    fn idle(st: &State) -> bool {
        st.dl.is_none() && !st.running() && !st.picking
    }

    /// Get stays available while the queue runs (it appends); not during a job.
    fn can_get(st: &State) -> bool {
        !st.running() && !st.picking
    }

    fn act(&mut self, a: A, st: &mut State) -> Option<Effect> {
        let idle = Self::idle(st);
        match a {
            A::PickDir if idle => st.pick(Pick::ModelsDir),
            A::DefaultDir if idle => st.set_models_dir(None),
            A::OpenDir => open_path(&sumi::config::models_dir()),
            A::Rescan => {
                st.refresh_models();
                st.say(Kind::Info, "models rescanned");
            }
            A::Row(i) => self.sel = i,
            A::Get(i) => {
                self.sel = i;
                if let Some(m) = st
                    .models
                    .get(i)
                    .filter(|m| !m.present)
                    .map(|m| m.model.clone())
                    && Self::can_get(st)
                {
                    st.download(vec![m]);
                }
            }
            A::Unqueue(i) => {
                if let Some(id) = st.models.get(i).map(|m| m.model.id.clone()) {
                    st.cancel_one(&id);
                }
            }
            A::Delete(i) if st.models.get(i).is_some_and(|m| m.present) => {
                self.sel = i;
                self.confirm = Some(i);
            }
            A::ConfirmDelete => {
                if let Some(id) = self
                    .confirm
                    .take()
                    .and_then(|i| st.models.get(i))
                    .map(|m| m.model.id.clone())
                {
                    st.delete_model(&id);
                }
            }
            A::KeepModel => self.confirm = None,
            A::GetOrt if Self::can_get(st) => st.download_ort(),
            A::GetAll if Self::can_get(st) => {
                if st.ort.is_none() {
                    st.download_ort();
                }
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

impl Models {
    /// Draw into the dialog's content area.
    pub fn draw(&mut self, f: &mut Frame, inner: Rect, st: &State) {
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
                        + 1
                        + super::super::widgets::room();
                }
            }
            None => {
                for (l, a, en) in &btns {
                    Btn::new(l, *a).enabled(*en).vy(vy).hidden(&mut self.ui);
                }
            }
        }
        fl.gap(1);

        // one row per model; the right edge holds its action: Get, queue state + ✕, or 🗑
        let can_get = Self::can_get(st);
        for (i, m) in st.models.iter().enumerate() {
            let vy = fl.vy();
            let q = st.dl_state(&m.model.id);
            let del_block = st.delete_block(&m.model.id);
            let btn = match (&q, m.present) {
                (DlState::Running(_) | DlState::Queued(_), _) => {
                    Some(Btn::new("✕", A::Unqueue(i)).vy(vy))
                }
                (_, false) => Some(
                    Btn::new("⇩ Get", A::Get(i))
                        .enabled(can_get)
                        .primary(m.need == Need::Required)
                        .vy(vy),
                ),
                (_, true) => Some(
                    Btn::new("🗑", A::Delete(i))
                        .enabled(del_block.is_none() && !st.picking)
                        .vy(vy),
                ),
            };
            let Some(r) = fl.next(1) else {
                if let Some(b) = btn {
                    b.hidden(&mut self.ui);
                }
                continue;
            };
            row_bg(f, r, self.sel == i || self.ui.hovered(A::Row(i)));
            let unused = m.need == Need::Unused;
            let (icon, ist) = match (&q, m.present, m.need) {
                (DlState::Running(_), _, _) => ("⇣", Style::default().fg(t::ok())),
                (DlState::Queued(_), _, _) => ("…", t::muted()),
                (DlState::Failed(_), false, _) => ("!", t::accent()),
                (_, true, _) => ("✓", Style::default().fg(t::ok())),
                (_, false, Need::Required) => ("✕", t::accent()),
                (_, false, Need::Optional) => ("○", Style::default().fg(t::warn())),
                (_, false, Need::Unused) => ("·", t::faint()),
            };
            let tag = match m.need {
                Need::Required => t::title(),
                Need::Optional => Style::default().fg(t::warn()),
                Need::Unused => t::faint(),
            };
            // queue state replaces the size column while a row is queued / downloading
            let (size, size_st) = match &q {
                DlState::Running(p) => (format!("{p:>3}%"), Style::default().fg(t::ok())),
                DlState::Queued(n) => (format!("#{n} queued"), t::muted()),
                DlState::Failed(_) if !m.present => ("failed".to_string(), t::accent()),
                _ => (format!("~{} MB", m.model.size_mb), t::muted()),
            };
            let bw: u16 = 9;
            line(
                f,
                Rect::new(r.x, r.y, r.width.saturating_sub(bw), 1),
                Line::from(vec![
                    Span::styled(format!(" {icon} "), ist),
                    Span::styled(
                        format!("{:<20}", m.model.id),
                        if unused { t::muted() } else { t::title() },
                    ),
                    Span::styled(format!("{:<9}", m.need.label()), tag),
                    Span::styled(format!("{size:>9}  "), size_st),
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
            if let Some(b) = btn {
                b.draw(f, &mut self.ui, r.x + r.width.saturating_sub(bw - 1), r.y);
            }
        }
        fl.gap(1);

        // details of the selected model
        if let Some(m) = st.models.get(self.sel) {
            let mut details = vec![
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
            if let DlState::Failed(e) = st.dl_state(&m.model.id) {
                details.push(("failed", e));
            }
            if m.present
                && let Some(why) = st.delete_block(&m.model.id)
            {
                details.push(("delete", format!("not now: {why}")));
            }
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

        // runtime (Get fetches the pinned CPU build for the platform into runtime/ort)
        let ort_q = st.dl_state(sumi_runtime::ortfetch::ID);
        let ort_btn = (st.ort.is_none() && sumi_runtime::ortfetch::pin().is_some()).then(|| {
            let vy = fl.vy();
            match ort_q {
                DlState::Running(_) | DlState::Queued(_) => {
                    Btn::new("…", A::GetOrt).enabled(false).vy(vy)
                }
                _ => Btn::new("⇩ Get", A::GetOrt)
                    .enabled(can_get)
                    .primary(true)
                    .vy(vy),
            }
        });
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
                        match (&ort_q, sumi_runtime::ortfetch::pin()) {
                            (DlState::Running(p), _) => {
                                format!("⇣ ONNX Runtime {} {p}%", sumi_runtime::ortfetch::VERSION)
                            }
                            (DlState::Queued(n), _) => format!(
                                "… ONNX Runtime {} queued #{n}",
                                sumi_runtime::ortfetch::VERSION
                            ),
                            (DlState::Failed(e), _) => {
                                format!("✕ ONNX Runtime download failed: {e}")
                            }
                            (_, Some(p)) => format!(
                                "✕ ONNX Runtime not found · Get fetches {} ({})",
                                sumi_runtime::ortfetch::VERSION,
                                models::human(p.bytes)
                            ),
                            (_, None) => format!(
                                "✕ ONNX Runtime not found: {}",
                                sumi_runtime::runtime::ort_missing_hint()
                            ),
                        },
                        t::accent(),
                    ),
                ]),
            };
            let bw: u16 = if ort_btn.is_some() { 9 } else { 0 };
            line(f, Rect::new(r.x, r.y, r.width.saturating_sub(bw), 1), l);
            if let Some(b) = ort_btn {
                b.draw(f, &mut self.ui, r.x + r.width.saturating_sub(8), r.y);
            }
        } else if let Some(b) = ort_btn {
            b.hidden(&mut self.ui);
        }
        if let Some(r) = fl.next(1) {
            let cuda = if st.cuda {
                Span::styled(
                    "✓ CUDA + cuDNN found: GPU stages enabled",
                    Style::default().fg(t::ok()),
                )
            } else {
                Span::styled(
                    "○ CUDA/cuDNN not found: running on CPU (slower) · see README → GPU",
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
        self.ui.bar(f, body, &self.scroll, A::Body);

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
                    .gauge_style(t::gauge()),
                Rect::new(x0, by.saturating_sub(1), iw, 1),
            );
        }
        let (n_miss, mb) = st
            .models
            .iter()
            .filter(|m| !m.present && m.need != Need::Unused)
            .filter(|m| matches!(st.dl_state(&m.model.id), DlState::Idle | DlState::Failed(_)))
            .fold((0usize, 0u32), |a, m| (a.0 + 1, a.1 + m.model.size_mb));
        let mut x = x0;
        if let Some(m) = self.confirm.and_then(|i| st.models.get(i)) {
            let q = format!("Delete {} (~{} MB)? ", m.model.id, m.model.size_mb);
            line(
                f,
                Rect::new(x, by, q.chars().count() as u16, 1),
                Line::from(Span::styled(q.clone(), t::accent())),
            );
            x += q.chars().count() as u16;
            x += Btn::new("Delete", A::ConfirmDelete)
                .primary(true)
                .draw(f, &mut self.ui, x, by)
                + 2;
            Btn::new("Keep", A::KeepModel).draw(f, &mut self.ui, x, by);
            self.ui.end();
            return;
        }
        if let Some(d) = &st.dl {
            let waiting = d.queued().len();
            if waiting > 0 && n_miss > 0 {
                let l = format!("⇩ Queue missing ({n_miss} · ~{mb} MB)");
                x +=
                    Btn::new(&l, A::GetAll)
                        .enabled(Self::can_get(st))
                        .draw(f, &mut self.ui, x, by)
                        + 2;
            }
            let l = labeled(
                &if waiting > 0 {
                    format!("■ Cancel all ({} queued)", waiting)
                } else {
                    "■ Cancel download".to_string()
                },
                Scope::Models,
                Cmd::CancelDownload,
            );
            x += Btn::new(&l, A::Cancel)
                .primary(true)
                .draw(f, &mut self.ui, x, by)
                + 2;
        } else {
            // ONNX Runtime counts as one more item when it would be fetched
            let ort_mb = st
                .ort
                .is_none()
                .then(sumi_runtime::ortfetch::pin)
                .flatten()
                .map_or(0, |p| (p.bytes / 1_000_000) as u32);
            let n_miss = n_miss + usize::from(ort_mb > 0);
            let mb = mb + ort_mb;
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
                .enabled(Self::can_get(st) && n_miss > 0)
                .primary(true)
                .draw(f, &mut self.ui, x, by)
                + 2;
        }
        Btn::new("Close  Esc", A::Close).draw(f, &mut self.ui, x, by);
        self.ui.end();
    }

    pub fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect> {
        match c {
            Cmd::Close => Some(Effect::Close),
            Cmd::GetMissing => self.act(A::GetAll, st),
            Cmd::Rescan => self.act(A::Rescan, st),
            Cmd::ModelsDir => self.act(A::PickDir, st),
            Cmd::CancelDownload => self.act(A::Cancel, st),

            _ => None,
        }
    }

    pub fn key(&mut self, k: KeyEvent, st: &mut State) -> Option<Effect> {
        let n = st.models.len();
        if self.confirm.is_some() {
            return match k.code {
                KeyCode::Esc | KeyCode::Char('n') => self.act(A::KeepModel, st),
                KeyCode::Enter | KeyCode::Char('y') => self.act(A::ConfirmDelete, st),
                _ => Some(Effect::Redraw),
            };
        }
        match k.code {
            KeyCode::Delete => {
                let i = self.sel;
                if st.models.get(i).is_some_and(|m| m.present) {
                    return self.act(A::Delete(i), st);
                }
                return None;
            }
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

    pub fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect> {
        // scrollbar press / drag / release (the wheel scrolls the body anywhere, below)
        if let Some(op) = self
            .ui
            .scroll_op(&m)
            .filter(|o| !matches!(o, ScrollOp::Wheel(..)))
        {
            return op.apply(&mut self.scroll, 2).then_some(Effect::Redraw);
        }
        match m.kind {
            MouseEventKind::Moved => self.ui.hover_at(m.column, m.row).then_some(Effect::Redraw),
            MouseEventKind::ScrollUp => self.scroll.by(-2).then_some(Effect::Redraw),
            MouseEventKind::ScrollDown => self.scroll.by(2).then_some(Effect::Redraw),
            MouseEventKind::Down(MouseButton::Left) => {
                let a = self.ui.at(m.column, m.row)?;
                if !matches!(a, A::Row(_)) {
                    self.ui.focus = Some(a);
                }
                // double-click a missing model: download it
                if let A::Row(i) = a
                    && self.ui.click(a)
                {
                    return self.act(A::Get(i), st);
                }
                self.act(a, st)
            }
            _ => None,
        }
    }

    pub fn focus(&mut self, back: bool) -> bool {
        self.ui.cycle(back)
    }

    pub fn activate(&mut self, st: &mut State) -> Option<Effect> {
        match self.ui.focus {
            Some(a) => self.act(a, st),
            None => self.act(A::Get(self.sel), st),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::state::{DlItem, Download};
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use sumi::engine::PipelineOptions;
    use sumi_runtime::runtime::DevicePref;

    fn dump(buf: &ratatui::buffer::Buffer) -> String {
        let a = buf.area;
        (a.y..a.bottom())
            .map(|y| {
                (a.x..a.right())
                    .map(|x| buf[(x, y)].symbol().to_string())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Status from the built-in catalogue and an empty models folder (not this machine's).
    fn fresh(st: &mut State) {
        let none = std::env::temp_dir().join("sumi-no-models");
        st.models = sumi::models::status_in(
            &sumi_engine::catalog::Catalog::embedded(),
            &none,
            &sumi_engine::catalog::Overrides::new(),
            &PipelineOptions::default(),
            sumi::models::LocalTr::Required,
        );
    }

    /// The Manage tab with a running item, a queued one and a failed one, offscreen at both sizes;
    /// `SUMI_SNAPSHOT_DIR` saves the text frames for a visual check.
    #[test]
    fn queue_states_render_offscreen() {
        let (w, _rx) = super::super::super::shell::channel_pair();
        let mut st = State::new(
            PipelineOptions::default(),
            DevicePref::Cpu,
            None,
            Vec::new(),
            w,
        );
        fresh(&mut st);
        let cat = sumi_engine::catalog::Catalog::embedded();
        let ids: Vec<String> = st
            .models
            .iter()
            .filter(|m| !m.present)
            .map(|m| m.model.id.clone())
            .take(3)
            .collect();
        assert_eq!(ids.len(), 3, "test needs 3 missing models");
        let mut d = Download::idle_queue(vec![DlItem::Model(Box::new(
            cat.get(&ids[1]).cloned().unwrap(),
        ))]);
        d.current = ids[0].clone();
        d.file = "model.onnx (1/1)".into();
        d.done = 30_000_000;
        d.total = 100_000_000;
        d.failed.push((ids[2].clone(), "HTTP 404".into()));
        st.dl = Some(d);
        for (cw, ch) in [(80u16, 24u16), (150, 42)] {
            let mut term = Terminal::new(TestBackend::new(cw, ch)).expect("terminal");
            let mut v = Models::default();
            term.draw(|f| v.draw(f, f.area(), &st)).expect("draw");
            let text = dump(term.backend().buffer());
            assert!(text.contains("Cancel all (1 queued)"), "{text}");
            if let Ok(dir) = std::env::var("SUMI_SNAPSHOT_DIR") {
                std::fs::write(format!("{dir}/manage-{cw}x{ch}.txt"), &text).unwrap();
            }
            if ch >= 42 {
                assert!(text.contains(" 30%"), "{text}");
                assert!(text.contains("#1 queued"), "{text}");
                assert!(text.contains("failed"), "{text}");
            }
        }
    }

    #[test]
    fn delete_asks_first() {
        let (w, _rx) = super::super::super::shell::channel_pair();
        let mut st = State::new(
            PipelineOptions::default(),
            DevicePref::Cpu,
            None,
            Vec::new(),
            w,
        );
        fresh(&mut st);
        let mut v = Models::default();
        v.act(A::Delete(0), &mut st);
        assert_eq!(v.confirm, None, "nothing to delete when not installed");
        for m in st.models.iter_mut().take(4) {
            m.present = true;
        }
        v.act(A::Delete(0), &mut st);
        assert_eq!(v.confirm, Some(0));
        let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        term.draw(|f| v.draw(f, f.area(), &st)).unwrap();
        let text = dump(term.backend().buffer());
        assert!(text.contains("Delete ") && text.contains("Keep"), "{text}");
        assert!(text.contains("🗑"), "{text}");
        if let Ok(dir) = std::env::var("SUMI_SNAPSHOT_DIR") {
            std::fs::write(format!("{dir}/manage-delete-80x24.txt"), &text).unwrap();
        }
        v.act(A::KeepModel, &mut st);
        assert_eq!(v.confirm, None);
        // ONNX Runtime missing: its line offers Get and the pinned version
        st.ort = None;
        let mut term = Terminal::new(TestBackend::new(150, 42)).unwrap();
        term.draw(|f| v.draw(f, f.area(), &st)).unwrap();
        let text = dump(term.backend().buffer());
        assert!(
            text.contains("ONNX Runtime not found · Get fetches 1.32.0"),
            "{text}"
        );
        if let Ok(dir) = std::env::var("SUMI_SNAPSHOT_DIR") {
            std::fs::write(format!("{dir}/manage-ort-150x42.txt"), &text).unwrap();
        }
    }
}
