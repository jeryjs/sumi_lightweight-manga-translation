//! Translate view (tab 1): pages (drop zone / tree / batch progress), output folder,
//! configuration (device, source, translator, stages, models) and the action footer.
//! Two panes from 100 columns, stacked below that; the config pane and the page tree scroll
//! with the wheel under the pointer.

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Gauge, Paragraph, Wrap};

use sumi::models::Need;

use super::super::commands::{Cmd, Scope, labeled};
use super::super::inputs::parse_dropped;
use super::super::overlays::{models::Models, select::Select};
use super::super::shell::{Effect, Layer};
use super::super::state::{DEVICES, LANGS, Pick, Start, State, open_path};
use super::super::theme as t;
use super::super::widgets::{
    Btn, Flow, Scroll, Ui, chip, chip_width, clip, line, pane, row_bg, scrollbar,
};

const STAGES: &[&str] = &["detect", "ocr", "translate", "inpaint", "letter", "sfx"];
const T: Scope = Scope::Translate;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Opt {
    Sfx,
    Uppercase,
    Debug,
    Meta,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    DropZone,
    TreeRow(usize),
    RemoveRoot(usize),
    PickFiles,
    PickFolder,
    Clear,
    PickOutput,
    OpenOutput,
    Device(usize),
    Lang(usize),
    Translator,
    Toggle(Opt),
    Models,
    Choose,
    Start,
    Cancel,
    Serve,
    Quit,
    Tree,
    Config,
}

#[derive(Default)]
pub struct Translate {
    ui: Ui<A>,
    tree: Scroll,
    cfg: Scroll,
}

/// One labelled row of buttons in a [`Flow`] (kept in the focus ring when scrolled away).
fn button_row(
    f: &mut Frame,
    ui: &mut Ui<A>,
    fl: &mut Flow,
    label: &str,
    xv: u16,
    items: &[(String, A, bool, bool)],
) {
    let vy = fl.vy();
    match fl.next(1) {
        Some(r) => {
            if !label.is_empty() {
                line(
                    f,
                    Rect::new(r.x, r.y, 10, 1),
                    Line::styled(label.to_string(), t::muted()),
                );
            }
            let mut x = r.x + xv;
            for (l, a, en, primary) in items {
                let b = Btn::new(l, *a).enabled(*en).primary(*primary).vy(vy);
                if x + b.width() > r.right() + 1 {
                    b.hidden(ui);
                    continue;
                }
                x += b.draw(f, ui, x, r.y);
            }
        }
        None => {
            for (l, a, en, _) in items {
                Btn::new(l, *a).enabled(*en).vy(vy).hidden(ui);
            }
        }
    }
}

impl Translate {
    fn in_pane(&self, pred: fn(A) -> bool) -> bool {
        self.ui.hover.is_some_and(pred) || self.ui.focus.is_some_and(pred)
    }

    fn draw_inputs(&mut self, f: &mut Frame, r: Rect, st: &State) {
        let active = self.in_pane(|a| {
            matches!(
                a,
                A::DropZone
                    | A::TreeRow(_)
                    | A::RemoveRoot(_)
                    | A::PickFiles
                    | A::PickFolder
                    | A::Clear
            )
        });
        let blk = pane("Pages", active);
        let inner = blk.inner(r);
        f.render_widget(blk, r);
        let n = st.batch.as_ref().map_or(0, |b| b.pages.len()) as u16;
        let [toolbar, list, progress] = Layout::vertical([
            Constraint::Length(2),
            Constraint::Min(3),
            Constraint::Length(if n > 0 {
                (n + 3).min(inner.height / 2)
            } else {
                0
            }),
        ])
        .areas(inner);
        let busy = st.running() || st.picking;
        let mut x = toolbar.x + 1;
        for (l, a, en) in [
            (labeled("+ Files", T, Cmd::AddFiles), A::PickFiles, !busy),
            (labeled("+ Folder", T, Cmd::AddFolder), A::PickFolder, !busy),
            (
                labeled("Clear", T, Cmd::ClearPages),
                A::Clear,
                !busy && !st.inputs.is_empty(),
            ),
        ] {
            x += Btn::new(&l, a)
                .enabled(en)
                .draw(f, &mut self.ui, x, toolbar.y)
                + 1;
        }
        if st.inputs.is_empty() {
            self.draw_drop_zone(f, list, busy);
        } else {
            self.draw_tree(f, list, st);
        }
        if n > 0 {
            draw_progress(f, st, progress);
        }
    }

    fn draw_drop_zone(&mut self, f: &mut Frame, r: Rect, busy: bool) {
        let hot = self.ui.hovered(A::DropZone) || self.ui.focused(A::DropZone);
        let zone = Rect::new(r.x + 1, r.y, r.width.saturating_sub(2), r.height);
        let blk = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Double)
            .border_style(if hot {
                Style::default().fg(t::warn())
            } else {
                t::faint()
            });
        let inner = blk.inner(zone);
        f.render_widget(blk, zone);
        let lines: Vec<Line> = if inner.height < 4 {
            let pad = inner.height.saturating_sub(1) / 2;
            let mut l: Vec<Line> = (0..pad).map(|_| Line::raw("")).collect();
            l.push(Line::from(vec![
                Span::styled("⇩ ", t::accent()),
                Span::styled("Drop pages or a folder here", t::title()),
                Span::styled(" · click to browse", t::muted()),
            ]));
            l
        } else {
            let pad = inner.height.saturating_sub(4) / 2;
            let mut lines: Vec<Line> = (0..pad).map(|_| Line::raw("")).collect();
            lines.extend([
                Line::styled("⇩", t::accent()),
                Line::raw(""),
                Line::styled("Drop pages or a chapter folder here", t::title()),
                Line::styled("or click to browse · jpg png webp bmp", t::muted()),
            ]);
            lines
        };
        f.render_widget(Paragraph::new(lines).alignment(Alignment::Center), inner);
        if !busy {
            self.ui.focusable(Some(zone), A::DropZone, None);
        }
    }

    fn draw_tree(&mut self, f: &mut Frame, r: Rect, st: &State) {
        let rows = st.inputs.rows();
        self.ui.scroll_region(r, A::Tree);
        let body = Rect::new(r.x, r.y, r.width.saturating_sub(1), r.height);
        let mut fl = Flow::new(body, &mut self.tree);
        for row in &rows {
            let Some(lr) = fl.next(1) else { continue };
            let hit = A::TreeRow(row.root);
            let hot = row.depth == 0 && self.ui.hovered(hit);
            row_bg(f, lr, hot);
            let (icon, style) = if row.is_dir {
                (
                    if row.expanded { "▾ ▤" } else { "▸ ▤" },
                    Style::default()
                        .fg(t::secondary())
                        .add_modifier(Modifier::BOLD),
                )
            } else if row.depth == 0 {
                ("  ◫", t::title())
            } else {
                ("  ├", t::faint())
            };
            // depth-0 labels: keep the tail of long paths so the page count stays visible
            let budget = (lr.width as usize).saturating_sub(row.depth * 2 + 22);
            let label = if row.depth == 0 && row.label.chars().count() > budget {
                super::super::widgets::tail(&row.label, budget.max(2))
            } else {
                row.label.clone()
            };
            let mut spans = vec![
                Span::raw("  ".repeat(row.depth)),
                Span::styled(format!(" {icon} "), style),
                Span::styled(
                    label,
                    if row.depth == 0 {
                        style
                    } else {
                        Style::default().fg(t::text())
                    },
                ),
            ];
            if row.is_dir {
                spans.push(Span::styled(format!("  {} pages", row.count), t::muted()));
            }
            line(
                f,
                Rect::new(lr.x, lr.y, lr.width.saturating_sub(5), 1),
                Line::from(spans),
            );
            if row.depth == 0 {
                self.ui.hit(lr, hit);
                if !st.running() {
                    let xr = Rect::new(lr.right().saturating_sub(4), lr.y, 3, 1);
                    let hov = self.ui.hovered(A::RemoveRoot(row.root));
                    f.render_widget(
                        Paragraph::new(" ✕ ").style(if hov { t::accent() } else { t::faint() }),
                        xr,
                    );
                    self.ui.hit(xr, A::RemoveRoot(row.root));
                }
            }
        }
        fl.finish();
        scrollbar(f, r, &self.tree);
    }

    fn draw_output(&mut self, f: &mut Frame, r: Rect, st: &State) {
        let blk = pane(
            "Output",
            self.in_pane(|a| matches!(a, A::PickOutput | A::OpenOutput)),
        );
        let inner = blk.inner(r);
        f.render_widget(blk, r);
        let path = st.out_dir.display().to_string();
        line(
            f,
            Rect::new(inner.x, inner.y, inner.width, 1),
            Line::from(vec![
                Span::styled(" ▤ ", Style::default().fg(t::secondary())),
                Span::styled(
                    super::super::widgets::tail(&path, inner.width.saturating_sub(4) as usize),
                    t::title(),
                ),
            ]),
        );
        let busy = st.running() || st.picking;
        let y = inner.y + 2;
        if y < inner.bottom() {
            let mut x = inner.x + 1;
            let c = labeled("Change…", T, Cmd::OutputDir);
            x += Btn::new(&c, A::PickOutput)
                .enabled(!busy)
                .draw(f, &mut self.ui, x, y)
                + 1;
            Btn::new("Open ↗", A::OpenOutput).draw(f, &mut self.ui, x, y);
        }
    }

    fn draw_config(&mut self, f: &mut Frame, r: Rect, st: &State) {
        let blk = pane(
            "Configuration",
            self.in_pane(|a| {
                matches!(
                    a,
                    A::Device(_)
                        | A::Lang(_)
                        | A::Translator
                        | A::Toggle(_)
                        | A::Models
                        | A::Choose
                )
            }),
        );
        let inner = blk.inner(r);
        f.render_widget(blk, r);
        self.ui.scroll_region(inner, A::Config);
        if let Some(vy) = self.ui.focused_vy() {
            self.cfg.reveal(vy, 1);
        }
        let body = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        let mut fl = Flow::new(body, &mut self.cfg);
        let xv = 11u16;
        let vw = body.width.saturating_sub(xv + 1);
        let run = st.running();
        // short panes drop the blank line between sections
        let gap = u16::from(inner.height >= 24);

        let dev: Vec<_> = DEVICES
            .iter()
            .enumerate()
            .map(|(i, d)| (d.to_string(), A::Device(i), !run, st.device == i))
            .collect();
        button_row(f, &mut self.ui, &mut fl, "Runtime", xv, &dev);
        if let Some(r) = fl.next(1) {
            let (gpu, gst) = match &st.gpus {
                None => ("detecting GPU…".to_string(), t::faint()),
                Some(g) if g.is_empty() => {
                    ("no CUDA GPU detected · CPU only".to_string(), t::muted())
                }
                Some(g) if !st.cuda => (
                    format!("◆ {} · no CUDA runtime, CPU", g.join("  ◆ ")),
                    Style::default().fg(t::warn()),
                ),
                Some(g) => (
                    format!("◆ {}", g.join("  ◆ ")),
                    Style::default().fg(t::ok()),
                ),
            };
            line(
                f,
                Rect::new(r.x + xv, r.y, vw, 1),
                Line::styled(clip(&gpu, vw as usize), gst),
            );
        }
        fl.gap(gap);

        let langs: Vec<_> = ["Auto", "Japanese", "Chinese"]
            .iter()
            .enumerate()
            .map(|(i, n)| (n.to_string(), A::Lang(i), !run, st.opts.lang == LANGS[i]))
            .collect();
        button_row(f, &mut self.ui, &mut fl, "Source", xv, &langs);
        fl.gap(gap);

        // the translator in effect; the button opens the Translator overlay
        let (desc, warn) = super::super::overlays::translator::summary(st);
        let vy = fl.vy();
        match fl.next(1) {
            Some(r) => {
                line(
                    f,
                    Rect::new(r.x, r.y, 10, 1),
                    Line::styled("Translate", t::muted()),
                );
                let lbl = labeled("Translator…", T, Cmd::Translator);
                let w = Btn::new(&lbl, A::Translator).enabled(!run).vy(vy).draw(
                    f,
                    &mut self.ui,
                    r.x + xv,
                    r.y,
                );
                let x = r.x + xv + w + 1;
                let room = r.right().saturating_sub(x);
                line(
                    f,
                    Rect::new(x, r.y, room, 1),
                    Line::styled(
                        clip(&desc, room as usize),
                        if warn {
                            Style::default().fg(t::warn())
                        } else {
                            t::muted()
                        },
                    ),
                );
            }
            None => Btn::new("Translator…", A::Translator)
                .vy(vy)
                .hidden(&mut self.ui),
        }
        fl.gap(gap);

        // stage chips, wrapped greedily
        let chips = [
            ("SFX", st.opts.sfx, Opt::Sfx),
            ("CAPS", st.opts.uppercase, Opt::Uppercase),
            ("debug files", st.opts.debug, Opt::Debug),
            ("meta json", st.opts.meta, Opt::Meta),
        ];
        let mut rows: Vec<Vec<(&str, bool, Opt)>> = vec![Vec::new()];
        let mut used = 0u16;
        for c in chips {
            let w = chip_width(c.0) + 1;
            if used > 0 && used + w > vw {
                rows.push(Vec::new());
                used = 0;
            }
            used += w;
            rows.last_mut().expect("one row").push(c);
        }
        for (k, row) in rows.iter().enumerate() {
            let vy = fl.vy();
            match fl.next(1) {
                Some(r) => {
                    if k == 0 {
                        line(
                            f,
                            Rect::new(r.x, r.y, 10, 1),
                            Line::styled("Stages", t::muted()),
                        );
                    }
                    let mut x = r.x + xv;
                    for (name, on, o) in row {
                        x += chip(
                            f,
                            &mut self.ui,
                            (x, r.y),
                            name,
                            *on,
                            A::Toggle(*o),
                            Some(vy),
                        ) + 1;
                    }
                }
                None => {
                    for (_, _, o) in row {
                        self.ui.focusable(None, A::Toggle(*o), Some(vy));
                    }
                }
            }
        }
        fl.gap(gap);

        let mut spans: Vec<Span<'static>> = Vec::new();
        let mut missing = 0usize;
        for m in st.models.iter().filter(|m| m.need != Need::Unused) {
            let (icon, s) = match (m.present, m.need) {
                (true, _) => ("✓", Style::default().fg(t::ok())),
                (false, Need::Required) => {
                    missing += 1;
                    ("✕", t::accent())
                }
                _ => ("○", Style::default().fg(t::warn())),
            };
            spans.push(Span::styled(format!("{icon} {}  ", m.model.id), s));
        }
        if let Some(r) = fl.next(2) {
            line(
                f,
                Rect::new(r.x, r.y, 10, 1),
                Line::styled("Models", t::muted()),
            );
            let mr = Rect::new(r.x + xv, r.y, vw, 2);
            f.render_widget(
                Paragraph::new(Line::from(spans)).wrap(Wrap { trim: true }),
                mr,
            );
            self.ui.hit(mr, A::Models);
        }
        let alert = missing > 0 || st.ort.is_none();
        let mtxt = if st.ort.is_none() {
            labeled("⚠ Runtime missing · details", T, Cmd::Models)
        } else if missing > 0 {
            labeled(&format!("⇩ Get {missing} missing model(s)"), T, Cmd::Models)
        } else {
            labeled("Manage models", T, Cmd::Models)
        };
        let choose = labeled("Choose models", T, Cmd::ChooseModels);
        button_row(
            f,
            &mut self.ui,
            &mut fl,
            "",
            xv,
            &[
                (format!("{mtxt} "), A::Models, true, alert),
                (choose, A::Choose, !run && st.dl.is_none(), false),
            ],
        );
        if let Some(d) = &st.loaded {
            fl.gap(1);
            if let Some(r) = fl.next(1) {
                line(f, r, Line::styled(clip(d, r.width as usize), t::faint()));
            }
        }
        fl.finish();
        scrollbar(f, inner, &self.cfg);
    }

    fn draw_footer(&mut self, f: &mut Frame, r: Rect, st: &State) {
        f.render_widget(Clear, r);
        f.render_widget(Block::default().style(t::panel()), r);
        let y = r.y + 1;
        let mut x = r.x + 2;
        if st.running() {
            let l = labeled("■ Cancel", T, Cmd::CancelBatch);
            x += Btn::new(&l, A::Cancel)
                .primary(true)
                .draw(f, &mut self.ui, x, y)
                + 2;
        } else {
            let l = labeled("▶ Translate", T, Cmd::Translate);
            x += Btn::new(&l, A::Start)
                .enabled(st.can_start())
                .primary(true)
                .draw(f, &mut self.ui, x, y)
                + 2;
        }
        let s = if st.server.is_some() {
            labeled("■ Stop server", T, Cmd::Serve)
        } else {
            labeled("◎ Serve API", T, Cmd::Serve)
        };
        x += Btn::new(&s, A::Serve).draw(f, &mut self.ui, x, y) + 2;
        let q = labeled("Quit", T, Cmd::Quit);
        let qb = Btn::new(&q, A::Quit);
        let qx = r.right().saturating_sub(qb.width() + 2);
        let hint = format!(
            "{} commands",
            labeled("", Scope::Global, Cmd::Palette).trim()
        );
        let sw = qx.saturating_sub(x + 1);
        let (msg, ms) = match st.blocker() {
            Some(b) if !st.running() && st.dl.is_none() => (b, t::accent()),
            _ => (st.status.clone(), t::muted()),
        };
        if x < qx {
            line(
                f,
                Rect::new(x, y, sw, 1),
                Line::styled(clip(&msg, sw as usize), ms),
            );
            qb.draw(f, &mut self.ui, qx, y);
        }
        if r.height > 2 {
            line(
                f,
                Rect::new(r.x + 2, r.y + 2, r.width.saturating_sub(4), 1),
                Line::styled(
                    clip(
                        &format!("Tab move · Enter press · 1-5 tabs · {hint}"),
                        r.width as usize - 4,
                    ),
                    t::faint(),
                ),
            );
        }
    }

    fn act(&mut self, a: A, st: &mut State) -> Option<Effect> {
        let busy = st.running() || st.picking;
        let run = st.running();
        match a {
            A::DropZone | A::PickFiles if !busy => st.pick(Pick::Files),
            A::PickFolder if !busy => st.pick(Pick::Folder),
            A::Clear if !busy => st.inputs.clear(),
            A::TreeRow(root) => st.inputs.toggle(root),
            A::RemoveRoot(root) if !run => st.inputs.remove_root(root),
            A::PickOutput if !busy => st.pick(Pick::Output),
            A::OpenOutput => open_path(&st.out_dir),
            A::Device(i) if !run => st.device = i,
            A::Translator if !run => return self.command(Cmd::Translator, st),
            A::Lang(i) if !run => {
                st.opts.lang = LANGS[i].to_string();
                st.refresh_models();
            }
            A::Toggle(o) if !run => {
                let v = match o {
                    Opt::Sfx => &mut st.opts.sfx,
                    Opt::Uppercase => &mut st.opts.uppercase,
                    Opt::Debug => &mut st.opts.debug,
                    Opt::Meta => &mut st.opts.meta,
                };
                *v = !*v;
                st.refresh_models();
            }
            A::Models => return self.command(Cmd::Models, st),
            A::Choose => return self.command(Cmd::ChooseModels, st),
            A::Start => return self.command(Cmd::Translate, st),
            A::Cancel => {
                st.cancel();
            }
            A::Serve => st.toggle_server(),
            A::Quit => return Some(Effect::Quit),
            _ => return None,
        }
        Some(Effect::Redraw)
    }
}

fn draw_progress(f: &mut Frame, st: &State, r: Rect) {
    let Some(b) = &st.batch else { return };
    let total = b.pages.len().max(1);
    let done = b
        .pages
        .iter()
        .filter(|p| p.done.is_some() || p.error.is_some())
        .count();
    let [gauge, list] = Layout::vertical([Constraint::Length(2), Constraint::Min(0)]).areas(r);
    let elapsed = b.started.elapsed().as_secs_f64();
    f.render_widget(
        Gauge::default()
            .ratio(done as f64 / total as f64)
            .label(format!("{done}/{total} · {elapsed:.0}s"))
            .gauge_style(Style::default().fg(t::accent_c()).bg(t::faint_c())),
        Rect::new(gauge.x + 1, gauge.y + 1, gauge.width.saturating_sub(2), 1),
    );
    let lines: Vec<Line> = b
        .pages
        .iter()
        .rev()
        .filter(|p| p.stage.is_some())
        .take(list.height as usize)
        .map(|p| {
            let (mark, info) = if let Some(e) = &p.error {
                (
                    Span::styled(" ✗ ", t::accent()),
                    Span::styled(e.clone(), t::muted()),
                )
            } else if let Some(s) = p.done {
                (
                    Span::styled(" ✓ ", Style::default().fg(t::ok())),
                    Span::styled(format!("{s:.1}s · {} blocks", p.blocks), t::muted()),
                )
            } else {
                let s = p.stage.unwrap_or("");
                let k = STAGES.iter().position(|x| *x == s).map_or(0, |i| i + 1);
                let bar: String = (0..STAGES.len())
                    .map(|i| if i < k { '▰' } else { '▱' })
                    .collect();
                (
                    Span::styled(" ◌ ", Style::default().fg(t::warn())),
                    Span::styled(format!("{bar} {s}"), Style::default().fg(t::warn())),
                )
            };
            Line::from(vec![
                mark,
                Span::styled(format!("{:<28} ", clip(&p.name, 28)), t::title()),
                info,
            ])
        })
        .collect();
    f.render_widget(Paragraph::new(lines), list);
}

impl Layer for Translate {
    fn scope(&self) -> Scope {
        T
    }

    fn title(&self) -> &str {
        "Translate"
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, st: &State) {
        self.ui.begin();
        let [body, footer] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(3)]).areas(area);
        if body.width >= 100 {
            let [left, right] =
                Layout::horizontal([Constraint::Percentage(55), Constraint::Percentage(45)])
                    .areas(body);
            let [out, cfg] =
                Layout::vertical([Constraint::Length(5), Constraint::Min(0)]).areas(right);
            self.draw_inputs(f, left, st);
            self.draw_output(f, out, st);
            self.draw_config(f, cfg, st);
        } else {
            let [left, out, cfg] = Layout::vertical([
                Constraint::Percentage(40),
                Constraint::Length(5),
                Constraint::Min(0),
            ])
            .areas(body);
            self.draw_inputs(f, left, st);
            self.draw_output(f, out, st);
            self.draw_config(f, cfg, st);
        }
        self.draw_footer(f, footer, st);
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect> {
        let busy = st.running() || st.picking;
        match c {
            Cmd::Translate => match st.start() {
                Start::Blocked => Some(Effect::Open(Box::new(Models::open(st)))),
                _ => Some(Effect::Redraw),
            },
            Cmd::CancelBatch => st.cancel().then_some(Effect::Redraw),
            Cmd::Quit if !st.running() => Some(Effect::Quit),
            Cmd::AddFiles if !busy => self.act(A::PickFiles, st),
            Cmd::AddFolder if !busy => self.act(A::PickFolder, st),
            Cmd::ClearPages if !busy => self.act(A::Clear, st),
            Cmd::OutputDir if !busy => self.act(A::PickOutput, st),
            Cmd::OpenOutput => self.act(A::OpenOutput, st),
            Cmd::Serve => self.act(A::Serve, st),
            Cmd::Models => Some(Effect::Open(Box::new(Models::open(st)))),
            Cmd::ChooseModels if !st.running() && st.dl.is_none() => {
                Some(Effect::Open(Box::new(Select::open(st))))
            }
            Cmd::Translator if !st.running() => Some(Effect::Open(Box::new(
                super::super::overlays::translator::Translator::open(st),
            ))),
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, _st: &mut State) -> Option<Effect> {
        let d = match k.code {
            KeyCode::Up => -1,
            KeyCode::Down => 1,
            KeyCode::PageUp => -10,
            KeyCode::PageDown => 10,
            _ => return None,
        };
        self.tree.by(d).then_some(Effect::Redraw)
    }

    fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect> {
        match m.kind {
            MouseEventKind::Moved => self.ui.hover_at(m.column, m.row).then_some(Effect::Redraw),
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                let d = if m.kind == MouseEventKind::ScrollUp {
                    -2
                } else {
                    2
                };
                let changed = match self.ui.scroll_at(m.column, m.row) {
                    Some(A::Tree) => self.tree.by(d),
                    Some(A::Config) => self.cfg.by(d),
                    _ => false,
                };
                changed.then_some(Effect::Redraw)
            }
            MouseEventKind::Down(MouseButton::Left) => {
                let a = self.ui.at(m.column, m.row)?;
                if !matches!(a, A::TreeRow(_) | A::RemoveRoot(_) | A::Models) {
                    self.ui.focus = Some(a);
                }
                self.act(a, st)
            }
            _ => None,
        }
    }

    fn paste(&mut self, text: &str, st: &mut State) -> Option<Effect> {
        // terminal drag-and-drop arrives as a paste of paths
        st.add_inputs(parse_dropped(text));
        Some(Effect::Redraw)
    }

    fn focus(&mut self, back: bool) -> bool {
        self.ui.cycle(back)
    }

    fn activate(&mut self, st: &mut State) -> Option<Effect> {
        let a = self.ui.focus?;
        self.act(a, st)
    }
}
