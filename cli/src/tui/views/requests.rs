//! Requests tab: exists only while the API server started from this TUI runs (D40). A header
//! with the URL and the token (masked, Ctrl+R reveals) with copy buttons, then one row per
//! server job with its live stage, queue place, blocks and timings. Click a row (or Enter on
//! the selection) to expand it into the job's events and its log lines (sumi-log per-job index).

use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::super::clipboard;
use super::super::commands::{Cmd, Scope, labeled};
use super::super::overlays::menu::{Do, Entry, Menu};
use super::super::server::Row;
use super::super::shell::{Effect, Layer};
use super::super::state::State;
use super::super::theme as t;
use super::super::widgets::{Btn, Flow, Scroll, Ui, clip, line, pane, row_bg};

const R: Scope = Scope::Requests;
/// log lines shown per expanded job (newest)
const LOG_LINES: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    CopyUrl,
    CopyToken,
    Reveal,
    Stop,
    Row(usize),
    List,
}

#[derive(Default)]
pub struct Requests {
    ui: Ui<A>,
    list: Scroll,
    /// selected row (index into st.requests.rows)
    sel: Option<usize>,
    /// expanded job id (kept across row reordering)
    open: Option<String>,
    reveal: bool,
}

fn state_style(r: &Row) -> Style {
    match r.state {
        "done" => Style::default().fg(t::ok()),
        "failed" => Style::default().fg(t::warn()).add_modifier(Modifier::BOLD),
        "cancelled" => t::faint(),
        "running" => t::accent(),
        _ => t::muted(),
    }
}

/// Columns kept for the header and list beside the QR.
const MIN_TEXT: u16 = 34;

/// (columns, rows) of a half-block QR.
fn qr_size(qr: &str) -> (u16, u16) {
    let w = qr.lines().next().map_or(0, |l| l.chars().count()) as u16;
    (w, qr.lines().count() as u16)
}

/// Word-wrap `text` to `width` columns; a word longer than a row is split.
fn wrap(text: &str, width: u16) -> Vec<String> {
    let w = usize::from(width.max(1));
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for word in text.split(' ') {
        let mut rest: Vec<char> = word.chars().collect();
        loop {
            let n = cur.chars().count();
            let sep = usize::from(n > 0);
            if n + sep + rest.len() <= w {
                if sep == 1 {
                    cur.push(' ');
                }
                cur.extend(rest.iter());
                break;
            }
            if n > 0 {
                out.push(std::mem::take(&mut cur));
                continue;
            }
            out.push(rest[..w].iter().collect());
            rest.drain(..w);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

// durations and stage timings read exactly like `sumi serve`'s console lines
use sumi_server::console::{dur as ms, stage_times};

/// "detect 210ms · ocr 95ms · …" from the engine's timings (in stage order).
fn timings(r: &Row) -> String {
    stage_times(&r.timings_ms)
}

/// The row's one-line status: queued #n / ▶ stage / ✓ total / ✗ error.
fn status(r: &Row) -> String {
    match r.state {
        "queued" => match r.queue_position {
            Some(p) => format!("queued #{p}"),
            None => "queued".into(),
        },
        "running" => format!("▶ {}", r.stage.as_deref().unwrap_or("…")),
        "done" => format!(
            "✓ {}",
            r.timings_ms
                .get("total")
                .map_or_else(String::new, |v| ms(*v))
        ),
        "failed" => format!("✗ {}", r.error.as_deref().unwrap_or("failed")),
        s => s.to_string(),
    }
}

impl Requests {
    fn act(&mut self, a: A, st: &mut State) -> Option<Effect> {
        let srv = st.server.as_ref()?;
        match a {
            A::CopyUrl => clipboard::copy(srv.phone_url(), &st.waker),
            A::CopyToken => clipboard::copy(srv.token.clone(), &st.waker),
            A::Reveal => self.reveal = !self.reveal,
            A::Stop => st.toggle_server(),
            A::Row(i) => {
                self.sel = Some(i);
                let id = st.requests.rows.get(i).map(|r| r.id.clone());
                self.open = if self.open == id { None } else { id };
            }
            A::List => {}
        }
        Some(Effect::Redraw)
    }

    /// The pairing QR to draw (D45): only while the token is revealed (it holds the token), never
    /// with a hidden token, and only when it fits the view's height beside a text column.
    fn qr<'a>(&self, area: Rect, st: &'a State) -> Option<&'a str> {
        let s = st.server.as_ref()?;
        let qr = s.pairing.as_ref()?.qr.as_deref()?;
        let (w, h) = qr_size(qr);
        (self.reveal && s.show_token && area.width >= w + 1 + MIN_TEXT && area.height >= h)
            .then_some(qr)
    }

    /// The pairing line under the address and token (PNG path, or why there is no QR).
    fn hint(&self, st: &State) -> Option<String> {
        let s = st.server.as_ref()?;
        let p = s.pairing.as_ref()?;
        Some(match (&p.png, s.show_token, self.reveal, p.lan) {
            (_, _, _, false) => {
                "no LAN address found: a phone cannot reach this server".to_string()
            }
            (Err(e), _, _, _) => format!("pairing QR unavailable: {e}"),
            (Ok(png), true, true, _) => format!(
                "pair: scan the QR from the phone's translation settings; not legible? open {}",
                png.display()
            ),
            (Ok(png), true, false, _) => format!(
                "pair a phone: Reveal shows the QR, or open {}",
                png.display()
            ),
            (Ok(png), false, _, _) => format!(
                "pairing QR (holds the token, so not shown here): open {}",
                png.display()
            ),
        })
    }

    /// Address and token rows, then the pairing hint wrapped to the width.
    fn header_height(&self, width: u16, st: &State) -> u16 {
        2 + self
            .hint(st)
            .map_or(0, |h| wrap(&h, width.saturating_sub(2)).len() as u16)
    }

    fn draw_header(&mut self, f: &mut Frame, r: Rect, st: &State) {
        let Some(s) = &st.server else { return };
        if let Some(hint) = self.hint(st) {
            let w = r.width.saturating_sub(2);
            for (i, l) in wrap(&hint, w).into_iter().enumerate() {
                let y = r.y + 2 + i as u16;
                if y >= r.bottom() {
                    break;
                }
                line(f, Rect::new(r.x + 1, y, w, 1), Line::styled(l, t::muted()));
            }
        }
        let token = if self.reveal {
            s.token.clone()
        } else {
            "•••••••• set".into()
        };
        let y = r.y;
        let mut x = r.x + 1;
        let head = format!("● {}  ", s.phone_url());
        line(
            f,
            Rect::new(x, y, r.width.saturating_sub(2), 1),
            Line::from(vec![
                Span::styled(head.clone(), Style::default().fg(t::ok())),
                Span::styled(format!("device {}", s.device), t::muted()),
            ]),
        );
        let y2 = y + 1;
        line(
            f,
            Rect::new(x, y2, 7, 1),
            Line::styled("token  ", t::muted()),
        );
        x += 7;
        let tw = super::super::widgets::width(&token).min(r.width / 2);
        line(
            f,
            Rect::new(x, y2, tw, 1),
            Line::styled(clip(&token, tw as usize), t::title()),
        );
        x += tw + 2;
        let cu = labeled("⧉ Copy URL", R, Cmd::CopyUrl);
        let ct = labeled("⧉ Copy token", R, Cmd::CopyToken);
        let rv = labeled(if self.reveal { "Hide" } else { "Reveal" }, R, Cmd::Reveal);
        let sp = labeled("■ Stop server", R, Cmd::Serve);
        for (l, a) in [
            (&cu, A::CopyUrl),
            (&ct, A::CopyToken),
            (&rv, A::Reveal),
            (&sp, A::Stop),
        ] {
            let b = Btn::new(l, a);
            if x + b.width() > r.right() {
                b.hidden(&mut self.ui);
                continue;
            }
            x += b.draw(f, &mut self.ui, x, y2) + 1;
        }
    }

    fn draw_list(&mut self, f: &mut Frame, area: Rect, st: &State) {
        let rows = &st.requests.rows;
        let title = format!("Requests ({})", rows.len());
        let blk = pane(&title, true);
        let inner = blk.inner(area);
        f.render_widget(blk, area);
        self.ui.scroll_region(inner, A::List);
        if rows.is_empty() {
            line(
                f,
                inner,
                Line::styled(
                    "no requests yet — point a client (e.g. Tachiyomi) at the URL above",
                    t::faint(),
                ),
            );
            self.list = Scroll::default();
            return;
        }
        let body = Rect::new(
            inner.x,
            inner.y,
            inner.width.saturating_sub(1),
            inner.height,
        );
        let now = Instant::now();
        let w = body.width as usize;
        let mut fl = Flow::new(body, &mut self.list);
        // newest first
        for i in (0..rows.len()).rev() {
            let r = &rows[i];
            let open = self.open.as_deref() == Some(r.id.as_str());
            let vy = fl.vy();
            if let Some(rr) = fl.next(1) {
                let hot = self.sel == Some(i) || self.ui.hovered(A::Row(i));
                row_bg(f, rr, hot);
                let left = format!(
                    "{} {:<12} {:>6.1}s  ",
                    if open { "▾" } else { "▸" },
                    r.log_key(),
                    r.elapsed(now)
                );
                let st_txt = status(r);
                let rest = w.saturating_sub(left.chars().count() + 26);
                let src = clip(&r.source, rest.max(8));
                // a hot row's background is light: plain title text stays readable on it
                let (dim, faint, state) = if hot {
                    (t::title(), t::title(), t::title())
                } else {
                    (t::muted(), t::faint(), state_style(r))
                };
                let spans = vec![
                    Span::styled(left, dim),
                    Span::styled(format!("{:<26}", clip(&st_txt, 25)), state),
                    Span::styled(src, faint),
                    Span::styled(
                        if r.blocks > 0 {
                            format!("  {} blk", r.blocks)
                        } else {
                            String::new()
                        },
                        faint,
                    ),
                ];
                line(f, rr, Line::from(spans));
                self.ui.focusable(Some(rr), A::Row(i), Some(vy));
            } else {
                self.ui.focusable(None, A::Row(i), Some(vy));
            }
            if open {
                for l in detail(r, w) {
                    if let Some(rr) = fl.next(1) {
                        line(f, rr, l);
                    }
                }
            }
        }
        fl.finish();
        self.ui.bar(f, inner, &self.list, A::List);
    }
}

/// Expanded lines: request, options, timings, events, then this job's log lines.
fn detail(r: &Row, w: usize) -> Vec<Line<'static>> {
    let ind = "    ";
    let kv = |k: &str, v: String| {
        Line::from(vec![
            Span::styled(format!("{ind}{k:<9}"), t::muted()),
            Span::styled(clip(&v, w.saturating_sub(13)), t::title()),
        ])
    };
    let mut out = vec![
        kv("job", r.id.clone()),
        kv("request", r.request_id.clone()),
        kv("options", r.opts.clone()),
    ];
    let tm = timings(r);
    if !tm.is_empty() {
        out.push(kv("timings", tm));
    }
    if let Some(e) = &r.error {
        out.push(Line::from(Span::styled(
            clip(&format!("{ind}error    {e}"), w),
            Style::default().fg(t::warn()),
        )));
    }
    let t0 = r.created;
    for (at, text) in &r.events {
        let dt = at.saturating_duration_since(t0).as_secs_f64();
        out.push(Line::from(vec![
            Span::styled(format!("{ind}+{dt:>6.2}s "), t::faint()),
            Span::styled(
                clip(text, w.saturating_sub(14)),
                Style::default().fg(t::text()),
            ),
        ]));
    }
    let logs = sumi_log::ring()
        .map(|g| g.job(r.log_key()))
        .unwrap_or_default();
    out.push(Line::styled(
        format!("{ind}log ({} lines for this job)", logs.len()),
        t::muted(),
    ));
    for rec in logs.iter().rev().take(LOG_LINES).rev() {
        let lvl = rec.level.as_str();
        let style = match lvl {
            "ERROR" | "WARN" => Style::default().fg(t::warn()),
            _ => t::faint(),
        };
        let fields: String = rec
            .fields
            .iter()
            .map(|(k, v)| format!(" {k}={v}"))
            .collect();
        out.push(Line::styled(
            clip(
                &format!("{ind}{lvl:<5} {} {}{fields}", rec.target, rec.message),
                w,
            ),
            style,
        ));
    }
    out.push(Line::raw(""));
    out
}

impl Layer for Requests {
    fn scope(&self) -> Scope {
        R
    }

    fn title(&self) -> &str {
        "Requests"
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, st: &State) {
        self.ui.begin();
        // the QR (while revealed) takes the right edge at full height; the rest goes left of it
        let mut area = area;
        if let Some(qr) = self.qr(area, st) {
            let (w, h) = qr_size(qr);
            let lines: Vec<Line> = qr
                .lines()
                .map(|l| {
                    Line::styled(
                        l.to_string(),
                        Style::default().fg(Color::White).bg(Color::Black),
                    )
                })
                .collect();
            let x = area.right().saturating_sub(w);
            f.render_widget(Paragraph::new(lines), Rect::new(x, area.y, w, h));
            area.width = area.width.saturating_sub(w + 1);
        }
        let [head, list, foot] = Layout::vertical([
            Constraint::Length(self.header_height(area.width, st)),
            Constraint::Min(0),
            Constraint::Length(1),
        ])
        .areas(area);
        self.draw_header(f, head, st);
        self.draw_list(f, list, st);
        f.render_widget(
            Paragraph::new(clip(
                &format!(
                    " {}",
                    self.ui.hover_tip().unwrap_or_else(|| {
                        "click a row to expand · right-click for actions".into()
                    })
                ),
                foot.width as usize,
            ))
            .style(t::muted()),
            foot,
        );
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect> {
        match c {
            Cmd::CopyUrl => self.act(A::CopyUrl, st),
            Cmd::CopyToken => self.act(A::CopyToken, st),
            Cmd::Reveal => self.act(A::Reveal, st),
            Cmd::Serve => self.act(A::Stop, st),
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, st: &mut State) -> Option<Effect> {
        let n = st.requests.rows.len();
        if n == 0 {
            return None;
        }
        // rows are drawn newest first: Down moves to an older (lower) index
        let cur = self.sel.unwrap_or(n - 1).min(n - 1);
        let next = match k.code {
            KeyCode::Up => (cur + 1).min(n - 1),
            KeyCode::Down => cur.saturating_sub(1),
            KeyCode::Home => n - 1,
            KeyCode::End => 0,
            KeyCode::Right | KeyCode::Left => {
                let id = st.requests.rows[cur].id.clone();
                self.open = (k.code == KeyCode::Right).then_some(id);
                return Some(Effect::Redraw);
            }
            _ => return None,
        };
        self.sel = Some(next);
        self.ui.focus = Some(A::Row(next));
        Some(Effect::Redraw)
    }

    fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect> {
        if let Some(op) = self.ui.scroll_op(&m) {
            let s = match op.target() {
                Some(A::List) => &mut self.list,
                _ => return None,
            };
            let moved = op.apply(s, 2);
            return moved.then_some(Effect::Redraw);
        }
        match m.kind {
            MouseEventKind::Moved => self.ui.hover_at(m.column, m.row).then_some(Effect::Redraw),
            MouseEventKind::Down(MouseButton::Left) => {
                let a = self.ui.at(m.column, m.row)?;
                self.ui.focus = Some(a);
                self.act(a, st)
            }
            MouseEventKind::Down(MouseButton::Right) => {
                let A::Row(i) = self.ui.at(m.column, m.row)? else {
                    return None;
                };
                let r = st.requests.rows.get(i)?;
                self.sel = Some(i);
                let live = !matches!(r.state, "done" | "failed" | "cancelled");
                let mut items = vec![
                    Entry::new("Copy job id", Do::Copy(r.id.clone())),
                    Entry::new("Copy request id", Do::Copy(r.request_id.clone()))
                        .enabled(!r.request_id.is_empty()),
                    Entry::new("Copy source", Do::Copy(r.source.clone())),
                ];
                if let Some(e) = &r.error {
                    items.push(Entry::new("Copy error", Do::Copy(e.clone())));
                }
                items.push(Entry::new("Cancel job", Do::CancelJob(r.id.clone())).enabled(live));
                Some(Effect::Open(Box::new(Menu::new(
                    (m.column, m.row),
                    format!("job {}", r.log_key()),
                    items,
                ))))
            }
            _ => None,
        }
    }

    fn focus(&mut self, back: bool) -> bool {
        self.ui.cycle(back)
    }

    fn activate(&mut self, st: &mut State) -> Option<Effect> {
        let a = self.ui.focus?;
        self.act(a, st)
    }
}
