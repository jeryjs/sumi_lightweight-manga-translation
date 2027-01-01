//! Status tab (D40): what this sumi runs on and how it is doing. Panels: System (device, runtime,
//! the loaded engine, live VRAM and RAM gauges with a short trend), Models (the preset and the
//! model per stage, installed or not), Engine (queue, batch, throughput, stage timings, blob
//! cache) and the request history of the API server started from this TUI. The gauges come from
//! the sysinfo sampler, which runs only while this tab is shown; nothing here blocks the UI
//! thread. Three columns from 140 cells, two from 76, one below.

use super::super::toast::Kind;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use sumi::models::{self, ModelStatus, Need};

use super::super::commands::{Cmd, Scope, labeled};
use super::super::overlays::select::Select;
use super::super::server::Row;
use super::super::shell::{Effect, Layer, Waker};
use super::super::state::{DEVICES, State};
use super::super::sysinfo::{History, Sampler};
use super::super::theme as t;
use super::super::widgets::{
    Btn, Flow, Scroll, Ui, chip, chip_width, clip, line, pane, row_bg, width,
};

const S: Scope = Scope::Status;
/// label column of every panel line
const LW: usize = 10;
/// panel heights (borders included)
const SYS_H: u16 = 9;
const ENG_H: u16 = 8;
/// rows left for the request history before the top panels shrink
const HIST_MIN: u16 = 4;
/// finished requests counted for the rate
const WINDOW: Duration = Duration::from_secs(600);
/// finished requests averaged for the stage timings
const RECENT: usize = 20;
const STAGES: [&str; 7] = [
    "prepare",
    "detect",
    "ocr",
    "translate",
    "inpaint",
    "letter",
    "sfx",
];

#[derive(Debug, Clone, Copy, PartialEq)]
enum P {
    System,
    Models,
    Engine,
    History,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    /// hover target of a whole panel (accent border)
    Panel(P),
    Live,
    Models,
    Choose,
    Serve,
    /// index into st.requests.rows
    Row(usize),
    History,
}

pub struct Status {
    ui: Ui<A>,
    sampler: Option<Sampler>,
    hist: Scroll,
    /// selected request (job id: stays put while rows are added)
    sel: Option<String>,
}

// ---------------------------------------------------------------- text helpers

fn txt(s: impl Into<String>) -> Span<'static> {
    Span::styled(s.into(), Style::default().fg(t::text()))
}

fn dim(s: impl Into<String>) -> Span<'static> {
    Span::styled(s.into(), t::muted())
}

fn good(s: impl Into<String>) -> Span<'static> {
    Span::styled(s.into(), Style::default().fg(t::ok()))
}

fn bad(s: impl Into<String>) -> Span<'static> {
    Span::styled(
        s.into(),
        Style::default().fg(t::warn()).add_modifier(Modifier::BOLD),
    )
}

/// "label     value…"
fn kv(k: &str, parts: Vec<Span<'static>>) -> Line<'static> {
    let mut s = vec![dim(format!("{k:<w$}", w = LW))];
    s.extend(parts);
    Line::from(s)
}

fn gb(mib: u64) -> String {
    format!("{:.1}", mib as f64 / 1024.0)
}

fn human(b: u64) -> String {
    const K: f64 = 1024.0;
    let f = b as f64;
    if f >= K * K * K {
        format!("{:.1} GB", f / K / K / K)
    } else if f >= K * K {
        format!("{:.0} MB", f / K / K)
    } else if f >= K {
        format!("{:.0} KB", f / K)
    } else {
        format!("{b} B")
    }
}

// durations read like `sumi serve`'s console
use sumi_server::console::dur as ms;

/// Gauge colour by fill.
fn level(frac: f64) -> Color {
    if frac >= 0.9 {
        t::warn()
    } else if frac >= 0.75 {
        t::secondary()
    } else {
        t::ok()
    }
}

/// Bar cells left in a line of width w after the label and the suffix (0: no bar).
fn room(w: u16, suffix: &str) -> usize {
    let r = usize::from(w).saturating_sub(LW + 1 + usize::from(width(suffix)));
    if r >= 4 { r } else { 0 }
}

/// "VRAM      ████████░░░░░░ 4.0/11.9 GB · 34%"
fn gauge(k: &str, used: u64, total: u64, suffix: &str, room: usize) -> Line<'static> {
    let frac = if total == 0 {
        0.0
    } else {
        (used as f64 / total as f64).clamp(0.0, 1.0)
    };
    let mut s = vec![dim(format!("{k:<w$}", w = LW))];
    if room > 0 {
        let fill = (frac * room as f64).round() as usize;
        s.push(Span::styled(
            "█".repeat(fill),
            Style::default().fg(level(frac)),
        ));
        s.push(Span::styled("░".repeat(room - fill), t::faint()));
        s.push(Span::raw(" "));
    }
    s.push(txt(suffix.to_string()));
    Line::from(s)
}

/// The last n samples as block characters (right-aligned), scaled to max.
fn spark(v: &VecDeque<u64>, max: u64, n: usize) -> String {
    const B: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let take = v.len().min(n);
    let max = max.max(1);
    let mut s = " ".repeat(n - take);
    s.extend(v.iter().skip(v.len() - take).map(|x| {
        let x = (*x).min(max);
        B[((x * 7 + max / 2) / max) as usize]
    }));
    s
}

/// Trend under a gauge: aligned with its bar.
fn trend(v: &VecDeque<u64>, max: u64, room: usize) -> Line<'static> {
    let mut s = vec![Span::raw(" ".repeat(LW))];
    if room > 0 {
        s.push(Span::styled(spark(v, max, room), t::secondary_style()));
        s.push(dim(format!(" {}s", v.len().min(room))));
    }
    Line::from(s)
}

/// Drop optional lines (last first), then cut, until the lines fit room rows.
fn fit<T>(v: &mut Vec<(bool, T)>, room: usize) {
    while v.len() > room {
        match v.iter().rposition(|(opt, _)| *opt) {
            Some(i) => {
                v.remove(i);
            }
            None => v.truncate(room),
        }
    }
}

/// Cut a line to w cells, ending in `…` when anything was cut.
fn clip_line(l: Line<'static>, w: usize) -> Line<'static> {
    if l.width() <= w {
        return l;
    }
    let mut out = Vec::new();
    let mut used = 0;
    for s in l.spans {
        let sw = s.width();
        if used + sw < w {
            used += sw;
            out.push(s);
            continue;
        }
        // the trailing space forces the ellipsis when this span alone would fit exactly
        out.push(Span::styled(
            clip(&format!("{} ", s.content), w - used),
            s.style,
        ));
        break;
    }
    Line::from(out)
}

fn draw_lines(f: &mut Frame, area: Rect, mut v: Vec<(bool, Line<'static>)>) {
    fit(&mut v, usize::from(area.height));
    for (i, (_, l)) in v.into_iter().enumerate() {
        let r = Rect::new(area.x, area.y + i as u16, area.width, 1);
        line(f, r, clip_line(l, usize::from(area.width)));
    }
}

// ---------------------------------------------------------------- request stats

fn total_ms(r: &Row) -> f64 {
    r.timings_ms.get("total").copied().unwrap_or_else(|| {
        r.ended
            .map_or(0.0, |e| e.duration_since(r.created).as_secs_f64() * 1000.0)
    })
}

/// (pages per minute over the last WINDOW, median total ms, last total ms) of finished requests.
fn throughput(rows: &[Row], now: Instant) -> Option<(f64, f64, f64)> {
    let mut done: Vec<(Instant, f64, Instant)> = rows
        .iter()
        .filter(|r| r.state == "done")
        .filter_map(|r| Some((r.ended?, total_ms(r), r.created)))
        .collect();
    if done.is_empty() {
        return None;
    }
    done.sort_by_key(|d| d.0);
    let last = done.last()?.1;
    let recent: Vec<_> = done
        .iter()
        .filter(|d| now.duration_since(d.0) <= WINDOW)
        .collect();
    let rate = match recent.iter().map(|d| d.2).min() {
        Some(first) => {
            recent.len() as f64 * 60.0 / now.duration_since(first).as_secs_f64().max(1.0)
        }
        None => 0.0,
    };
    let mut tot: Vec<f64> = done.iter().map(|d| d.1).collect();
    tot.sort_by(f64::total_cmp);
    Some((rate, tot[tot.len() / 2], last))
}

/// "detect 210ms · ocr 95ms · …": mean per stage over the last n finished requests.
fn stage_avgs(rows: &[Row], n: usize) -> String {
    let recent: Vec<&Row> = rows
        .iter()
        .rev()
        .filter(|r| r.state == "done")
        .take(n)
        .collect();
    STAGES
        .iter()
        .filter_map(|k| {
            let v: Vec<f64> = recent
                .iter()
                .filter_map(|r| r.timings_ms.get(*k).copied())
                .collect();
            (!v.is_empty()).then(|| format!("{k} {}", ms(v.iter().sum::<f64>() / v.len() as f64)))
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

/// hot: the row sits on the selection background, where muted / faint text would vanish.
fn row_line(r: &Row, now: Instant, w: u16, hot: bool) -> Line<'static> {
    let (icon, st) = match r.state {
        "done" => ("✓", Style::default().fg(t::ok())),
        "failed" => (
            "✗",
            Style::default().fg(t::warn()).add_modifier(Modifier::BOLD),
        ),
        "cancelled" => ("⊘", t::faint()),
        "running" => ("▶", t::accent()),
        _ => ("…", t::muted()),
    };
    let what = match (r.state, &r.stage, r.queue_position) {
        ("running", Some(s), _) => s.clone(),
        (_, _, Some(p)) if !matches!(r.state, "done" | "failed" | "cancelled") => {
            format!("queued #{p}")
        }
        (s, _, _) => s.to_string(),
    };
    let id = r.id.get(..12).unwrap_or(&r.id).to_string();
    let mid = format!(
        "  {what:<10} {:>7}  {:>3} blk  ",
        format!("{:.1}s", r.elapsed(now)),
        r.blocks
    );
    let used = 3 + width(&id) + width(&mid);
    let src = clip(&r.source, usize::from(w.saturating_sub(used)));
    let l = Line::from(vec![
        Span::styled(format!(" {icon} "), st),
        txt(id),
        dim(mid),
        Span::styled(src, t::faint()),
    ]);
    if hot {
        let fg = Style::default().fg(t::text());
        Line::from(
            l.spans
                .into_iter()
                .map(|sp| sp.patch_style(fg))
                .collect::<Vec<_>>(),
        )
    } else {
        l
    }
}

// ---------------------------------------------------------------- the view

impl Status {
    pub fn new(waker: &Waker) -> Self {
        Self {
            ui: Ui::default(),
            sampler: Sampler::start(waker.clone()).ok(),
            hist: Scroll::default(),
            sel: None,
        }
    }

    fn waiting(&self) -> &'static str {
        match &self.sampler {
            None => "sampler unavailable",
            Some(s) if !s.live() => "paused",
            Some(_) => "sampling…",
        }
    }

    fn panel(&mut self, f: &mut Frame, r: Rect, title: &str, p: P) -> Rect {
        let blk = pane(title, self.ui.hovered(A::Panel(p)));
        let inner = blk.inner(r);
        f.render_widget(blk, r);
        self.ui.hit(r, A::Panel(p));
        inner
    }

    /// A button that ends before right; kept in the focus ring but not drawn when it does not fit.
    fn button(&mut self, f: &mut Frame, b: Btn<'_, A>, x: u16, y: u16, right: u16) -> u16 {
        if x.saturating_add(b.width()) > right {
            b.hidden(&mut self.ui);
            return 0;
        }
        b.draw(f, &mut self.ui, x, y) + 1
    }

    fn draw_system(&mut self, f: &mut Frame, r: Rect, st: &State, h: &History) {
        let inner = self.panel(f, r, "System", P::System);
        let w = inner.width;
        let gpus = match &st.gpus {
            None => "probing…".to_string(),
            Some(g) if g.is_empty() => "no NVIDIA GPU".to_string(),
            Some(g) => g.join(", "),
        };
        let mark = |on: bool| if on { good("✓") } else { bad("✗") };
        let engine = match st.server.as_ref() {
            Some(s) if s.running() => format!("API server · {}", s.device),
            Some(_) => "API server starting / stopping…".to_string(),
            None => st.loaded.as_ref().map_or_else(
                || "not loaded (loads with the first batch)".to_string(),
                |d| format!("loaded · {d}"),
            ),
        };
        let mut v = vec![
            (
                false,
                kv(
                    "device",
                    vec![txt(DEVICES[st.device]), dim(format!(" · {gpus}"))],
                ),
            ),
            (
                true,
                kv(
                    "runtime",
                    vec![
                        txt("ONNX Runtime "),
                        mark(st.ort.is_some()),
                        txt("  CUDA "),
                        mark(st.cuda),
                    ],
                ),
            ),
            (false, kv("engine", vec![txt(engine)])),
        ];
        match (h.gpu, h.no_gpu) {
            (Some(g), _) => {
                let suf = format!(
                    "{}/{} GB{}",
                    gb(g.used_mib),
                    gb(g.total_mib),
                    g.util.map_or(String::new(), |u| format!(" · {u}%"))
                );
                let room = room(w, &suf);
                v.push((false, gauge("VRAM", g.used_mib, g.total_mib, &suf, room)));
                v.push((true, trend(&h.vram, g.total_mib, room)));
            }
            (None, true) => v.push((
                false,
                kv("VRAM", vec![dim("no NVIDIA GPU visible (nvidia-smi)")]),
            )),
            (None, false) => v.push((false, kv("VRAM", vec![dim(self.waiting())]))),
        }
        match h.ram {
            Some(r) => {
                let base = format!("{}/{} GB", gb(r.used_mib()), gb(r.total_mib));
                let full = match h.rss_mib {
                    Some(m) => format!("{base} · sumi {}", human(m << 20)),
                    None => base.clone(),
                };
                // narrow: keep the bar, drop sumi's own share
                let suf = if room(w, &full) > 0 { full } else { base };
                let room = room(w, &suf);
                v.push((false, gauge("RAM", r.used_mib(), r.total_mib, &suf, room)));
                v.push((true, trend(&h.ram_used, r.total_mib, room)));
            }
            None => v.push((false, kv("RAM", vec![dim(self.waiting())]))),
        }
        draw_lines(f, inner, v);
    }

    fn draw_models(&mut self, f: &mut Frame, r: Rect, st: &State) {
        let (tier, why) = models::preset(&st.opts);
        let how = if matches!(st.opts.tier.as_str(), "auto" | "manual") {
            "auto"
        } else {
            "set"
        };
        let title = format!("Models · {} ({how})", tier.as_str());
        let inner = self.panel(f, r, &title, P::Models);
        let [list, btns] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).areas(inner);
        let mut used: Vec<&ModelStatus> = st
            .models
            .iter()
            .filter(|m| m.need != Need::Unused)
            .collect();
        used.sort_by_key(|m| m.model.stage);
        let mut v: Vec<(bool, Line<'static>)> = used
            .iter()
            .map(|m| {
                let opt = m.need == Need::Optional;
                let mut s = vec![
                    if opt {
                        dim(m.model.id.clone())
                    } else {
                        txt(m.model.id.clone())
                    },
                    Span::raw(" "),
                ];
                s.push(if m.present {
                    good("✓")
                } else if opt {
                    dim("not installed")
                } else {
                    bad("✗ missing")
                });
                if opt {
                    s.push(dim(" · optional"));
                }
                (opt, kv(m.model.stage.as_str(), s))
            })
            .collect();
        if !sumi::engine::local_translate(&st.opts) {
            let (d, _) = super::super::overlays::translator::summary(st);
            v.push((false, kv("translate", vec![txt(d)])));
        }
        if v.is_empty() {
            v.push((
                false,
                kv(
                    "",
                    vec![dim("no model selection: check [models] in sumi.toml")],
                ),
            ));
        }
        v.push((true, kv("why", vec![dim(why)])));
        draw_lines(f, list, v);
        let right = btns.right();
        let ml = labeled("Models…", S, Cmd::Models);
        let x = btns.x + self.button(f, Btn::new(&ml, A::Models), btns.x, btns.y, right);
        let cl = labeled("Choose…", S, Cmd::ChooseModels);
        self.button(f, Btn::new(&cl, A::Choose), x, btns.y, right);
    }

    fn draw_engine(&mut self, f: &mut Frame, r: Rect, st: &State, now: Instant) {
        let inner = self.panel(f, r, "Engine", P::Engine);
        let [list, btns] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).areas(inner);
        let rows = &st.requests.rows;
        let srv = st.server.as_ref().and_then(|s| s.state());
        let mut v = Vec::new();
        let running = rows.iter().filter(|r| r.state == "running").count();
        let queue = match srv {
            Some(s) => {
                let q = s.queue().map_or(0, |q| q.queued());
                vec![
                    txt(format!("{running} running · {q} waiting")),
                    dim(format!(" · max {}", s.settings.queue_max)),
                ]
            }
            None if st.running() => vec![txt("local engine · batch running")],
            None => vec![dim("idle")],
        };
        v.push((false, kv("queue", queue)));
        match &st.batch {
            Some(b) => {
                let n = b.pages.len();
                let done: Vec<f64> = b.pages.iter().filter_map(|p| p.done).collect();
                let failed = b.pages.iter().filter(|p| p.error.is_some()).count();
                let mut s = vec![txt(format!("{}/{n} pages", done.len()))];
                if failed > 0 {
                    s.push(bad(format!(" · {failed} failed")));
                }
                if !done.is_empty() {
                    s.push(dim(format!(
                        " · {:.1}s/page",
                        done.iter().sum::<f64>() / done.len() as f64
                    )));
                }
                if b.finished {
                    s.push(dim(" · finished"));
                } else if let Some(p) = b
                    .pages
                    .iter()
                    .find(|p| p.stage.is_some() && p.done.is_none() && p.error.is_none())
                {
                    s.push(Span::styled(
                        format!(" · {} {}", p.name, p.stage.unwrap_or("")),
                        t::accent(),
                    ));
                }
                v.push((false, kv("batch", s)));
            }
            None => v.push((true, kv("batch", vec![dim("none yet")]))),
        }
        if srv.is_some() || !rows.is_empty() {
            let rate = match throughput(rows, now) {
                Some((pm, p50, last)) => vec![
                    txt(format!("{pm:.1} pages/min")),
                    dim(format!(" · p50 {} · last {}", ms(p50), ms(last))),
                ],
                None => vec![dim("no finished requests yet")],
            };
            v.push((false, kv("rate", rate)));
            let avg = stage_avgs(rows, RECENT);
            if !avg.is_empty() {
                v.push((true, kv("stages", vec![dim(avg)])));
            }
        }
        match srv {
            Some(s) => {
                let (n, bytes, cap) = s.blobs.usage();
                if cap > 0 {
                    let suf = format!("{}/{} · {n} blobs", human(bytes), human(cap));
                    let room = room(list.width, &suf);
                    v.push((false, gauge("cache", bytes >> 20, cap >> 20, &suf, room)));
                } else {
                    v.push((
                        false,
                        kv(
                            "cache",
                            vec![txt(format!("{} · {n} blobs · no cap", human(bytes)))],
                        ),
                    ));
                }
            }
            None => v.push((
                true,
                kv("cache", vec![dim("API server blob cache (server off)")]),
            )),
        }
        draw_lines(f, list, v);
        let (label, on, primary) = match st.server.as_ref() {
            Some(s) if s.running() => (labeled("■ Stop server", S, Cmd::Serve), true, false),
            Some(_) => ("◌ server …".to_string(), false, false),
            None => (labeled("◎ Serve API", S, Cmd::Serve), !st.running(), true),
        };
        let b = Btn::new(&label, A::Serve).enabled(on).primary(primary);
        let x = btns.x + self.button(f, b, btns.x, btns.y, btns.right());
        // the URL only when it fits whole (the status line and the Requests tab carry it otherwise)
        if let Some(s) = st.server.as_ref().filter(|s| s.running())
            && let url = s.phone_url()
            && x + width(&url) <= btns.right()
        {
            let r = Rect::new(x, btns.y, width(&url), 1);
            line(f, r, Line::from(good(url)));
        }
    }

    fn draw_history(&mut self, f: &mut Frame, r: Rect, st: &State, now: Instant) {
        let rows = &st.requests.rows;
        let title = match st.server.as_ref() {
            Some(s) if s.running() => format!("Request history ({}) · newest first", rows.len()),
            Some(_) => format!("Request history ({})", rows.len()),
            None if rows.is_empty() => "Request history".to_string(),
            None => format!("Request history ({}) · server stopped", rows.len()),
        };
        let inner = self.panel(f, r, &title, P::History);
        if rows.is_empty() {
            let msg = if st.server.is_some() {
                "no requests yet: API jobs appear here as they arrive"
            } else {
                "the API server is off: start it with Serve API (s) to see its requests here"
            };
            line(
                f,
                Rect::new(inner.x, inner.y, inner.width, inner.height.min(1)),
                Line::from(dim(format!(" {msg}"))),
            );
            return;
        }
        let sel = self
            .sel
            .as_ref()
            .and_then(|id| rows.iter().position(|x| &x.id == id));
        let detail_h = match (sel.is_some(), inner.height) {
            (false, _) | (true, 0..=1) => 0,
            (true, 2..=4) => 1,
            _ => 2,
        };
        let [list, detail] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(detail_h)]).areas(inner);
        self.ui.scroll_region(list, A::History);
        let body = Rect {
            width: list.width.saturating_sub(1),
            ..list
        };
        let mut fl = Flow::new(body, &mut self.hist);
        for i in (0..rows.len()).rev() {
            let vy = fl.vy();
            let a = A::Row(i);
            match fl.next(1) {
                Some(rr) => {
                    let hot = sel == Some(i) || self.ui.hovered(a) || self.ui.focused(a);
                    row_bg(f, rr, hot);
                    line(f, rr, row_line(&rows[i], now, rr.width, hot));
                    self.ui.focusable(Some(rr), a, Some(vy));
                }
                None => self.ui.focusable(None, a, Some(vy)),
            }
        }
        fl.finish();
        self.ui.bar(f, list, &self.hist, A::History);
        if let Some(i) = sel
            && detail.height > 0
        {
            let r = &rows[i];
            let mut tim: Vec<String> = STAGES
                .iter()
                .filter_map(|k| r.timings_ms.get(*k).map(|v| format!("{k} {}", ms(*v))))
                .collect();
            if let Some(v) = r.timings_ms.get("total") {
                tim.push(format!("total {}", ms(*v)));
            }
            let l1 = kv(
                "timings",
                vec![txt(if tim.is_empty() {
                    "—".to_string()
                } else {
                    tim.join(" · ")
                })],
            );
            let l2 = match &r.error {
                Some(e) => kv("error", vec![bad(e.clone())]),
                None => kv("options", vec![dim(r.opts.clone())]),
            };
            line(f, Rect::new(detail.x, detail.y, detail.width, 1), l1);
            if detail.height > 1 {
                line(f, Rect::new(detail.x, detail.y + 1, detail.width, 1), l2);
            }
        }
    }

    fn draw_foot(&mut self, f: &mut Frame, foot: Rect) {
        let live = self.sampler.as_ref().is_some_and(Sampler::live);
        let label = labeled(if live { "live" } else { "paused" }, S, Cmd::StatusLive);
        let cw = if self.sampler.is_some() {
            chip_width(&label)
        } else {
            0
        };
        let [msg, ch] =
            Layout::horizontal([Constraint::Min(0), Constraint::Length(cw)]).areas(foot);
        f.render_widget(
            Paragraph::new(clip(
                &format!(" {}", self.ui.hover_tip().unwrap_or_default()),
                usize::from(msg.width),
            ))
            .style(t::muted()),
            msg,
        );
        if cw > 0 {
            chip(f, &mut self.ui, (ch.x, ch.y), &label, live, A::Live, None);
        }
    }

    fn act(&mut self, a: A, st: &mut State) -> Option<Effect> {
        match a {
            A::Live => {
                let live = self.sampler.as_ref()?.toggle();
                st.say(
                    Kind::Info,
                    if live {
                        "live gauges on"
                    } else {
                        "live gauges paused"
                    },
                );
                Some(Effect::Redraw)
            }
            A::Models => Some(Effect::Open(Box::new(Select::manage(st)))),
            A::Choose => Some(Effect::Open(Box::new(Select::open(st)))),
            A::Serve => {
                st.toggle_server();
                Some(Effect::Redraw)
            }
            A::Row(i) => {
                let id = st.requests.rows.get(i)?.id.clone();
                self.sel = (self.sel.as_deref() != Some(id.as_str())).then_some(id);
                Some(Effect::Redraw)
            }
            A::Panel(_) | A::History => None,
        }
    }
}

impl Layer for Status {
    fn scope(&self) -> Scope {
        S
    }

    fn title(&self) -> &str {
        "Status"
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, st: &State) {
        self.ui.begin();
        let now = Instant::now();
        let h = self
            .sampler
            .as_ref()
            .map(Sampler::history)
            .unwrap_or_default();
        let [body, foot] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).areas(area);
        let shown = st.models.iter().filter(|m| m.need != Need::Unused).count()
            + usize::from(!sumi::engine::local_translate(&st.opts));
        let mod_h = shown.max(1) as u16 + 4;
        let (wide, mid) = (body.width >= 140, body.width >= 76);
        let want = if wide {
            SYS_H.max(ENG_H).max(mod_h)
        } else if mid {
            (SYS_H + ENG_H).max(mod_h)
        } else {
            SYS_H + ENG_H + mod_h
        };
        let mut top_h = want.min(body.height.saturating_sub(HIST_MIN));
        if top_h < 6 {
            top_h = body.height;
        }
        let [top, rest] =
            Layout::vertical([Constraint::Length(top_h), Constraint::Min(0)]).areas(body);
        if wide {
            let [a, b, c] = Layout::horizontal([
                Constraint::Ratio(1, 3),
                Constraint::Ratio(1, 3),
                Constraint::Ratio(1, 3),
            ])
            .areas(top);
            self.draw_system(f, a, st, &h);
            self.draw_models(f, b, st);
            self.draw_engine(f, c, st, now);
        } else if mid {
            let [l, r] =
                Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)])
                    .areas(top);
            let [a, b] = Layout::vertical([Constraint::Length(SYS_H), Constraint::Min(0)]).areas(l);
            self.draw_system(f, a, st, &h);
            self.draw_engine(f, b, st, now);
            self.draw_models(f, r, st);
        } else {
            let [a, b, c] = Layout::vertical([
                Constraint::Length(SYS_H),
                Constraint::Length(ENG_H),
                Constraint::Min(0),
            ])
            .areas(top);
            self.draw_system(f, a, st, &h);
            self.draw_engine(f, b, st, now);
            self.draw_models(f, c, st);
        }
        if rest.height >= 3 {
            self.draw_history(f, rest, st, now);
        }
        self.draw_foot(f, foot);
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect> {
        match c {
            Cmd::Models => self.act(A::Models, st),
            Cmd::ChooseModels => self.act(A::Choose, st),
            Cmd::Translator => Some(Effect::Open(Box::new(
                super::super::overlays::translator::Translator::open(st),
            ))),
            Cmd::Serve => self.act(A::Serve, st),
            Cmd::StatusLive => self.act(A::Live, st),
            Cmd::Quit if !st.running() => Some(Effect::Quit),
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, st: &mut State) -> Option<Effect> {
        if k.code == KeyCode::Esc {
            return self.sel.take().map(|_| Effect::Redraw);
        }
        let rows = &st.requests.rows;
        let n = rows.len();
        if n == 0 {
            return None;
        }
        // drawn newest first: Up moves to a newer (higher) index
        let cur = self
            .sel
            .as_ref()
            .and_then(|id| rows.iter().position(|r| &r.id == id))
            .unwrap_or(n - 1);
        let next = match k.code {
            KeyCode::Up => (cur + 1).min(n - 1),
            KeyCode::Down => cur.saturating_sub(1),
            KeyCode::Home => n - 1,
            KeyCode::End => 0,
            _ => return None,
        };
        self.sel = Some(rows[next].id.clone());
        self.ui.focus = Some(A::Row(next));
        self.hist.reveal((n - 1 - next) as u16, 1);
        Some(Effect::Redraw)
    }

    fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect> {
        if let Some(op) = self.ui.scroll_op(&m) {
            let s = match op.target() {
                Some(A::History) => &mut self.hist,
                _ => return None,
            };
            let moved = op.apply(s, 2);
            return moved.then_some(Effect::Redraw);
        }
        match m.kind {
            MouseEventKind::Moved => self.ui.hover_at(m.column, m.row).then_some(Effect::Redraw),
            MouseEventKind::Down(MouseButton::Left) => {
                let a = self.ui.at(m.column, m.row)?;
                if !matches!(a, A::Panel(_)) {
                    self.ui.focus = Some(a);
                }
                self.act(a, st)
            }
            _ => None,
        }
    }

    fn focus(&mut self, back: bool) -> bool {
        let moved = self.ui.cycle(back);
        if let Some(vy) = self.ui.focused_vy() {
            self.hist.reveal(vy, 1);
        }
        moved
    }

    fn activate(&mut self, st: &mut State) -> Option<Effect> {
        let a = self.ui.focus?;
        self.act(a, st)
    }

    fn shown(&mut self, on: bool) {
        if let Some(s) = &self.sampler {
            s.set_visible(on);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn row(
        id: &str,
        state: &'static str,
        created: Instant,
        ended: Option<Instant>,
        total: Option<f64>,
    ) -> Row {
        let mut timings_ms = BTreeMap::new();
        if let Some(v) = total {
            timings_ms.insert("total".to_string(), v);
            timings_ms.insert("detect".to_string(), v / 4.0);
        }
        Row {
            id: id.into(),
            request_id: String::new(),
            created,
            source: "upload".into(),
            opts: String::new(),
            state,
            stage: None,
            queue_position: None,
            blocks: 0,
            patches: 0,
            timings_ms,
            error: None,
            started: None,
            ended,
            evicted: false,
            events: Vec::new(),
        }
    }

    fn rows(now: Instant) -> Vec<Row> {
        let t0 = now.checked_sub(Duration::from_secs(60)).expect("instant");
        let s = Duration::from_secs;
        vec![
            row("a", "done", t0, Some(t0 + s(10)), Some(1000.0)),
            row("b", "done", t0 + s(10), Some(t0 + s(20)), Some(3000.0)),
            row("c", "done", t0 + s(20), Some(t0 + s(30)), Some(2000.0)),
            row("d", "running", t0 + s(30), None, None),
            row("e", "failed", t0 + s(40), Some(t0 + s(41)), None),
        ]
    }

    #[test]
    fn throughput_rate_median_and_last() {
        let now = Instant::now();
        let r = rows(now);
        let (rate, p50, last) = throughput(&r, now).expect("some");
        assert!((rate - 3.0).abs() < 0.01, "3 pages in 60 s: {rate}");
        assert_eq!(p50, 2000.0);
        assert_eq!(last, 2000.0);
        assert!(throughput(&r[3..], now).is_none());
    }

    #[test]
    fn stage_means_over_recent_requests() {
        let r = rows(Instant::now());
        assert_eq!(stage_avgs(&r, 20), "detect 500ms");
        assert_eq!(stage_avgs(&r, 2), "detect 625ms");
        assert_eq!(stage_avgs(&r[3..], 20), "");
    }

    #[test]
    fn fit_drops_optional_lines_first() {
        let base = vec![(false, 1), (true, 2), (false, 3), (true, 4)];
        let mut v = base.clone();
        fit(&mut v, 3);
        assert_eq!(v, [(false, 1), (true, 2), (false, 3)]);
        let mut v = base.clone();
        fit(&mut v, 2);
        assert_eq!(v, [(false, 1), (false, 3)]);
        let mut v = base;
        fit(&mut v, 1);
        assert_eq!(v, [(false, 1)]);
    }

    #[test]
    fn spark_and_gauge_shapes() {
        let v: VecDeque<u64> = [0, 50, 100].into_iter().collect();
        assert_eq!(spark(&v, 100, 5), "  ▁▅█");
        assert_eq!(spark(&v, 100, 2), "▅█");
        let suf = "x";
        let r = room(20, suf);
        assert_eq!(r, 8);
        let g = gauge("VRAM", 50, 100, suf, r);
        assert_eq!(g.width(), 20);
        assert_eq!(room(14, suf), 0, "no bar below 4 cells");
    }

    #[test]
    fn lines_are_cut_with_an_ellipsis() {
        let l = Line::from(vec![Span::raw("abc"), Span::raw("defgh")]);
        let s = |l: Line| {
            l.spans
                .iter()
                .map(|s| s.content.to_string())
                .collect::<String>()
        };
        assert_eq!(s(clip_line(l.clone(), 8)), "abcdefgh");
        assert_eq!(s(clip_line(l.clone(), 6)), "abcde…");
        assert_eq!(s(clip_line(l.clone(), 3)), "ab…");
        assert_eq!(clip_line(l, 5).width(), 5);
    }
}
