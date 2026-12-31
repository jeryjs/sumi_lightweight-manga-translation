//! Logs view: every record of the sumi-log ring, live. Level chips filter the view and change
//! the runtime level (reload handle) at the same time; target and job filters (type a target,
//! cycle the job chip, or click a row's target / job cell), case-insensitive search with
//! highlights, follow mode (stays at the newest record; scrolling up leaves it, scrolling to the
//! bottom, End or `f` resumes it), click a record to select it (its full text shows below),
//! copy it (`y`, the Copy button or a right-click), and a scrollbar that can be clicked or
//! dragged. New records arrive through a [Watch] that wakes the UI at most 10 times a second
//! while the tab is shown and once a second while hidden.

use super::super::toast::Kind;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use sumi_log::watch::Watch;
use sumi_log::{Format, JobKey, LevelFilter, LogRecord, Plain, RING_CAPACITY, Ring, Source};
use tracing::Level;

use super::super::clipboard;
use super::super::commands::{Cmd, Scope, labeled};
use super::super::overlays::menu::{Do, Entry, Menu};
use super::super::shell::{Effect, Layer, Msg, Waker};
use super::super::state::State;
use super::super::theme as t;
use super::super::widgets::text_input::{Edit, TextInput};
use super::super::widgets::{Btn, Scroll, Ui, chip, chip_width, clip, line, pane, row_bg, width};

const L: Scope = Scope::Logs;
const LEVELS: [LevelFilter; 5] = [
    LevelFilter::ERROR,
    LevelFilter::WARN,
    LevelFilter::INFO,
    LevelFilter::DEBUG,
    LevelFilter::TRACE,
];
const NAMES: [&str; 5] = ["error", "warn", "info", "debug", "trace"];
/// Wake-up interval of the watch while the tab is shown / hidden.
const SHOWN: Duration = Duration::from_millis(100);
const HIDDEN: Duration = Duration::from_secs(1);
/// Longest field value shown on a row (the detail pane has all of it).
const FIELD_MAX: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    Level(usize),
    Follow,
    Job,
    Search,
    Target,
    Copy,
    Clear,
    Row(u64),
    TargetOf(u64),
    JobOf(u64),
    Newer,
    List,
    Detail,
}

pub struct Logs {
    ring: Option<Arc<Ring>>,
    watch: Option<Watch>,
    /// local copy of the ring, oldest first, contiguous seqs
    recs: VecDeque<Arc<LogRecord>>,
    /// seqs of the records that pass the filters, ascending
    matches: VecDeque<u64>,
    /// some record in recs belongs to a job (the job column is shown only then)
    any_job: bool,
    level: LevelFilter,
    job: Option<JobKey>,
    search: TextInput,
    target: TextInput,
    /// lowercase search / target queries
    q: String,
    tq: String,
    follow: bool,
    sel: Option<u64>,
    list: Scroll,
    detail: Scroll,
    ui: Ui<A>,
    visible: bool,
}

/// 19:20:44.123 (UTC, like the log file)
fn hms(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let s = d.as_secs() % 86_400;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        s / 3600,
        s % 3600 / 60,
        s % 60,
        d.subsec_millis()
    )
}

fn level_style(l: Level) -> Style {
    match l {
        Level::ERROR => Style::default()
            .fg(Color::LightRed)
            .add_modifier(Modifier::BOLD),
        Level::WARN => Style::default().fg(t::warn()).add_modifier(Modifier::BOLD),
        Level::INFO => Style::default().fg(t::ok()),
        Level::DEBUG => t::secondary_style(),
        _ => t::muted(),
    }
}

fn source_name(s: Source) -> &'static str {
    match s {
        Source::Cli => "flags",
        Source::Env(v) => v,
        Source::Config => "sumi.toml",
        Source::Default => "default",
        Source::Runtime => "set here",
    }
}

/// The level in effect for targets no directive names (info when unknown).
fn current_level() -> LevelFilter {
    sumi_log::level()
        .map(|s| s.base())
        .filter(|l| *l != LevelFilter::OFF)
        .unwrap_or(LevelFilter::INFO)
}

/// `text` as spans with every case-insensitive occurrence of `q` (already lowercase) marked.
fn highlight(text: &str, q: &str, base: Style) -> Vec<Span<'static>> {
    let lower = text.to_lowercase();
    if q.is_empty() || lower.len() != text.len() {
        return vec![Span::styled(text.to_string(), base)];
    }
    let hl = t::mark().add_modifier(Modifier::BOLD);
    let (mut out, mut at) = (Vec::new(), 0);
    for (i, _) in lower.match_indices(q) {
        let end = i + q.len();
        if i < at || !text.is_char_boundary(i) || !text.is_char_boundary(end) {
            continue;
        }
        if i > at {
            out.push(Span::styled(text[at..i].to_string(), base));
        }
        out.push(Span::styled(text[i..end].to_string(), hl));
        at = end;
    }
    if at < text.len() {
        out.push(Span::styled(text[at..].to_string(), base));
    }
    out
}

/// One-line body of a row: first message line plus ` key=value` fields.
fn body(r: &LogRecord) -> String {
    let mut s = r.message.lines().next().unwrap_or("").to_string();
    if r.message.contains('\n') {
        s.push_str(" ⏎");
    }
    for (k, v) in &r.fields {
        let v = v.replace('\n', "⏎");
        s.push_str(&format!(" {k}={}", clip(&v, FIELD_MAX)));
    }
    s
}

/// The record as it appears in sumi.log (what Copy puts on the clipboard).
fn full_text(r: &LogRecord) -> String {
    let mut s = String::new();
    Plain::FILE.format(r, &mut s);
    s.trim_end().to_string()
}

impl Logs {
    /// The view over the installed ring (none: an explanatory empty view).
    pub fn new(waker: &Waker) -> Self {
        let ring = sumi_log::ring().cloned();
        let watch = ring.as_ref().and_then(|r| {
            let w = waker.clone();
            Watch::start(r.clone(), HIDDEN, move || w.send(Msg::Log)).ok()
        });
        let mut me = Self {
            ring,
            watch,
            recs: VecDeque::new(),
            matches: VecDeque::new(),
            any_job: false,
            level: current_level(),
            job: None,
            search: TextInput::new(""),
            target: TextInput::new(""),
            q: String::new(),
            tq: String::new(),
            follow: true,
            sel: None,
            list: Scroll::default(),
            detail: Scroll::default(),
            ui: Ui::default(),
            visible: false,
        };
        me.pull();
        me
    }

    // ------------------------------------------------------------------ data

    fn rec(&self, seq: u64) -> Option<&Arc<LogRecord>> {
        let first = self.recs.front()?.seq;
        self.recs
            .get(usize::try_from(seq.checked_sub(first)?).ok()?)
    }

    fn passes(&self, r: &LogRecord) -> bool {
        if r.level > self.level {
            return false;
        }
        if let Some(j) = &self.job
            && r.job.as_ref() != Some(j)
        {
            return false;
        }
        if !self.tq.is_empty() && !r.target.to_lowercase().contains(&self.tq) {
            return false;
        }
        if self.q.is_empty() {
            return true;
        }
        let q = self.q.as_str();
        r.message.to_lowercase().contains(q)
            || r.target.to_lowercase().contains(q)
            || r.job
                .as_deref()
                .is_some_and(|j| j.to_lowercase().contains(q))
            || r.fields
                .iter()
                .any(|(k, v)| k.to_lowercase().contains(q) || v.to_lowercase().contains(q))
    }

    /// Copy new ring records; true when something arrived.
    fn pull(&mut self) -> bool {
        let Some(ring) = self.ring.clone() else {
            return false;
        };
        let last = self.recs.back().map_or(0, |r| r.seq);
        let new = ring.since(last, usize::MAX);
        let Some(first) = new.first() else {
            return false;
        };
        // the ring moved past us (more than its capacity while we slept): start over
        if !self.recs.is_empty() && first.seq != last + 1 {
            self.recs.clear();
            self.matches.clear();
        }
        for r in new {
            self.any_job |= r.job.is_some();
            if self.passes(&r) {
                self.matches.push_back(r.seq);
            }
            self.recs.push_back(r);
        }
        while self.recs.len() > RING_CAPACITY {
            let Some(old) = self.recs.pop_front() else {
                break;
            };
            if self.matches.front() == Some(&old.seq) {
                self.matches.pop_front();
            }
            if self.sel == Some(old.seq) {
                self.sel = None;
            }
        }
        true
    }

    fn refilter(&mut self) {
        let m: VecDeque<u64> = self
            .recs
            .iter()
            .filter(|r| self.passes(r))
            .map(|r| r.seq)
            .collect();
        self.matches = m;
    }

    fn queries_changed(&mut self) {
        self.q = self.search.value().to_lowercase();
        self.tq = self.target.value().trim().to_lowercase();
        self.refilter();
    }

    fn clear_filters(&mut self) {
        self.job = None;
        self.search.set("");
        self.target.set("");
        self.queries_changed();
    }

    /// Jobs in the local log, newest first.
    fn jobs(&self) -> Vec<JobKey> {
        let mut out: Vec<JobKey> = Vec::new();
        for r in self.recs.iter().rev() {
            if let Some(j) = &r.job
                && !out.contains(j)
            {
                out.push(j.clone());
            }
        }
        out
    }

    /// All jobs -> newest job -> older ... -> all.
    fn next_job(&mut self, st: &mut State) {
        let jobs = self.jobs();
        self.job = match &self.job {
            None => jobs.first().cloned(),
            Some(j) => jobs
                .iter()
                .position(|x| x == j)
                .and_then(|i| jobs.get(i + 1))
                .cloned(),
        };
        st.say(
            Kind::Info,
            match &self.job {
                Some(j) => format!("showing job {j} ({} jobs in memory; j cycles)", jobs.len()),
                None if jobs.is_empty() => "no job has logged yet".into(),
                None => "showing every job".into(),
            },
        );
        self.refilter();
    }

    /// Set the level filter and the runtime level of every sink.
    fn set_level(&mut self, i: usize, st: &mut State) -> Option<Effect> {
        let l = LEVELS[i.min(LEVELS.len() - 1)];
        if l == self.level {
            return None;
        }
        self.level = l;
        if let Some(spec) = sumi_log::level() {
            match sumi_log::set_level(spec.with_base(l)) {
                Ok(()) => st.say(
                    Kind::Info,
                    format!(
                        "log level {} for this session (Settings → log.level keeps it)",
                        NAMES[i.min(4)]
                    ),
                ),
                Err(e) => st.say(Kind::Error, format!("log level not changed: {e:#}")),
            }
        }
        self.refilter();
        Some(Effect::Redraw)
    }

    fn level_index(&self) -> usize {
        LEVELS.iter().position(|l| *l == self.level).unwrap_or(2)
    }

    fn copy(&mut self, st: &mut State) {
        match self.sel.and_then(|s| self.rec(s)) {
            Some(r) => {
                clipboard::copy(full_text(r), &st.waker);
                st.say(Kind::Info, format!("copying record #{}…", r.seq));
            }
            None => st.say(Kind::Info, "click a record to select it; y copies it"),
        }
    }

    fn field(&self) -> Option<A> {
        self.ui.focus.filter(|a| matches!(a, A::Search | A::Target))
    }

    fn input(&mut self, a: A) -> &mut TextInput {
        if a == A::Search {
            &mut self.search
        } else {
            &mut self.target
        }
    }

    /// Select the match `d` rows from the selection (or from the screen edge).
    fn step(&mut self, d: i64) -> Option<Effect> {
        let n = self.matches.len();
        if n == 0 {
            return None;
        }
        let at = self.sel.and_then(|s| self.matches.binary_search(&s).ok());
        let base = match at {
            Some(p) => p as i64,
            None if d < 0 => (usize::from(self.list.off) + usize::from(self.list.view)) as i64,
            None => i64::from(self.list.off) - 1,
        };
        let i = (base + d).clamp(0, n as i64 - 1) as usize;
        self.sel = Some(self.matches[i]);
        self.detail.off = 0;
        self.follow = false;
        self.list.reveal(i.min(usize::from(u16::MAX)) as u16, 1);
        Some(Effect::Redraw)
    }

    // ------------------------------------------------------------------ drawing

    fn draw_tools(&mut self, f: &mut Frame, r: Rect) {
        let (y1, y2) = (r.y, r.y + 1);
        let right = r.right().saturating_sub(1);
        let mut x = r.x + 1;
        line(f, Rect::new(x, y1, 6, 1), Line::styled("Level", t::muted()));
        x += 6;
        for (i, name) in NAMES.iter().enumerate() {
            if x + chip_width(name) > right {
                break;
            }
            let on = LEVELS[i] <= self.level;
            x += chip(f, &mut self.ui, (x, y1), name, on, A::Level(i), None);
        }
        x += 2;
        if x + chip_width("follow") <= right {
            x += chip(
                f,
                &mut self.ui,
                (x, y1),
                "follow",
                self.follow,
                A::Follow,
                None,
            ) + 1;
        }
        let room = usize::from(right.saturating_sub(x)).saturating_sub(4);
        if room >= 8 {
            let label = match &self.job {
                Some(j) => clip(&format!("job {j}"), room),
                None => "job: all".to_string(),
            };
            chip(
                f,
                &mut self.ui,
                (x, y1),
                &label,
                self.job.is_some(),
                A::Job,
                None,
            );
        }

        // row 2: search, target, copy, clear
        let copy = labeled("Copy", L, Cmd::LogCopy);
        let clear = labeled("Clear filters", L, Cmd::LogClear);
        let bw = Btn::new(&copy, A::Copy).width() + Btn::new(&clear, A::Clear).width() + 2;
        let x0 = r.x + 1;
        let avail = right.saturating_sub(x0).saturating_sub(bw + 1);
        let tw = (avail / 3).clamp(10, 30).min(avail / 2);
        let sw = avail.saturating_sub(tw + 1);
        let fields = [
            (A::Search, x0, sw, "search  /"),
            (A::Target, x0 + sw + 1, tw, "target"),
        ];
        for (a, fx, fw, ph) in fields {
            if fw < 4 {
                continue;
            }
            let fr = Rect::new(fx, y2, fw, 1);
            let focused = self.ui.focused(a);
            self.input(a).draw(f, fr, focused, ph);
            self.ui.focusable(Some(fr), a, None);
        }
        let mut bx = x0 + avail + 1;
        bx += Btn::new(&copy, A::Copy)
            .enabled(self.sel.is_some())
            .draw(f, &mut self.ui, bx, y2)
            + 1
            + super::super::widgets::room();
        let any = self.job.is_some() || !self.q.is_empty() || !self.tq.is_empty();
        Btn::new(&clear, A::Clear)
            .enabled(any)
            .draw(f, &mut self.ui, bx, y2);
    }

    fn draw_list(&mut self, f: &mut Frame, r: Rect) {
        let active = self.ui.hover.is_some_and(|a| {
            matches!(
                a,
                A::Row(_) | A::TargetOf(_) | A::JobOf(_) | A::List | A::Newer
            )
        });
        let title = format!("Log · {} of {}", self.matches.len(), self.recs.len());
        let blk = pane(&title, active);
        let inner = blk.inner(r);
        f.render_widget(blk, r);
        self.ui.scroll_region(inner, A::List);
        let h = inner.height;
        let n = self.matches.len();
        self.list.view = h;
        self.list.content = n.min(usize::from(u16::MAX)) as u16;
        self.list.off = if self.follow {
            self.list.max()
        } else {
            self.list.off.min(self.list.max())
        };
        if n == 0 {
            let msg = if self.ring.is_none() {
                "logging is not initialised"
            } else if self.recs.is_empty() {
                "nothing logged yet"
            } else if self.recs.iter().all(|r| r.level > self.level) {
                "every record in memory is below this level · + or a level chip shows more"
            } else {
                "no record matches the filters · x clears them"
            };
            let y = inner.y + h / 2;
            f.render_widget(
                Paragraph::new(Line::styled(msg, t::muted())).alignment(Alignment::Center),
                Rect::new(inner.x, y, inner.width, 1).intersection(inner),
            );
            return;
        }
        let w = inner.width.saturating_sub(1);
        let wide = w >= 120;
        let tw: u16 = if wide { 22 } else { 12 };
        let jw: u16 = if self.job.is_some() || !self.any_job {
            0
        } else if wide {
            16
        } else {
            9
        };
        let off = usize::from(self.list.off);
        for i in 0..usize::from(h) {
            let Some(&seq) = self.matches.get(off + i) else {
                break;
            };
            let Some(rec) = self.rec(seq).cloned() else {
                continue;
            };
            let y = inner.y + i as u16;
            let row = Rect::new(inner.x, y, w, 1);
            let selected = self.sel == Some(seq);
            row_bg(
                f,
                row,
                selected || self.ui.hovered(A::Row(seq)) || self.ui.hovered(A::TargetOf(seq)),
            );
            self.ui.hit(row, A::Row(seq));
            let mut spans = vec![
                Span::styled(if selected { "▌" } else { " " }, t::accent()),
                Span::styled(hms(rec.time), t::faint()),
                Span::raw(" "),
                Span::styled(format!("{:<5}", rec.level.as_str()), level_style(rec.level)),
                Span::raw(" "),
            ];
            let mut x = inner.x + 20;
            if jw > 0 {
                let j = rec.job.as_deref().unwrap_or("");
                let hot = self.ui.hovered(A::JobOf(seq));
                let st = if hot {
                    t::accent().add_modifier(Modifier::UNDERLINED)
                } else {
                    t::secondary_style()
                };
                spans.push(Span::styled(
                    format!("{:<w$} ", clip(j, usize::from(jw)), w = usize::from(jw)),
                    st,
                ));
                if !j.is_empty() {
                    self.ui.hit(Rect::new(x, y, jw, 1), A::JobOf(seq));
                }
                x += jw + 1;
            }
            let hot = self.ui.hovered(A::TargetOf(seq));
            let tst = if hot {
                t::accent().add_modifier(Modifier::UNDERLINED)
            } else {
                t::muted()
            };
            spans.extend(highlight(
                &format!(
                    "{:<w$} ",
                    clip(&rec.target, usize::from(tw)),
                    w = usize::from(tw)
                ),
                &self.q,
                tst,
            ));
            self.ui.hit(Rect::new(x, y, tw, 1), A::TargetOf(seq));
            x += tw + 1;
            let rest = usize::from(row.right().saturating_sub(x));
            let text = clip(&body(&rec), rest);
            let base = if rec.level <= Level::WARN {
                level_style(rec.level).remove_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(t::text())
            };
            spans.extend(highlight(&text, &self.q, base));
            line(f, row, Line::from(spans));
        }
        self.ui.bar(f, inner, &self.list, A::List);
    }

    fn draw_detail(&mut self, f: &mut Frame, r: Rect, rec: &LogRecord) {
        let active = self.ui.hovered(A::Detail);
        let title = format!("Record #{} · y copies · Esc closes", rec.seq);
        let blk = pane(&title, active);
        let inner = blk.inner(r);
        f.render_widget(blk, r);
        self.ui.hit(inner, A::Detail);
        self.ui.scroll_region(inner, A::Detail);
        let text = full_text(rec);
        let tw = usize::from(inner.width.saturating_sub(1)).max(1);
        let rows: usize = text
            .lines()
            .map(|l| usize::from(width(l)).div_ceil(tw).max(1))
            .sum();
        self.detail.view = inner.height;
        self.detail.content = rows.min(usize::from(u16::MAX)) as u16;
        self.detail.off = self.detail.off.min(self.detail.max());
        let lines: Vec<Line> = text
            .lines()
            .map(|l| Line::from(highlight(l, &self.q, Style::default().fg(t::text()))))
            .collect();
        f.render_widget(
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .scroll((self.detail.off, 0)),
            Rect::new(
                inner.x,
                inner.y,
                inner.width.saturating_sub(1),
                inner.height,
            ),
        );
        self.ui.bar(f, inner, &self.detail, A::Detail);
    }

    fn draw_status(&mut self, f: &mut Frame, r: Rect) {
        let newer = usize::from(self.list.content)
            .saturating_sub(usize::from(self.list.off) + usize::from(self.list.view));
        let (lead, lst) = if self.follow {
            ("● following".to_string(), Style::default().fg(t::ok()))
        } else if newer > 0 {
            (
                format!("↓ {newer} newer · click or End to follow"),
                Style::default().fg(t::warn()).add_modifier(Modifier::BOLD),
            )
        } else {
            ("○ paused".to_string(), t::muted())
        };
        let lw = width(&lead);
        let lr = Rect::new(r.x + 1, r.y, lw, 1).intersection(r);
        line(f, lr, Line::styled(lead, lst));
        if !self.follow {
            self.ui.hit(lr, A::Newer);
        }
        let src = sumi_log::level().map_or("", |s| source_name(s.source));
        let right = format!(
            "level {} ({src}) · {}/{} kept ",
            NAMES[self.level_index()],
            self.recs.len(),
            RING_CAPACITY
        );
        let mid_x = lr.right() + 2;
        // narrow terminals: the status message (copy results, level changes) beats the summary
        let msg = self.ui.hover_tip().unwrap_or_default();
        let need = width(&msg) + 2;
        let rw = if r.right().saturating_sub(mid_x) >= need + width(&right) {
            width(&right)
        } else {
            0
        };
        let mid_w = r.right().saturating_sub(rw + 1).saturating_sub(mid_x);
        if mid_w > 4 {
            line(
                f,
                Rect::new(mid_x, r.y, mid_w, 1),
                Line::styled(clip(&msg, usize::from(mid_w)), t::muted()),
            );
        }
        if rw > 0 && r.width > rw + lw + 4 {
            line(
                f,
                Rect::new(r.right() - rw, r.y, rw, 1),
                Line::styled(right, t::faint()),
            );
        }
    }

    // ------------------------------------------------------------------ actions

    fn act(&mut self, a: A, st: &mut State) -> Option<Effect> {
        match a {
            A::Level(i) => self.set_level(i, st),
            A::Follow | A::Newer => {
                self.follow = !self.follow || a == A::Newer;
                Some(Effect::Redraw)
            }
            A::Job => {
                self.next_job(st);
                Some(Effect::Redraw)
            }
            A::Copy => {
                self.copy(st);
                Some(Effect::Redraw)
            }
            A::Clear => {
                self.clear_filters();
                Some(Effect::Redraw)
            }
            A::Search | A::Target => {
                self.ui.focus = Some(a);
                Some(Effect::Redraw)
            }
            A::Row(s) => {
                self.sel = if self.sel == Some(s) { None } else { Some(s) };
                self.detail.off = 0;
                if self.sel.is_some() {
                    self.follow = false;
                }
                Some(Effect::Redraw)
            }
            A::TargetOf(s) => {
                let tg = self.rec(s)?.target.clone();
                self.target.set(&tg);
                st.say(Kind::Info, format!("showing target {tg} · x clears"));
                self.queries_changed();
                Some(Effect::Redraw)
            }
            A::JobOf(s) => {
                let j = self.rec(s)?.job.clone()?;
                st.say(Kind::Info, format!("showing job {j} · x clears"));
                self.job = Some(j);
                self.refilter();
                Some(Effect::Redraw)
            }
            A::List | A::Detail => None,
        }
    }
}

impl Layer for Logs {
    fn scope(&self) -> Scope {
        L
    }

    fn title(&self) -> &str {
        "Logs"
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, _st: &State) {
        self.ui.begin();
        let sel = self.sel.and_then(|s| self.rec(s)).cloned();
        let dh = if sel.is_some() {
            (area.height / 3).clamp(4, 12)
        } else {
            0
        };
        let [tools, list, detail, status] = Layout::vertical([
            Constraint::Length(2),
            Constraint::Min(3),
            Constraint::Length(dh),
            Constraint::Length(1),
        ])
        .areas(area);
        self.draw_tools(f, tools);
        self.draw_list(f, list);
        if let Some(r) = &sel {
            self.draw_detail(f, detail, r);
        }
        self.draw_status(f, status);
        self.ui.end();
    }

    fn editing(&self) -> bool {
        self.field().is_some()
    }

    fn command(&mut self, c: Cmd, st: &mut State) -> Option<Effect> {
        match c {
            Cmd::LogFollow => self.act(A::Follow, st),
            Cmd::LogCopy => self.act(A::Copy, st),
            Cmd::LogSearch => self.act(A::Search, st),
            Cmd::LogClear => self.act(A::Clear, st),
            Cmd::LogMore => self.set_level(self.level_index() + 1, st),
            Cmd::LogLess => self.set_level(self.level_index().saturating_sub(1), st),
            Cmd::LogJob => self.act(A::Job, st),
            Cmd::Quit if !st.running() => Some(Effect::Quit),
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, _st: &mut State) -> Option<Effect> {
        if let Some(a) = self.field() {
            if matches!(k.code, KeyCode::Esc | KeyCode::Enter) {
                self.ui.focus = None;
                return Some(Effect::Redraw);
            }
            return match self.input(a).key(k) {
                Edit::Changed => {
                    self.queries_changed();
                    Some(Effect::Redraw)
                }
                Edit::Moved => Some(Effect::Redraw),
                Edit::Ignored => None,
            };
        }
        let page = i64::from(self.list.view.max(2) - 1);
        match k.code {
            KeyCode::Up => self.step(-1),
            KeyCode::Down => self.step(1),
            KeyCode::PageUp => self.step(-page),
            KeyCode::PageDown => self.step(page),
            KeyCode::Home => {
                self.follow = false;
                self.list.off = 0;
                Some(Effect::Redraw)
            }
            KeyCode::End => {
                self.follow = true;
                Some(Effect::Redraw)
            }
            KeyCode::Esc if self.sel.is_some() => {
                self.sel = None;
                Some(Effect::Redraw)
            }
            _ => None,
        }
    }

    fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect> {
        if let Some(op) = self.ui.scroll_op(&m) {
            return match op.target() {
                Some(A::List) => {
                    let moved = op.apply(&mut self.list, 3);
                    self.follow = self.list.off >= self.list.max();
                    moved.then_some(Effect::Redraw)
                }
                Some(A::Detail) => op.apply(&mut self.detail, 3).then_some(Effect::Redraw),
                _ => None,
            };
        }
        match m.kind {
            MouseEventKind::Moved => self.ui.hover_at(m.column, m.row).then_some(Effect::Redraw),
            MouseEventKind::Down(MouseButton::Left) => {
                let a = self.ui.at(m.column, m.row);
                if let Some(f) = self.field()
                    && a != Some(f)
                {
                    self.ui.focus = None;
                }
                let a = a?;
                if matches!(a, A::Search | A::Target) {
                    let r = self.ui.rect_of(a)?;
                    self.ui.focus = Some(a);
                    self.input(a).click(r, m.column);
                    return Some(Effect::Redraw);
                }
                self.act(a, st).or(Some(Effect::Redraw))
            }
            MouseEventKind::Down(MouseButton::Right) => {
                let seq = match self.ui.at(m.column, m.row)? {
                    A::Row(s) | A::TargetOf(s) | A::JobOf(s) => s,
                    A::Detail => self.sel?,
                    _ => return None,
                };
                let r = self.rec(seq)?.clone();
                self.sel = Some(seq);
                self.follow = false;
                // local entries: seq * 2 + (0 = only this job, 1 = only this target)
                let job = r.job.as_ref().map(|j| format!("{j}"));
                let k = usize::try_from(seq).unwrap_or(usize::MAX / 2) * 2;
                let items = vec![
                    Entry::new("Copy log line", Do::Copy(full_text(&r))),
                    Entry::new("Copy message", Do::Copy(r.message.clone())),
                    Entry::new("Copy target", Do::Copy(r.target.clone())),
                    Entry::new("Copy job id", Do::Copy(job.clone().unwrap_or_default()))
                        .enabled(job.is_some()),
                    Entry::new("Show only this job", Do::Local(k)).enabled(job.is_some()),
                    Entry::new("Show only this target", Do::Local(k + 1)),
                ];
                Some(Effect::Open(Box::new(Menu::new(
                    (m.column, m.row),
                    format!("record #{seq}"),
                    items,
                ))))
            }
            _ => None,
        }
    }

    fn on_menu(&mut self, k: usize, st: &mut State) -> Option<Effect> {
        let seq = (k / 2) as u64;
        self.act(
            if k % 2 == 0 {
                A::JobOf(seq)
            } else {
                A::TargetOf(seq)
            },
            st,
        )
    }

    fn paste(&mut self, text: &str, _st: &mut State) -> Option<Effect> {
        let a = self.field()?;
        let first = text.lines().next().unwrap_or("");
        self.input(a).insert(first);
        self.queries_changed();
        Some(Effect::Redraw)
    }

    fn focus(&mut self, back: bool) -> bool {
        self.ui.cycle(back)
    }

    fn activate(&mut self, st: &mut State) -> Option<Effect> {
        let a = self.ui.focus?;
        self.act(a, st)
    }

    fn shown(&mut self, on: bool) {
        self.visible = on;
        if let Some(w) = &self.watch {
            w.set_every(if on { SHOWN } else { HIDDEN });
        }
        if on {
            // the level may have changed elsewhere (Settings, another view)
            let l = current_level();
            if l != self.level {
                self.level = l;
                self.refilter();
            }
            self.pull();
        }
    }

    fn on_log(&mut self) -> bool {
        self.pull() && self.visible
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(seq: u64, level: Level, target: &str, msg: &str, job: Option<&str>) -> Arc<LogRecord> {
        let mut r = LogRecord::new(level, target, msg);
        r.seq = seq;
        r.job = job.map(Into::into);
        r.fields.push(("stage".into(), "ocr".into()));
        Arc::new(r)
    }

    fn view(recs: Vec<Arc<LogRecord>>) -> Logs {
        let mut v = Logs {
            ring: None,
            watch: None,
            recs: recs.into(),
            matches: VecDeque::new(),
            any_job: true,
            level: LevelFilter::TRACE,
            job: None,
            search: TextInput::new(""),
            target: TextInput::new(""),
            q: String::new(),
            tq: String::new(),
            follow: true,
            sel: None,
            list: Scroll::default(),
            detail: Scroll::default(),
            ui: Ui::default(),
            visible: true,
        };
        v.refilter();
        v
    }

    fn sample() -> Logs {
        view(vec![
            rec(
                1,
                Level::INFO,
                "sumi_engine::pipeline",
                "page loaded",
                Some("p1"),
            ),
            rec(2, Level::WARN, "ort", "Memcpy nodes added", None),
            rec(
                3,
                Level::DEBUG,
                "sumi_engine::ocr",
                "OCR 漫画 block",
                Some("p2"),
            ),
            rec(
                4,
                Level::ERROR,
                "sumi_translate",
                "translation failed",
                Some("p1"),
            ),
        ])
    }

    #[test]
    fn filters_combine_level_job_target_and_search() {
        let mut v = sample();
        assert_eq!(v.matches, [1, 2, 3, 4]);
        v.level = LevelFilter::WARN;
        v.refilter();
        assert_eq!(v.matches, [2, 4]);
        v.level = LevelFilter::TRACE;
        v.job = Some("p1".into());
        v.refilter();
        assert_eq!(v.matches, [1, 4]);
        v.job = None;
        v.target.set("SUMI_ENGINE");
        v.queries_changed();
        assert_eq!(v.matches, [1, 3]);
        v.search.set("漫画");
        v.queries_changed();
        assert_eq!(v.matches, [3]);
        // fields are searched too
        v.clear_filters();
        v.search.set("stage=");
        v.queries_changed();
        assert!(v.matches.is_empty());
        v.search.set("OCR");
        v.queries_changed();
        assert_eq!(v.matches, [1, 2, 3, 4]);
    }

    #[test]
    fn jobs_list_newest_first() {
        let v = sample();
        assert_eq!(v.jobs(), [JobKey::from("p1"), JobKey::from("p2")]);
    }

    #[test]
    fn steps_select_matches_and_leave_follow() {
        let mut v = sample();
        v.list.view = 2;
        v.list.content = 4;
        v.list.off = 2;
        v.step(-1);
        assert_eq!(v.sel, Some(4));
        assert!(!v.follow);
        v.step(-1);
        assert_eq!(v.sel, Some(3));
        v.step(-10);
        assert_eq!(v.sel, Some(1));
        assert_eq!(v.list.off, 0);
        v.step(10);
        assert_eq!(v.sel, Some(4));
    }

    #[test]
    fn highlight_marks_every_case_insensitive_hit_on_char_boundaries() {
        let s = highlight("Abc abc ABC", "abc", Style::default());
        let hits: Vec<&str> = s.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(hits, ["Abc", " ", "abc", " ", "ABC"]);
        let s = highlight("漫画 manga", "manga", Style::default());
        assert_eq!(s.last().unwrap().content, "manga");
        assert_eq!(highlight("x", "", Style::default()).len(), 1);
    }

    #[test]
    fn rows_are_one_line_with_fields() {
        let mut r = LogRecord::new(Level::INFO, "t", "a\nb");
        r.fields.push(("err".into(), "x\ny".into()));
        assert_eq!(body(&r), "a ⏎ err=x⏎y");
        assert!(full_text(&r).contains("INFO  t: a\n    b"));
    }
}
