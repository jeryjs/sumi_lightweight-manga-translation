//! Building blocks shared by every view and overlay: a per-layer [`Ui`] (hit map, hover, focus
//! ring, scroll regions), buttons and chips that register themselves, a scrolled row [`Flow`]
//! with its [`Scroll`] state and scrollbar, and text clipping helpers.

pub mod text_input;

use std::cell::Cell;
use std::time::{Duration, Instant};

use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::{Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Padding, Paragraph};

use super::theme as t;

/// Hit map of one layer (a view or an overlay), rebuilt on every draw. Hover and focus survive
/// redraws; focus is dropped when its target is no longer registered.
pub struct Ui<A> {
    hits: Vec<(Rect, A)>,
    scrolls: Vec<(Rect, A)>,
    /// focus ring in registration order, with the virtual row of targets inside a [`Flow`]
    ring: Vec<(A, Option<u16>)>,
    /// tooltip per target (status bar while hovered)
    tips: Vec<(A, String)>,
    /// scrollbar columns and the scroll they move
    bars: Vec<(Rect, A)>,
    /// a scrollbar thumb being dragged
    drag: Option<(A, Rect)>,
    /// last left click, for double-click
    last_click: Option<(A, Instant)>,
    pub hover: Option<A>,
    pub focus: Option<A>,
}

/// Two clicks on the same target within this time are a double-click.
pub const DOUBLE_CLICK: Duration = Duration::from_millis(450);

/// What a mouse event does to a scroll area (see [`Ui::scroll_op`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScrollOp<A> {
    /// wheel: -1 up, +1 down
    Wheel(A, i32),
    /// pointer on (or dragging) the scrollbar `bar` at row y
    Jump(A, Rect, u16),
    /// the drag ended
    Release,
}

impl<A: Copy> ScrollOp<A> {
    pub fn target(&self) -> Option<A> {
        match self {
            ScrollOp::Wheel(a, _) | ScrollOp::Jump(a, _, _) => Some(*a),
            ScrollOp::Release => None,
        }
    }

    /// Apply to `s` (wheel moves `step` rows); true when the offset changed.
    pub fn apply(&self, s: &mut Scroll, step: u16) -> bool {
        match *self {
            ScrollOp::Wheel(_, d) => s.by(d * i32::from(step)),
            ScrollOp::Jump(_, bar, y) => {
                let h = bar.height.max(2);
                let rel = y.saturating_sub(bar.y).min(h - 1);
                let off = (u32::from(rel) * u32::from(s.max())).div_ceil(u32::from(h - 1)) as u16;
                let old = s.off;
                s.off = off.min(s.max());
                old != s.off
            }
            ScrollOp::Release => false,
        }
    }
}

impl<A> Default for Ui<A> {
    fn default() -> Self {
        Self {
            hits: Vec::new(),
            scrolls: Vec::new(),
            ring: Vec::new(),
            tips: Vec::new(),
            bars: Vec::new(),
            drag: None,
            last_click: None,
            hover: None,
            focus: None,
        }
    }
}

impl<A: Copy + PartialEq> Ui<A> {
    /// Start a frame: forget last frame's targets.
    pub fn begin(&mut self) {
        self.hits.clear();
        self.scrolls.clear();
        self.ring.clear();
        self.tips.clear();
        self.bars.clear();
    }

    /// End a frame: drop focus on a target that is gone (closed, disabled).
    pub fn end(&mut self) {
        if let Some(f) = self.focus
            && !self.ring.iter().any(|(a, _)| *a == f)
        {
            self.focus = None;
        }
    }

    /// A click target that is not part of the focus ring.
    pub fn hit(&mut self, r: Rect, a: A) {
        if r.width > 0 && r.height > 0 {
            self.hits.push((r, a));
        }
    }

    /// A focus ring member; `r` is None when it is scrolled out of view, `vy` its virtual row.
    pub fn focusable(&mut self, r: Option<Rect>, a: A, vy: Option<u16>) {
        if let Some(r) = r {
            self.hit(r, a);
        }
        if !self.ring.iter().any(|(x, _)| *x == a) {
            self.ring.push((a, vy));
        }
    }

    /// Tooltip of `a`, shown in the status bar while it is hovered.
    pub fn tip(&mut self, a: A, text: impl Into<String>) {
        self.tips.push((a, text.into()));
    }

    /// Tooltip of the hovered target.
    pub fn hover_tip(&self) -> Option<String> {
        let h = self.hover?;
        self.tips
            .iter()
            .rev()
            .find(|(a, _)| *a == h)
            .map(|(_, t)| t.clone())
    }

    /// Draw the scrollbar of `s` in the last column of `area` and make it draggable (moves `a`).
    pub fn bar(&mut self, f: &mut Frame, area: Rect, s: &Scroll, a: A) {
        scrollbar(f, area, s);
        if s.content > s.view && area.width > 0 && area.height > 0 {
            self.bars
                .push((Rect::new(area.right() - 1, area.y, 1, area.height), a));
        }
    }

    /// Wheel over a scroll region, a press / drag on a scrollbar, or the release of a drag.
    pub fn scroll_op(&mut self, m: &MouseEvent) -> Option<ScrollOp<A>> {
        let p = Position {
            x: m.column,
            y: m.row,
        };
        match m.kind {
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                let a = self.scroll_at(m.column, m.row)?;
                Some(ScrollOp::Wheel(
                    a,
                    if m.kind == MouseEventKind::ScrollUp {
                        -1
                    } else {
                        1
                    },
                ))
            }
            MouseEventKind::Down(MouseButton::Left) => {
                let (r, a) = *self.bars.iter().rev().find(|(r, _)| r.contains(p))?;
                self.drag = Some((a, r));
                Some(ScrollOp::Jump(a, r, m.row))
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                let (a, r) = self.drag?;
                Some(ScrollOp::Jump(a, r, m.row))
            }
            MouseEventKind::Up(MouseButton::Left) => self.drag.take().map(|_| ScrollOp::Release),
            _ => None,
        }
    }

    /// Record a left click on `a`; true when it completes a double-click.
    pub fn click(&mut self, a: A) -> bool {
        let now = Instant::now();
        let double = self
            .last_click
            .is_some_and(|(x, t)| x == a && now.duration_since(t) <= DOUBLE_CLICK);
        self.last_click = if double { None } else { Some((a, now)) };
        double
    }

    /// Every click target of the last frame (tests: hit rect == drawn rect).
    #[cfg(test)]
    pub fn hits(&self) -> &[(Rect, A)] {
        &self.hits
    }

    /// The wheel over `r` scrolls `a`.
    pub fn scroll_region(&mut self, r: Rect, a: A) {
        self.scrolls.push((r, a));
    }

    /// Topmost target under the pointer (last registered wins).
    pub fn at(&self, x: u16, y: u16) -> Option<A> {
        self.hits
            .iter()
            .rev()
            .find(|(r, _)| r.contains(Position { x, y }))
            .map(|(_, a)| *a)
    }

    /// Screen rect a target was drawn at in the last frame.
    pub fn rect_of(&self, a: A) -> Option<Rect> {
        self.hits
            .iter()
            .rev()
            .find(|(_, x)| *x == a)
            .map(|(r, _)| *r)
    }

    /// Innermost scroll region under the pointer.
    pub fn scroll_at(&self, x: u16, y: u16) -> Option<A> {
        self.scrolls
            .iter()
            .rev()
            .find(|(r, _)| r.contains(Position { x, y }))
            .map(|(_, a)| *a)
    }

    /// Update hover from a pointer move; true when it changed.
    pub fn hover_at(&mut self, x: u16, y: u16) -> bool {
        let h = self.at(x, y);
        let changed = h != self.hover;
        self.hover = h;
        changed
    }

    pub fn hovered(&self, a: A) -> bool {
        self.hover == Some(a)
    }

    pub fn focused(&self, a: A) -> bool {
        self.focus == Some(a)
    }

    /// Move focus along the ring (Tab / Shift+Tab); false when nothing is focusable.
    pub fn cycle(&mut self, back: bool) -> bool {
        let n = self.ring.len();
        if n == 0 {
            return false;
        }
        let i = self
            .focus
            .and_then(|f| self.ring.iter().position(|(a, _)| *a == f));
        let j = match (i, back) {
            (None, false) => 0,
            (None, true) => n - 1,
            (Some(i), false) => (i + 1) % n,
            (Some(i), true) => (i + n - 1) % n,
        };
        self.focus = Some(self.ring[j].0);
        true
    }

    /// Virtual row of the focused target, when it lives in a [`Flow`].
    pub fn focused_vy(&self) -> Option<u16> {
        let f = self.focus?;
        self.ring
            .iter()
            .find(|(a, _)| *a == f)
            .and_then(|(_, vy)| *vy)
    }
}

/// Display width of a string in terminal cells.
pub fn width(s: &str) -> u16 {
    Span::raw(s).width() as u16
}

/// Clip to `max` cells, ending in `…` when cut.
pub fn clip(s: &str, max: usize) -> String {
    if Span::raw(s).width() <= max {
        return s.to_string();
    }
    let mut out = String::new();
    let mut w = 0;
    for c in s.chars() {
        let cw = Span::raw(c.to_string()).width();
        if w + cw + 1 > max {
            break;
        }
        w += cw;
        out.push(c);
    }
    if max > 0 {
        out.push('…');
    }
    out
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

thread_local! {
    static ROOM: Cell<u16> = const { Cell::new(0) };
}

/// Spacing level of this frame, set by the shell from the terminal size: 0 keeps 80x24 dense,
/// 1 (at least 120x34) adds inner margins to panes and overlays and wider gaps between buttons.
pub fn set_room(area: Rect) {
    ROOM.with(|r| r.set(u16::from(area.width >= 120 && area.height >= 34)));
}

/// The spacing level of this frame (see [`set_room`]).
pub fn room() -> u16 {
    ROOM.with(Cell::get)
}

/// Rounded pane; `active` (hovered or holding focus) draws the accent border.
pub fn pane(title: &str, active: bool) -> Block<'_> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(t::border(active))
        .title(Line::from(vec![
            Span::styled(" ", t::muted()),
            Span::styled(title, t::title()),
            Span::raw(" "),
        ]))
        .padding(Padding::horizontal(room()))
        .style(t::panel())
}

/// Row background: selected or hovered rows are highlighted.
pub fn row_bg(f: &mut Frame, r: Rect, hot: bool) {
    if hot {
        f.render_widget(Paragraph::new("").style(t::hot_row()), r);
    }
}

/// One line of text.
pub fn line(f: &mut Frame, r: Rect, l: Line) {
    f.render_widget(Paragraph::new(l), r);
}

/// A button that registers itself in the layer's focus ring. Focused buttons are drawn as
/// `[label]` (visible without colour) and underlined.
pub struct Btn<'a, A> {
    label: &'a str,
    act: A,
    enabled: bool,
    primary: bool,
    vy: Option<u16>,
    tip: Option<&'a str>,
}

impl<'a, A: Copy + PartialEq> Btn<'a, A> {
    pub fn new(label: &'a str, act: A) -> Self {
        Self {
            label,
            act,
            enabled: true,
            primary: false,
            vy: None,
            tip: None,
        }
    }

    pub fn enabled(mut self, on: bool) -> Self {
        self.enabled = on;
        self
    }

    pub fn primary(mut self, on: bool) -> Self {
        self.primary = on;
        self
    }

    /// Status-bar tooltip while hovered.
    pub fn tip(mut self, t: &'a str) -> Self {
        self.tip = Some(t);
        self
    }

    /// Virtual row inside a [`Flow`] (focus scrolls it into view).
    pub fn vy(mut self, vy: u16) -> Self {
        self.vy = Some(vy);
        self
    }

    pub fn width(&self) -> u16 {
        width(self.label) + 2
    }

    /// Draw at (x, y) and register; returns the width.
    pub fn draw(self, f: &mut Frame, ui: &mut Ui<A>, x: u16, y: u16) -> u16 {
        let w = self.width();
        let focused = self.enabled && ui.focused(self.act);
        let text = if focused {
            format!("[{}]", self.label)
        } else {
            format!(" {} ", self.label)
        };
        let r = Rect::new(x, y, w, 1).intersection(f.area());
        let mut st = t::button(self.enabled, focused || ui.hovered(self.act), self.primary);
        if focused {
            st = st.add_modifier(Modifier::UNDERLINED);
        }
        f.render_widget(Paragraph::new(text).style(st), r);
        if self.enabled {
            ui.focusable(Some(r), self.act, self.vy);
        }
        if let Some(tp) = self.tip {
            ui.tip(self.act, tp);
        }
        w
    }

    /// Scrolled out of view: stays in the focus ring without drawing.
    pub fn hidden(self, ui: &mut Ui<A>) {
        if self.enabled {
            ui.focusable(None, self.act, self.vy);
        }
    }
}

/// Toggle chip (`● on` / `○ off`), focusable; returns its width.
pub fn chip<A: Copy + PartialEq>(
    f: &mut Frame,
    ui: &mut Ui<A>,
    (x, y): (u16, u16),
    label: &str,
    on: bool,
    act: A,
    vy: Option<u16>,
) -> u16 {
    let focused = ui.focused(act);
    let body = format!("{} {label}", if on { "●" } else { "○" });
    let text = if focused {
        format!("[{body}]")
    } else {
        format!(" {body} ")
    };
    let w = width(&text);
    let r = Rect::new(x, y, w, 1).intersection(f.area());
    let mut st = t::chip(on, focused || ui.hovered(act));
    if focused {
        st = st.add_modifier(Modifier::UNDERLINED);
    }
    f.render_widget(Paragraph::new(text).style(st), r);
    ui.focusable(Some(r), act, vy);
    w
}

/// Width of a chip, for wrapping before drawing.
pub fn chip_width(label: &str) -> u16 {
    width(label) + 4
}

/// Scroll state of one scrollable area (offset and the content height of the last draw).
#[derive(Debug, Default, Clone, Copy)]
pub struct Scroll {
    pub off: u16,
    pub content: u16,
    pub view: u16,
}

impl Scroll {
    pub fn max(&self) -> u16 {
        self.content.saturating_sub(self.view)
    }

    /// Scroll by `d` rows; true when the offset changed.
    pub fn by(&mut self, d: i32) -> bool {
        let n = (i32::from(self.off) + d).clamp(0, i32::from(self.max())) as u16;
        let changed = n != self.off;
        self.off = n;
        changed
    }

    /// Make virtual rows `vy..vy+h` visible; true when the offset changed.
    pub fn reveal(&mut self, vy: u16, h: u16) -> bool {
        let old = self.off;
        if vy < self.off {
            self.off = vy;
        } else if vy + h > self.off + self.view {
            self.off = (vy + h).saturating_sub(self.view);
        }
        old != self.off
    }
}

/// Lays out rows top to bottom in virtual coordinates and returns the screen rect of the
/// rows that are fully visible at the current scroll offset.
pub struct Flow<'s> {
    pub area: Rect,
    y: u16,
    s: &'s mut Scroll,
}

impl<'s> Flow<'s> {
    pub fn new(area: Rect, s: &'s mut Scroll) -> Self {
        s.view = area.height;
        s.off = s.off.min(s.max());
        Self { area, y: 0, s }
    }

    /// Virtual row of the next row.
    pub fn vy(&self) -> u16 {
        self.y
    }

    /// Take `h` rows; Some(rect) when they are visible.
    pub fn next(&mut self, h: u16) -> Option<Rect> {
        let vy = self.y;
        self.y += h;
        let off = self.s.off;
        (vy >= off && vy + h <= off + self.area.height)
            .then(|| Rect::new(self.area.x, self.area.y + vy - off, self.area.width, h))
    }

    pub fn gap(&mut self, h: u16) {
        self.y += h;
    }

    /// Record the content height (clamps the offset for the next frame).
    pub fn finish(self) {
        self.s.content = self.y;
        self.s.off = self.s.off.min(self.s.max());
    }
}

/// Vertical scrollbar in the last column of `area` (nothing when everything fits).
pub fn scrollbar(f: &mut Frame, area: Rect, s: &Scroll) {
    if s.content <= s.view || area.height == 0 || area.width == 0 {
        return;
    }
    let h = area.height;
    let thumb = ((u32::from(h) * u32::from(h)) / u32::from(s.content)).max(1) as u16;
    let room = h.saturating_sub(thumb);
    let top = if s.max() == 0 {
        0
    } else {
        ((u32::from(s.off) * u32::from(room)) / u32::from(s.max())) as u16
    };
    let x = area.right() - 1;
    for i in 0..h {
        let on = i >= top && i < top + thumb;
        f.render_widget(
            Paragraph::new(if on { "┃" } else { "│" }).style(if on {
                Style::default().fg(t::accent_c())
            } else {
                t::faint()
            }),
            Rect::new(x, area.y + i, 1, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focus_ring_cycles_both_ways() {
        let mut ui: Ui<u8> = Ui::default();
        ui.begin();
        for a in 1..=3 {
            ui.focusable(Some(Rect::new(0, a as u16, 3, 1)), a, None);
        }
        assert!(ui.cycle(false));
        assert_eq!(ui.focus, Some(1));
        ui.cycle(true);
        assert_eq!(ui.focus, Some(3));
        ui.cycle(false);
        assert_eq!(ui.focus, Some(1));
        // a target that disappears loses focus
        ui.begin();
        ui.focusable(Some(Rect::new(0, 0, 3, 1)), 2, None);
        ui.end();
        assert_eq!(ui.focus, None);
    }

    #[test]
    fn last_registered_hit_wins() {
        let mut ui: Ui<u8> = Ui::default();
        ui.hit(Rect::new(0, 0, 10, 10), 1);
        ui.hit(Rect::new(2, 2, 2, 2), 2);
        assert_eq!(ui.at(3, 3), Some(2));
        assert_eq!(ui.at(0, 0), Some(1));
        assert_eq!(ui.at(20, 0), None);
    }

    #[test]
    fn flow_shows_only_visible_rows() {
        let mut s = Scroll::default();
        let area = Rect::new(0, 5, 10, 3);
        let mut fl = Flow::new(area, &mut s);
        let v: Vec<bool> = (0..6).map(|_| fl.next(1).is_some()).collect();
        fl.finish();
        assert_eq!(v, [true, true, true, false, false, false]);
        assert_eq!(s.content, 6);
        assert!(s.by(10));
        assert_eq!(s.off, 3);
        assert!(s.reveal(0, 1));
        assert_eq!(s.off, 0);
    }

    #[test]
    fn scrollbar_drag_and_double_click() {
        let mut ui: Ui<u8> = Ui::default();
        ui.begin();
        let mut s = Scroll {
            off: 0,
            content: 100,
            view: 10,
        };
        let bar = Rect::new(9, 0, 1, 10);
        ui.bars.push((bar, 7));
        let ev = |kind, row| MouseEvent {
            kind,
            column: 9,
            row,
            modifiers: crossterm::event::KeyModifiers::NONE,
        };
        let op = ui
            .scroll_op(&ev(MouseEventKind::Down(MouseButton::Left), 9))
            .unwrap();
        assert_eq!(op.target(), Some(7));
        assert!(op.apply(&mut s, 2));
        assert_eq!(s.off, s.max());
        let op = ui
            .scroll_op(&ev(MouseEventKind::Drag(MouseButton::Left), 0))
            .unwrap();
        op.apply(&mut s, 2);
        assert_eq!(s.off, 0);
        assert_eq!(
            ui.scroll_op(&ev(MouseEventKind::Up(MouseButton::Left), 0)),
            Some(ScrollOp::Release)
        );
        assert_eq!(
            ui.scroll_op(&ev(MouseEventKind::Drag(MouseButton::Left), 5)),
            None
        );
        assert!(!ui.click(1));
        assert!(ui.click(1));
        assert!(!ui.click(1));
        assert!(!ui.click(2));
    }

    #[test]
    fn clip_and_tail() {
        assert_eq!(clip("abcdef", 4), "abc…");
        assert_eq!(clip("abc", 4), "abc");
        assert_eq!(tail("abcdef", 4), "…def");
    }
}
