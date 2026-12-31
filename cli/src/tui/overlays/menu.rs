//! Context menu (right-click): a small overlay at the pointer with the actions that fit the
//! target. Copy, open and cancel-job run here; anything specific to the view that opened the menu
//! comes back to it as [`Effect::Pick`] (the view keeps what each index means).

use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear};

use super::super::clipboard;
use super::super::commands::{Cmd, Scope};
use super::super::shell::{Effect, Layer};
use super::super::state::{State, open_path};
use super::super::theme as t;
use super::super::widgets::{Ui, clip, line, row_bg, width};

/// What an entry does.
#[derive(Debug, Clone, PartialEq)]
pub enum Do {
    Copy(String),
    Open(PathBuf),
    CancelJob(String),
    /// handed back to the view that opened the menu ([`Layer::on_menu`])
    Local(usize),
}

#[derive(Debug, Clone)]
pub struct Entry {
    pub label: String,
    pub act: Do,
    pub enabled: bool,
}

impl Entry {
    pub fn new(label: impl Into<String>, act: Do) -> Self {
        Self {
            label: label.into(),
            act,
            enabled: true,
        }
    }

    pub fn enabled(mut self, on: bool) -> Self {
        self.enabled = on;
        self
    }
}

pub struct Menu {
    at: (u16, u16),
    title: String,
    items: Vec<Entry>,
    sel: usize,
    ui: Ui<usize>,
    area: Rect,
}

impl Menu {
    /// A menu whose top-left corner sits at the pointer (moved inside the screen).
    pub fn new(at: (u16, u16), title: impl Into<String>, items: Vec<Entry>) -> Self {
        let sel = items.iter().position(|e| e.enabled).unwrap_or(0);
        Self {
            at,
            title: title.into(),
            items,
            sel,
            ui: Ui::default(),
            area: Rect::default(),
        }
    }

    fn run(&mut self, i: usize, st: &mut State) -> Option<Effect> {
        let e = self.items.get(i)?;
        if !e.enabled {
            return None;
        }
        match e.act.clone() {
            Do::Copy(text) => {
                clipboard::copy(text, &st.waker);
                Some(Effect::Close)
            }
            Do::Open(p) => {
                open_path(&p);
                Some(Effect::Close)
            }
            Do::CancelJob(id) => {
                st.cancel_job(&id);
                Some(Effect::Close)
            }
            Do::Local(k) => Some(Effect::Pick(k)),
        }
    }

    fn step(&mut self, d: isize) {
        let n = self.items.len();
        if n == 0 {
            return;
        }
        for k in 1..=n {
            let i = (self.sel as isize + d * k as isize).rem_euclid(n as isize) as usize;
            if self.items[i].enabled {
                self.sel = i;
                return;
            }
        }
    }
}

/// The menu rect for an anchor point: right / below the pointer, flipped to stay on screen.
fn place(screen: Rect, (x, y): (u16, u16), w: u16, h: u16) -> Rect {
    let w = w.min(screen.width);
    let h = h.min(screen.height);
    let x = if x + w <= screen.right() {
        x
    } else {
        screen.right().saturating_sub(w)
    };
    let y = if y + 1 + h <= screen.bottom() {
        y + 1
    } else {
        y.saturating_sub(h).max(screen.y)
    };
    Rect::new(x, y, w, h)
}

impl Layer for Menu {
    fn scope(&self) -> Scope {
        Scope::Menu
    }

    fn bounds(&self) -> Option<Rect> {
        Some(self.area)
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, _st: &State) {
        let w = self
            .items
            .iter()
            .map(|e| width(&e.label))
            .chain(std::iter::once(width(&self.title) + 2))
            .max()
            .unwrap_or(10)
            + 4;
        self.area = place(area, self.at, w, self.items.len() as u16 + 2);
        f.render_widget(Clear, self.area);
        let blk = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(t::border(true))
            .title(Line::from(Span::styled(
                format!(" {} ", clip(&self.title, usize::from(w.saturating_sub(4)))),
                t::faint(),
            )))
            .style(t::panel());
        let inner = blk.inner(self.area);
        f.render_widget(blk, self.area);
        self.ui.begin();
        for (i, e) in self.items.iter().enumerate() {
            if i as u16 >= inner.height {
                break;
            }
            let r = Rect::new(inner.x, inner.y + i as u16, inner.width, 1);
            let hot = e.enabled && (i == self.sel || self.ui.hovered(i));
            row_bg(f, r, hot);
            let st = match (e.enabled, hot) {
                (false, _) => t::faint(),
                (true, true) => t::on_hot(),
                (true, false) => t::title(),
            };
            line(
                f,
                r,
                Line::styled(
                    format!(
                        " {}",
                        clip(&e.label, usize::from(r.width.saturating_sub(1)))
                    ),
                    st,
                ),
            );
            if e.enabled {
                self.ui.focusable(Some(r), i, None);
            }
        }
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, _st: &mut State) -> Option<Effect> {
        (c == Cmd::Close).then_some(Effect::Close)
    }

    fn key(&mut self, k: KeyEvent, st: &mut State) -> Option<Effect> {
        match k.code {
            KeyCode::Up => self.step(-1),
            KeyCode::Down => self.step(1),
            KeyCode::Enter => return self.run(self.sel, st),
            _ => return None,
        }
        Some(Effect::Redraw)
    }

    fn mouse(&mut self, m: MouseEvent, st: &mut State) -> Option<Effect> {
        match m.kind {
            MouseEventKind::Moved => {
                let changed = self.ui.hover_at(m.column, m.row);
                if let Some(i) = self.ui.hover {
                    self.sel = i;
                }
                changed.then_some(Effect::Redraw)
            }
            MouseEventKind::Down(MouseButton::Left | MouseButton::Right) => {
                let i = self.ui.at(m.column, m.row)?;
                self.run(i, st)
            }
            _ => None,
        }
    }

    fn focus(&mut self, back: bool) -> bool {
        self.step(if back { -1 } else { 1 });
        true
    }

    fn activate(&mut self, st: &mut State) -> Option<Effect> {
        self.run(self.sel, st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_stays_on_screen() {
        let s = Rect::new(0, 0, 80, 24);
        assert_eq!(place(s, (10, 5), 20, 6), Rect::new(10, 6, 20, 6));
        // flips left at the right edge and up at the bottom
        assert_eq!(place(s, (75, 22), 20, 6), Rect::new(60, 16, 20, 6));
    }

    #[test]
    fn keyboard_skips_disabled_entries() {
        let mut m = Menu::new(
            (0, 0),
            "x",
            vec![
                Entry::new("a", Do::Local(0)).enabled(false),
                Entry::new("b", Do::Local(1)),
                Entry::new("c", Do::Local(2)).enabled(false),
                Entry::new("d", Do::Local(3)),
            ],
        );
        assert_eq!(m.sel, 1);
        m.step(1);
        assert_eq!(m.sel, 3);
        m.step(1);
        assert_eq!(m.sel, 1);
    }
}
