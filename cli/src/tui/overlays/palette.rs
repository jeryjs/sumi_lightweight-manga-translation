//! Command palette (Ctrl+K / `:`): every command of the layer below plus the global ones, with
//! their keys, filtered as you type. Enter or a click runs the command on the layer below.

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::super::commands::{BINDINGS, Binding, Cmd, Scope};
use super::super::shell::{Effect, Layer, centered, overlay_box};
use super::super::state::State;
use super::super::theme as t;
use super::super::widgets::text_input::{Edit, TextInput};
use super::super::widgets::{Flow, Scroll, Ui, clip, line, row_bg, scrollbar};

#[derive(Debug, Clone, Copy, PartialEq)]
enum A {
    Query,
    Row(usize),
}

/// Commands that make no sense from the palette.
fn listed(b: &Binding) -> bool {
    !matches!(
        b.cmd,
        Cmd::Palette | Cmd::FocusNext | Cmd::FocusPrev | Cmd::Activate | Cmd::Close
    )
}

pub struct Palette {
    below: Scope,
    query: TextInput,
    sel: usize,
    scroll: Scroll,
    ui: Ui<A>,
    area: Rect,
    list: Rect,
}

impl Palette {
    pub fn new(below: Scope) -> Self {
        Self {
            below,
            query: TextInput::new(""),
            sel: 0,
            scroll: Scroll::default(),
            ui: Ui::default(),
            area: Rect::default(),
            list: Rect::default(),
        }
    }

    fn items(&self) -> Vec<&'static Binding> {
        let q = self.query.value().to_lowercase();
        let words: Vec<&str> = q.split_whitespace().collect();
        BINDINGS
            .iter()
            .filter(|b| (b.scope == self.below || b.scope == Scope::Global) && listed(b))
            .filter(|b| {
                let hay =
                    format!("{} {} {}", b.title, b.scope.label(), b.keys_label()).to_lowercase();
                words.iter().all(|w| hay.contains(w))
            })
            .collect()
    }

    fn run(&self, i: usize) -> Option<Effect> {
        self.items().get(i).map(|b| Effect::Run(b.cmd))
    }
}

impl Layer for Palette {
    fn scope(&self) -> Scope {
        Scope::Palette
    }

    fn bounds(&self) -> Option<Rect> {
        Some(self.area)
    }

    fn editing(&self) -> bool {
        true
    }

    fn draw(&mut self, f: &mut Frame, area: Rect, _st: &State) {
        let items = self.items();
        self.sel = self.sel.min(items.len().saturating_sub(1));
        let h = (items.len() as u16 + 5).clamp(8, 24);
        self.area = centered(area, 72, h);
        let inner = overlay_box(
            f,
            self.area,
            "Commands",
            "type to filter · ↑/↓ · Enter run · Esc close",
        );
        self.ui.begin();
        let x0 = inner.x + 1;
        let iw = inner.width.saturating_sub(2);
        let qr = Rect::new(x0 + 2, inner.y, iw.saturating_sub(2), 1);
        line(
            f,
            Rect::new(x0, inner.y, 2, 1),
            Line::styled("› ", t::accent()),
        );
        self.ui.focusable(Some(qr), A::Query, None);
        if self.ui.focus.is_none() {
            self.ui.focus = Some(A::Query);
        }
        self.query.draw(f, qr, true, "search commands…");
        self.list = Rect::new(x0, inner.y + 2, iw, inner.height.saturating_sub(2));
        self.ui.scroll_region(self.list, A::Query);
        self.scroll.reveal(self.sel as u16, 1);
        let mut fl = Flow::new(self.list, &mut self.scroll);
        let w = usize::from(iw.saturating_sub(1));
        for (i, b) in items.iter().enumerate() {
            let Some(r) = fl.next(1) else { continue };
            let r = Rect::new(r.x, r.y, r.width.saturating_sub(1), 1);
            let hot = i == self.sel || self.ui.hovered(A::Row(i));
            row_bg(f, r, hot);
            let keys = b.keys_label();
            let scope = if b.scope == Scope::Global {
                ""
            } else {
                b.scope.label()
            };
            let right = format!("{scope}  {keys} ");
            let lw = w.saturating_sub(right.chars().count() + 1);
            let left = format!("{:<lw$}", clip(&format!(" {}", b.title), lw));
            line(
                f,
                r,
                Line::from(vec![
                    Span::styled(
                        left,
                        if i == self.sel {
                            t::title()
                        } else {
                            Style::default().fg(t::text())
                        },
                    ),
                    Span::styled(format!("{scope}  "), t::faint()),
                    Span::styled(format!("{keys} "), t::accent()),
                ]),
            );
            self.ui.hit(r, A::Row(i));
        }
        if items.is_empty() {
            line(
                f,
                self.list,
                Line::styled(" no matching command", t::muted()),
            );
        }
        fl.finish();
        scrollbar(f, self.list, &self.scroll);
        self.ui.end();
    }

    fn command(&mut self, c: Cmd, _st: &mut State) -> Option<Effect> {
        (c == Cmd::Close).then_some(Effect::Close)
    }

    fn key(&mut self, k: KeyEvent, _st: &mut State) -> Option<Effect> {
        let n = self.items().len();
        match k.code {
            KeyCode::Esc => Some(Effect::Close),
            KeyCode::Enter => self.run(self.sel),
            KeyCode::Up => {
                self.sel = self.sel.saturating_sub(1);
                Some(Effect::Redraw)
            }
            KeyCode::Down => {
                self.sel = (self.sel + 1).min(n.saturating_sub(1));
                Some(Effect::Redraw)
            }
            KeyCode::PageUp => {
                self.sel = self.sel.saturating_sub(10);
                Some(Effect::Redraw)
            }
            KeyCode::PageDown => {
                self.sel = (self.sel + 10).min(n.saturating_sub(1));
                Some(Effect::Redraw)
            }
            _ => match self.query.key(k) {
                Edit::Ignored => None,
                Edit::Moved => Some(Effect::Redraw),
                Edit::Changed => {
                    self.sel = 0;
                    self.scroll.off = 0;
                    Some(Effect::Redraw)
                }
            },
        }
    }

    fn mouse(&mut self, m: MouseEvent, _st: &mut State) -> Option<Effect> {
        match m.kind {
            MouseEventKind::Moved => self.ui.hover_at(m.column, m.row).then_some(Effect::Redraw),
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                let d = if m.kind == MouseEventKind::ScrollUp {
                    -1
                } else {
                    1
                };
                let n = self.items().len();
                self.sel = (self.sel as i32 + d).clamp(0, n.saturating_sub(1) as i32) as usize;
                Some(Effect::Redraw)
            }
            MouseEventKind::Down(MouseButton::Left) => match self.ui.at(m.column, m.row) {
                Some(A::Row(i)) => self.run(i),
                Some(A::Query) => Some(Effect::Redraw),
                None => None,
            },
            _ => None,
        }
    }

    fn paste(&mut self, text: &str, _st: &mut State) -> Option<Effect> {
        self.query.insert(text);
        self.sel = 0;
        Some(Effect::Redraw)
    }

    fn focus(&mut self, back: bool) -> bool {
        let n = self.items().len().max(1);
        self.sel = if back {
            (self.sel + n - 1) % n
        } else {
            (self.sel + 1) % n
        };
        true
    }

    fn activate(&mut self, _st: &mut State) -> Option<Effect> {
        self.run(self.sel)
    }
}
