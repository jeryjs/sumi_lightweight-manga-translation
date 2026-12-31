//! Single-line text field: cursor, selection (Shift+arrows, Ctrl+A, mouse click positions the
//! cursor), word moves and deletes, paste (bracketed paste or Ctrl+V via the shell) into the
//! focused field, horizontal scrolling, and a secret mode with a fixed-width mask + reveal.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::super::theme as t;

/// What a key did to the field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edit {
    /// not a field key; let the caller handle it
    Ignored,
    /// handled, value unchanged (cursor / selection moved)
    Moved,
    /// handled, value changed
    Changed,
}

#[derive(Debug, Clone, Default)]
pub struct TextInput {
    chars: Vec<char>,
    /// cursor as a char index (0..=len)
    cursor: usize,
    /// selection anchor; the selection is anchor..cursor
    anchor: Option<usize>,
    /// first visible char (horizontal scroll)
    scroll: usize,
    pub secret: bool,
    pub reveal: bool,
}

impl TextInput {
    pub fn new(v: &str) -> Self {
        let chars: Vec<char> = v.chars().collect();
        Self {
            cursor: chars.len(),
            chars,
            ..Self::default()
        }
    }

    pub fn secret(v: &str) -> Self {
        Self {
            secret: true,
            ..Self::new(v)
        }
    }

    pub fn value(&self) -> String {
        self.chars.iter().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    pub fn set(&mut self, v: &str) {
        self.chars = v.chars().collect();
        self.cursor = self.chars.len();
        self.anchor = None;
    }

    /// Selected range (start, end), if non-empty.
    pub fn selection(&self) -> Option<(usize, usize)> {
        let a = self.anchor?;
        (a != self.cursor).then(|| (a.min(self.cursor), a.max(self.cursor)))
    }

    pub fn select_all(&mut self) {
        self.anchor = Some(0);
        self.cursor = self.chars.len();
    }

    fn delete_selection(&mut self) -> bool {
        match self.selection() {
            Some((a, b)) => {
                self.chars.drain(a..b);
                self.cursor = a;
                self.anchor = None;
                true
            }
            None => {
                self.anchor = None;
                false
            }
        }
    }

    /// Insert text at the cursor (replacing the selection). Line breaks and control characters
    /// are dropped: the field is one line (a pasted key often ends in a newline).
    pub fn insert(&mut self, s: &str) {
        self.delete_selection();
        let add: Vec<char> = s.chars().filter(|c| !c.is_control()).collect();
        let n = add.len();
        self.chars.splice(self.cursor..self.cursor, add);
        self.cursor += n;
    }

    fn word_left(&self, from: usize) -> usize {
        let mut i = from;
        while i > 0 && self.chars[i - 1].is_whitespace() {
            i -= 1;
        }
        while i > 0 && !is_sep(self.chars[i - 1]) {
            i -= 1;
        }
        if i == from && i > 0 {
            i -= 1;
        }
        i
    }

    fn word_right(&self, from: usize) -> usize {
        let n = self.chars.len();
        let mut i = from;
        while i < n && !is_sep(self.chars[i]) {
            i += 1;
        }
        while i < n && self.chars[i].is_whitespace() {
            i += 1;
        }
        if i == from && i < n {
            i += 1;
        }
        i
    }

    fn move_to(&mut self, to: usize, select: bool) {
        if select {
            self.anchor.get_or_insert(self.cursor);
        } else {
            self.anchor = None;
        }
        self.cursor = to.min(self.chars.len());
    }

    /// Handle an editing key.
    pub fn key(&mut self, k: KeyEvent) -> Edit {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let shift = k.modifiers.contains(KeyModifiers::SHIFT);
        let n = self.chars.len();
        match k.code {
            KeyCode::Left if ctrl => self.move_to(self.word_left(self.cursor), shift),
            KeyCode::Right if ctrl => self.move_to(self.word_right(self.cursor), shift),
            KeyCode::Left => {
                if !shift && let Some((a, _)) = self.selection() {
                    self.move_to(a, false)
                } else {
                    self.move_to(self.cursor.saturating_sub(1), shift)
                }
            }
            KeyCode::Right => {
                if !shift && let Some((_, b)) = self.selection() {
                    self.move_to(b, false)
                } else {
                    self.move_to(self.cursor + 1, shift)
                }
            }
            KeyCode::Home => self.move_to(0, shift),
            KeyCode::End => self.move_to(n, shift),
            KeyCode::Char('a') if ctrl => self.select_all(),
            KeyCode::Backspace | KeyCode::Char('w') | KeyCode::Char('h')
                if ctrl || matches!(k.code, KeyCode::Backspace) =>
            {
                if self.delete_selection() {
                    return Edit::Changed;
                }
                let word = ctrl && !matches!(k.code, KeyCode::Char('h'));
                let from = if word {
                    self.word_left(self.cursor)
                } else {
                    self.cursor.saturating_sub(1)
                };
                if from == self.cursor {
                    return Edit::Moved;
                }
                self.chars.drain(from..self.cursor);
                self.cursor = from;
                return Edit::Changed;
            }
            KeyCode::Delete => {
                if self.delete_selection() {
                    return Edit::Changed;
                }
                let to = if ctrl {
                    self.word_right(self.cursor)
                } else {
                    (self.cursor + 1).min(n)
                };
                if to == self.cursor {
                    return Edit::Moved;
                }
                self.chars.drain(self.cursor..to);
                return Edit::Changed;
            }
            KeyCode::Char('u') if ctrl => {
                self.anchor = None;
                if self.cursor == 0 {
                    return Edit::Moved;
                }
                self.chars.drain(..self.cursor);
                self.cursor = 0;
                return Edit::Changed;
            }
            KeyCode::Char('r') if ctrl && self.secret => self.reveal = !self.reveal,
            KeyCode::Char(c) if !ctrl || k.modifiers.contains(KeyModifiers::ALT) => {
                self.insert(&c.to_string());
                return Edit::Changed;
            }
            _ => return Edit::Ignored,
        }
        Edit::Moved
    }

    /// Characters as shown (mask for secrets).
    fn shown(&self) -> Vec<char> {
        if self.secret && !self.reveal {
            Vec::new()
        } else {
            self.chars.clone()
        }
    }

    /// Place the cursor at screen column `x` of a field drawn at `r` (mouse click).
    pub fn click(&mut self, r: Rect, x: u16) {
        self.anchor = None;
        if self.secret && !self.reveal {
            self.cursor = self.chars.len();
            return;
        }
        let col = usize::from(x.saturating_sub(r.x));
        self.cursor = (self.scroll + col).min(self.chars.len());
    }

    /// Draw the field into `r` (one row). Focused fields show the cursor and selection.
    pub fn draw(&mut self, f: &mut Frame, r: Rect, focused: bool, placeholder: &str) {
        if r.width == 0 {
            return;
        }
        let base = if focused {
            Style::default().fg(t::text()).bg(t::faint_c())
        } else {
            Style::default().fg(t::secondary())
        };
        f.render_widget(Paragraph::new("").style(base), r);
        if self.secret && !self.reveal {
            // fixed width: never reveals the key length
            let txt = if self.chars.is_empty() {
                Span::styled(placeholder.to_string(), base.patch(t::faint()))
            } else {
                Span::styled("•••••••• set", base)
            };
            let mut spans = vec![txt];
            if focused {
                spans.push(Span::styled(" ", base.add_modifier(Modifier::REVERSED)));
            }
            f.render_widget(Paragraph::new(Line::from(spans)).style(base), r);
            return;
        }
        let shown = self.shown();
        if shown.is_empty() && !focused {
            f.render_widget(
                Paragraph::new(Span::styled(placeholder.to_string(), t::faint())),
                r,
            );
            return;
        }
        // keep the cursor visible: one cell at the end for it
        let w = usize::from(r.width).saturating_sub(1).max(1);
        if self.cursor < self.scroll {
            self.scroll = self.cursor;
        } else if self.cursor >= self.scroll + w {
            self.scroll = self.cursor + 1 - w;
        }
        self.scroll = self.scroll.min(shown.len());
        let sel = if focused { self.selection() } else { None };
        let mut spans = Vec::new();
        let end = (self.scroll + w).min(shown.len());
        for (i, c) in shown.iter().enumerate().take(end).skip(self.scroll) {
            let mut st = base;
            if sel.is_some_and(|(a, b)| i >= a && i < b) {
                st = Style::default().fg(t::panel_bg()).bg(t::accent_c());
            }
            if focused && i == self.cursor {
                st = st.add_modifier(Modifier::REVERSED);
            }
            spans.push(Span::styled(c.to_string(), st));
        }
        if focused && self.cursor >= end {
            spans.push(Span::styled(" ", base.add_modifier(Modifier::REVERSED)));
        }
        f.render_widget(Paragraph::new(Line::from(spans)).style(base), r);
    }
}

fn is_sep(c: char) -> bool {
    c.is_whitespace() || matches!(c, '/' | '\\' | '.' | ':' | '-' | '_' | '?' | '&' | '=')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(code: KeyCode, m: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, m)
    }
    const N: KeyModifiers = KeyModifiers::NONE;

    #[test]
    fn insert_move_delete() {
        let mut ti = TextInput::new("helo");
        ti.key(k(KeyCode::Left, N));
        assert_eq!(ti.key(k(KeyCode::Char('l'), N)), Edit::Changed);
        assert_eq!(ti.value(), "hello");
        ti.key(k(KeyCode::Home, N));
        ti.key(k(KeyCode::Delete, N));
        assert_eq!(ti.value(), "ello");
        ti.key(k(KeyCode::End, N));
        ti.key(k(KeyCode::Backspace, N));
        assert_eq!(ti.value(), "ell");
    }

    #[test]
    fn selection_replace_and_paste_strips_newlines() {
        let mut ti = TextInput::new("old value");
        ti.key(k(KeyCode::Char('a'), KeyModifiers::CONTROL));
        ti.insert("sk-abc\r\n");
        assert_eq!(ti.value(), "sk-abc");
        ti.key(k(KeyCode::Left, KeyModifiers::SHIFT));
        ti.key(k(KeyCode::Left, KeyModifiers::SHIFT));
        assert_eq!(ti.selection(), Some((4, 6)));
        ti.key(k(KeyCode::Backspace, N));
        assert_eq!(ti.value(), "sk-a");
    }

    #[test]
    fn word_delete() {
        let mut ti = TextInput::new("https://api.example.com/v1");
        ti.key(k(KeyCode::Char('w'), KeyModifiers::CONTROL));
        assert_eq!(ti.value(), "https://api.example.com/");
        ti.key(k(KeyCode::Backspace, KeyModifiers::CONTROL));
        assert_eq!(ti.value(), "https://api.example.com");
    }

    #[test]
    fn ctrl_letters_are_not_typed() {
        let mut ti = TextInput::new("");
        assert_eq!(
            ti.key(k(KeyCode::Char('k'), KeyModifiers::CONTROL)),
            Edit::Ignored
        );
        assert!(ti.is_empty());
    }
}
