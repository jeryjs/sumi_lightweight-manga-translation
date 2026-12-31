//! Toasts: transient status messages stacked in the bottom-right corner, each with a kind and a
//! lifetime, drawn by the shell above every layer. They replace the single `status` string that
//! every action used to overwrite (a fast second message hid the first). Persistent facts (a
//! missing model, the server URL) are drawn by their views; only events become toasts.

use std::time::{Duration, Instant};

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};

use super::theme as t;
use super::widgets::{clip, width};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Info,
    Ok,
    Warn,
    Error,
}

impl Kind {
    /// Kind of a finished batch: all pages ok -> Ok, some failed -> Warn, none ok -> Error;
    /// a cancelled batch is a Warn, an empty one Info.
    pub fn batch(ok: usize, failed: usize, cancelled: bool) -> Kind {
        match (ok, failed) {
            _ if cancelled => Kind::Warn,
            (0, 0) => Kind::Info,
            (_, 0) => Kind::Ok,
            (0, _) => Kind::Error,
            _ => Kind::Warn,
        }
    }

    fn icon(self) -> &'static str {
        match self {
            Kind::Info => "ℹ",
            Kind::Ok => "✓",
            Kind::Warn => "⚠",
            Kind::Error => "✗",
        }
    }

    fn life(self) -> Duration {
        match self {
            Kind::Info | Kind::Ok => Duration::from_secs(4),
            Kind::Warn => Duration::from_secs(7),
            Kind::Error => Duration::from_secs(10),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Toast {
    pub kind: Kind,
    pub text: String,
    until: Instant,
}

/// Newest last; at most [`MAX`] kept.
#[derive(Debug, Default)]
pub struct Toasts {
    list: Vec<Toast>,
}

const MAX: usize = 4;

impl Toasts {
    pub fn push(&mut self, kind: Kind, text: impl Into<String>) {
        let text = text.into();
        let until = Instant::now() + kind.life();
        // the same message again refreshes it instead of stacking
        if let Some(x) = self.list.iter_mut().find(|x| x.text == text) {
            x.until = until;
            x.kind = kind;
            return;
        }
        self.list.push(Toast { kind, text, until });
        if self.list.len() > MAX {
            self.list.remove(0);
        }
    }

    /// Drop expired toasts; true when one went away (redraw).
    pub fn expire(&mut self, now: Instant) -> bool {
        let n = self.list.len();
        self.list.retain(|x| x.until > now);
        n != self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// The newest message.
    #[cfg(test)]
    pub fn last(&self) -> Option<&Toast> {
        self.list.last()
    }

    /// Click on a toast dismisses it.
    pub fn dismiss_at(&mut self, area: Rect, x: u16, y: u16) -> bool {
        let rects = self.rects(area);
        if let Some(i) = rects
            .iter()
            .position(|r| r.contains(ratatui::layout::Position { x, y }))
        {
            self.list.remove(i);
            return true;
        }
        false
    }

    /// Screen rect of each toast (same order as the list), stacked up from the bottom right
    /// above the last row (footers keep their hint line).
    fn rects(&self, area: Rect) -> Vec<Rect> {
        let maxw = (area.width.saturating_sub(4)).min(72);
        // above the footers (button row + hint line)
        let mut y = area.bottom().saturating_sub(4);
        let mut out = vec![Rect::default(); self.list.len()];
        for (i, x) in self.list.iter().enumerate().rev() {
            if y <= area.y + 1 {
                break;
            }
            let w = (width(&x.text) + 5).min(maxw);
            out[i] = Rect::new(area.right().saturating_sub(w + 1), y, w, 1);
            y -= 1;
        }
        out
    }

    pub fn draw(&self, f: &mut Frame, area: Rect) {
        for (x, r) in self.list.iter().zip(self.rects(area)) {
            if r.width == 0 {
                continue;
            }
            f.render_widget(Clear, r);
            let st = t::toast(x.kind);
            let body = clip(&x.text, usize::from(r.width.saturating_sub(4)));
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(format!(" {} ", x.kind.icon()), st),
                    Span::styled(format!("{body} "), st),
                ]))
                .style(st),
                r,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_dedup_expire() {
        let mut t = Toasts::default();
        t.push(Kind::Info, "a");
        t.push(Kind::Ok, "b");
        t.push(Kind::Info, "a");
        assert_eq!(t.list.len(), 2);
        for i in 0..6 {
            t.push(Kind::Info, format!("x{i}"));
        }
        assert_eq!(t.list.len(), MAX);
        assert!(t.expire(Instant::now() + Duration::from_secs(60)));
        assert!(t.is_empty());
    }

    #[test]
    fn batch_kind_follows_the_counts() {
        // owner bug: "done — 4 ok, 0 failed" was a red error (the old wording guess saw "failed")
        assert_eq!(Kind::batch(4, 0, false), Kind::Ok);
        assert_eq!(Kind::batch(3, 1, false), Kind::Warn);
        assert_eq!(Kind::batch(0, 4, false), Kind::Error);
        assert_eq!(Kind::batch(4, 0, true), Kind::Warn);
        assert_eq!(Kind::batch(0, 0, false), Kind::Info);
    }

    #[test]
    fn toasts_stack_bottom_right_and_dismiss() {
        let mut t = Toasts::default();
        t.push(Kind::Info, "first");
        t.push(Kind::Warn, "second");
        let area = Rect::new(0, 0, 80, 24);
        let r = t.rects(area);
        assert_eq!(r[1].y, 20);
        assert_eq!(r[0].y, 19);
        assert_eq!(r[1].right(), 79);
        assert!(t.dismiss_at(area, r[0].x + 1, r[0].y));
        assert_eq!(t.last().map(|x| x.text.as_str()), Some("second"));
    }
}
