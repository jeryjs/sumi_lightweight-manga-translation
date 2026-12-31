//! Switchable palettes. `system` uses the terminal's own colours (ANSI named colours + default
//! background); the others are true-colour palettes.
//!
//! Every highlight goes through a role function here (button, chip, hot row, field, gauge,
//! selection, badge). Under `system` no role paints a Black / DarkGray background: those read as
//! "blacked out" on many schemes. Highlights use reverse video of an ANSI foreground instead,
//! which keeps the terminal's own fg/bg contrast on dark and light schemes alike. `faint` adds DIM
//! so it stays distinct from `muted` (both are ANSI 8 under `system`).

use std::sync::atomic::{AtomicUsize, Ordering};

use ratatui::style::{Color, Modifier, Style};

pub use sumi::palette::{PALETTES, Palette};

pub use sumi::config::THEMES as THEME_NAMES;

static CURRENT: AtomicUsize = AtomicUsize::new(0);

pub fn set(name: &str) {
    if let Some(i) = PALETTES.iter().position(|p| p.name == name) {
        CURRENT.store(i, Ordering::Relaxed);
    }
}

/// Cycle to the next palette; returns its name.
pub fn cycle() -> &'static str {
    let i = (CURRENT.load(Ordering::Relaxed) + 1) % PALETTES.len();
    CURRENT.store(i, Ordering::Relaxed);
    PALETTES[i].name
}

pub fn p() -> &'static Palette {
    &PALETTES[CURRENT.load(Ordering::Relaxed)]
}

/// The terminal's own colours: highlights by reverse video, never a dark background.
pub fn sys() -> bool {
    p().bg == Color::Reset
}

const REV: Modifier = Modifier::REVERSED;
const BOLD: Modifier = Modifier::BOLD;

/// A block of colour `c` with the terminal background as text (system) or `fg` on `c`.
fn block(c: Color, fg: Color) -> Style {
    if sys() {
        Style::default().fg(c).add_modifier(REV)
    } else {
        Style::default().fg(fg).bg(c)
    }
}

pub fn text() -> Color {
    p().text
}
pub fn accent_c() -> Color {
    p().accent
}
pub fn secondary_style() -> Style {
    Style::default().fg(secondary())
}

pub fn secondary() -> Color {
    p().secondary
}
pub fn ok() -> Color {
    p().ok
}
pub fn warn() -> Color {
    p().warn
}

pub fn base() -> Style {
    Style::default().fg(p().text).bg(p().bg)
}

pub fn panel() -> Style {
    Style::default().fg(p().text).bg(p().panel)
}

pub fn muted() -> Style {
    Style::default().fg(p().muted)
}

pub fn faint() -> Style {
    let s = Style::default().fg(p().faint);
    if sys() {
        s.add_modifier(Modifier::DIM)
    } else {
        s
    }
}

pub fn accent() -> Style {
    Style::default().fg(p().accent).add_modifier(BOLD)
}

pub fn title() -> Style {
    Style::default().fg(p().text).add_modifier(BOLD)
}

/// Brand badge (墨) and the active tab.
pub fn badge() -> Style {
    block(p().accent, p().on_accent).add_modifier(BOLD)
}

pub fn border(active: bool) -> Style {
    Style::default().fg(if active { p().accent } else { p().faint })
}

/// Button style for (enabled, hovered, primary).
pub fn button(enabled: bool, hovered: bool, primary: bool) -> Style {
    let c = p();
    match (enabled, hovered, primary) {
        (false, _, _) if sys() => faint(),
        (false, _, _) => Style::default().fg(c.faint),
        (true, true, true) => block(c.warn, c.on_accent).add_modifier(BOLD),
        (true, false, true) => block(c.accent, c.on_accent).add_modifier(BOLD),
        (true, true, false) => block(c.accent, c.on_accent).add_modifier(BOLD),
        // system: plain terminal fg, underlined; reverse video stays for hover / primary only, so
        // idle buttons are not heavy slabs on light schemes
        (true, false, false) if sys() => Style::default().add_modifier(Modifier::UNDERLINED),
        (true, false, false) => Style::default().fg(c.text).bg(c.faint),
    }
}

/// Toggle chip style: on = an ok-coloured block, off = plain text (its `○` says off).
pub fn chip(on: bool, hovered: bool) -> Style {
    let c = p();
    let s = if on {
        block(c.ok, c.on_accent).add_modifier(BOLD)
    } else if sys() {
        Style::default()
    } else {
        Style::default().fg(c.text).bg(c.faint)
    };
    if hovered {
        s.add_modifier(Modifier::UNDERLINED)
    } else {
        s
    }
}

/// A hovered / selected list row (the whole row).
pub fn hot_row() -> Style {
    if sys() {
        Style::default().add_modifier(REV)
    } else {
        Style::default().bg(p().faint)
    }
}

/// Text drawn on a hot row: plain so reverse video keeps it readable.
pub fn on_hot() -> Style {
    if sys() {
        Style::default().add_modifier(BOLD)
    } else {
        title()
    }
}

/// A focused text field.
pub fn field(focused: bool) -> Style {
    match (focused, sys()) {
        (false, _) => Style::default().fg(secondary()),
        (true, true) => Style::default().add_modifier(Modifier::UNDERLINED),
        (true, false) => Style::default().fg(p().text).bg(p().faint),
    }
}

/// Selected text in a field.
pub fn selection() -> Style {
    block(p().accent, p().panel)
}

/// Gauge: filled part in the accent, the rest a track that is never black.
pub fn gauge() -> Style {
    if sys() {
        Style::default().fg(p().accent)
    } else {
        Style::default().fg(p().accent).bg(p().faint)
    }
}

/// Search-match highlight.
pub fn mark() -> Style {
    block(p().warn, p().on_accent)
}

/// Toasts by kind.
pub fn toast(kind: super::toast::Kind) -> Style {
    use super::toast::Kind;
    let c = match kind {
        Kind::Info => p().accent,
        Kind::Ok => p().ok,
        Kind::Warn => p().warn,
        Kind::Error => p().error,
    };
    block(c, p().on_accent).add_modifier(BOLD)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No role paints Black or DarkGray behind text under `system` (blacked-out buttons).
    #[test]
    fn system_highlights_never_use_a_dark_background() {
        set("system");
        let mut styles = vec![badge(), hot_row(), on_hot(), selection(), gauge(), mark()];
        for e in [false, true] {
            for h in [false, true] {
                for pr in [false, true] {
                    styles.push(button(e, h, pr));
                }
                styles.push(chip(e, h));
                styles.push(field(h));
            }
        }
        for s in styles {
            assert!(
                !matches!(s.bg, Some(Color::Black | Color::DarkGray)),
                "{s:?}"
            );
            assert!(s.bg.is_none() || s.bg == Some(Color::Reset), "{s:?}");
        }
        // an idle button is not a reverse-video slab (light terminals); hover / primary are
        assert!(!button(true, false, false).add_modifier.contains(REV));
        assert!(button(true, true, false).add_modifier.contains(REV));
        assert!(button(true, false, true).add_modifier.contains(REV));
        // muted and faint render differently
        assert_ne!(muted(), faint());
        set("ai");
        assert!(hot_row().bg.is_some());
        set("system");
    }
}
