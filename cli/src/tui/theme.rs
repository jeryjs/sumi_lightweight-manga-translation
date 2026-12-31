//! Switchable palettes. `system` uses the terminal's own colours (ANSI named colours +
//! default background); the others are true-colour palettes.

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

pub fn panel_bg() -> Color {
    p().panel
}
pub fn text() -> Color {
    p().text
}
pub fn faint_c() -> Color {
    p().faint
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
    Style::default().fg(p().faint)
}

pub fn accent() -> Style {
    Style::default().fg(p().accent).add_modifier(Modifier::BOLD)
}

pub fn title() -> Style {
    Style::default().fg(p().text).add_modifier(Modifier::BOLD)
}

/// Brand badge (墨) in the header.
pub fn badge() -> Style {
    Style::default()
        .fg(p().on_accent)
        .bg(p().accent)
        .add_modifier(Modifier::BOLD)
}

pub fn border(active: bool) -> Style {
    Style::default().fg(if active { p().accent } else { p().faint })
}

/// Button style for (enabled, hovered, primary).
pub fn button(enabled: bool, hovered: bool, primary: bool) -> Style {
    let c = p();
    match (enabled, hovered, primary) {
        (false, _, _) => Style::default().fg(c.faint),
        (true, true, true) => Style::default()
            .fg(c.on_accent)
            .bg(c.warn)
            .add_modifier(Modifier::BOLD),
        (true, false, true) => Style::default()
            .fg(c.on_accent)
            .bg(c.accent)
            .add_modifier(Modifier::BOLD),
        (true, true, false) => Style::default()
            .fg(c.on_accent)
            .bg(c.text)
            .add_modifier(Modifier::BOLD),
        (true, false, false) => Style::default().fg(c.text).bg(c.faint),
    }
}

/// Toggle chip style.
pub fn chip(on: bool, hovered: bool) -> Style {
    let c = p();
    let s = if on {
        Style::default()
            .fg(c.on_accent)
            .bg(c.ok)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(c.muted).bg(c.faint)
    };
    if hovered {
        s.add_modifier(Modifier::UNDERLINED)
    } else {
        s
    }
}
