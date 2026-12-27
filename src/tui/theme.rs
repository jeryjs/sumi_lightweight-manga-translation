//! Sumi palette: ink black, paper white, vermilion seal accent (朱), indigo secondary.

use ratatui::style::{Color, Modifier, Style};

pub const INK: Color = Color::Rgb(18, 18, 22);
pub const PANEL: Color = Color::Rgb(26, 26, 32);
pub const PAPER: Color = Color::Rgb(232, 226, 212);
pub const MUTED: Color = Color::Rgb(128, 124, 116);
pub const FAINT: Color = Color::Rgb(66, 64, 70);
pub const SEAL: Color = Color::Rgb(214, 64, 52);
pub const INDIGO: Color = Color::Rgb(96, 128, 196);
pub const JADE: Color = Color::Rgb(96, 176, 132);
pub const GOLD: Color = Color::Rgb(220, 176, 92);

pub fn base() -> Style {
    Style::default().fg(PAPER).bg(INK)
}

pub fn panel() -> Style {
    Style::default().fg(PAPER).bg(PANEL)
}

pub fn muted() -> Style {
    Style::default().fg(MUTED)
}

pub fn faint() -> Style {
    Style::default().fg(FAINT)
}

pub fn accent() -> Style {
    Style::default().fg(SEAL).add_modifier(Modifier::BOLD)
}

pub fn title() -> Style {
    Style::default().fg(PAPER).add_modifier(Modifier::BOLD)
}

/// Border colour: seal when focused / hovered, faint otherwise.
pub fn border(active: bool) -> Style {
    if active {
        Style::default().fg(SEAL)
    } else {
        Style::default().fg(FAINT)
    }
}

/// Button style for (enabled, hovered, primary).
pub fn button(enabled: bool, hovered: bool, primary: bool) -> Style {
    match (enabled, hovered, primary) {
        (false, _, _) => Style::default().fg(FAINT).bg(PANEL),
        (true, true, true) => Style::default()
            .fg(INK)
            .bg(GOLD)
            .add_modifier(Modifier::BOLD),
        (true, false, true) => Style::default()
            .fg(PAPER)
            .bg(SEAL)
            .add_modifier(Modifier::BOLD),
        (true, true, false) => Style::default()
            .fg(INK)
            .bg(PAPER)
            .add_modifier(Modifier::BOLD),
        (true, false, false) => Style::default().fg(PAPER).bg(FAINT),
    }
}

/// Toggle chip style.
pub fn chip(on: bool, hovered: bool) -> Style {
    let s = if on {
        Style::default()
            .fg(INK)
            .bg(JADE)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(MUTED).bg(FAINT)
    };
    if hovered {
        s.add_modifier(Modifier::UNDERLINED)
    } else {
        s
    }
}
