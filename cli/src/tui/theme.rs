//! Switchable palettes. `system` uses the terminal's own colours (ANSI named colours +
//! default background); the others are true-colour palettes.

use std::sync::atomic::{AtomicUsize, Ordering};

use ratatui::style::{Color, Modifier, Style};

pub struct Palette {
    pub name: &'static str,
    pub bg: Color,
    pub panel: Color,
    pub text: Color,
    pub muted: Color,
    pub faint: Color,
    pub accent: Color,
    pub on_accent: Color,
    pub secondary: Color,
    pub ok: Color,
    pub warn: Color,
}

const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::Rgb(r, g, b)
}

pub const PALETTES: &[Palette] = &[
    Palette {
        name: "system",
        bg: Color::Reset,
        panel: Color::Reset,
        text: Color::Reset,
        muted: Color::DarkGray,
        faint: Color::DarkGray,
        accent: Color::Cyan,
        on_accent: Color::Black,
        secondary: Color::Blue,
        ok: Color::Green,
        warn: Color::Yellow,
    },
    // 藍 indigo-dye blue on ink
    Palette {
        name: "ai",
        bg: rgb(16, 18, 26),
        panel: rgb(22, 25, 36),
        text: rgb(226, 230, 240),
        muted: rgb(124, 132, 152),
        faint: rgb(58, 64, 82),
        accent: rgb(110, 150, 255),
        on_accent: rgb(12, 14, 22),
        secondary: rgb(150, 200, 230),
        ok: rgb(120, 200, 160),
        warn: rgb(230, 190, 110),
    },
    // 抹茶 matcha green
    Palette {
        name: "matcha",
        bg: rgb(17, 20, 17),
        panel: rgb(24, 28, 24),
        text: rgb(228, 232, 220),
        muted: rgb(128, 140, 122),
        faint: rgb(60, 70, 58),
        accent: rgb(140, 200, 110),
        on_accent: rgb(14, 20, 12),
        secondary: rgb(190, 210, 140),
        ok: rgb(120, 200, 160),
        warn: rgb(225, 190, 110),
    },
    // 桜 sakura pink
    Palette {
        name: "sakura",
        bg: rgb(24, 18, 22),
        panel: rgb(32, 24, 30),
        text: rgb(240, 228, 234),
        muted: rgb(150, 128, 140),
        faint: rgb(72, 58, 66),
        accent: rgb(240, 150, 185),
        on_accent: rgb(26, 14, 20),
        secondary: rgb(180, 160, 230),
        ok: rgb(130, 205, 170),
        warn: rgb(235, 195, 120),
    },
    // 墨 warm gold leaf on ink paper
    Palette {
        name: "sumi",
        bg: rgb(18, 18, 22),
        panel: rgb(26, 26, 32),
        text: rgb(232, 226, 212),
        muted: rgb(128, 124, 116),
        faint: rgb(66, 64, 70),
        accent: rgb(222, 182, 96),
        on_accent: rgb(20, 18, 14),
        secondary: rgb(120, 160, 200),
        ok: rgb(110, 185, 140),
        warn: rgb(230, 150, 90),
    },
];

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
