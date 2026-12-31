//! Colour palettes shared by the TUI and sumi serve's console (one [ui] theme setting, D40).
//! `system` uses the terminal's own colours (ANSI named colours + default background); the others
//! are true-colour palettes (the console down-samples them for 256/16-colour terminals).

use ratatui::style::Color;
use sumi_log::console::{Colour, Theme};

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
    pub error: Color,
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
        error: Color::Red,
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
        error: rgb(240, 110, 120),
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
        error: rgb(230, 115, 100),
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
        error: rgb(240, 105, 115),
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
        error: rgb(220, 95, 85),
    },
];

/// The palette called name (system if unknown; config validation rejects unknown names).
pub fn palette(name: &str) -> &'static Palette {
    PALETTES
        .iter()
        .find(|p| p.name == name)
        .unwrap_or(&PALETTES[0])
}

fn colour(c: Color) -> Colour {
    match c {
        Color::Black => Colour::Ansi(0),
        Color::Red => Colour::Ansi(1),
        Color::Green => Colour::Ansi(2),
        Color::Yellow => Colour::Ansi(3),
        Color::Blue => Colour::Ansi(4),
        Color::Magenta => Colour::Ansi(5),
        Color::Cyan => Colour::Ansi(6),
        Color::Gray => Colour::Ansi(7),
        Color::DarkGray => Colour::Ansi(8),
        Color::LightRed => Colour::Ansi(9),
        Color::LightGreen => Colour::Ansi(10),
        Color::LightYellow => Colour::Ansi(11),
        Color::LightBlue => Colour::Ansi(12),
        Color::LightMagenta => Colour::Ansi(13),
        Color::LightCyan => Colour::Ansi(14),
        Color::White => Colour::Ansi(15),
        Color::Rgb(r, g, b) => Colour::Rgb(r, g, b),
        Color::Indexed(i) if i < 16 => Colour::Ansi(i),
        // no palette uses the 256-colour cube (tested); the terminal default is the safe reading
        Color::Indexed(_) | Color::Reset => Colour::Default,
    }
}

/// The console theme of the palette called name.
pub fn console_theme(name: &str) -> Theme {
    let p = palette(name);
    Theme {
        text: colour(p.text),
        muted: colour(p.muted),
        accent: colour(p.accent),
        secondary: colour(p.secondary),
        ok: colour(p.ok),
        warn: colour(p.warn),
        error: colour(p.error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palettes_are_the_configurable_themes() {
        let names: Vec<&str> = PALETTES.iter().map(|p| p.name).collect();
        assert_eq!(names, crate::config::THEMES);
    }

    #[test]
    fn console_theme_follows_the_palette() {
        assert_eq!(console_theme("system"), Theme::SYSTEM);
        let t = console_theme("sumi");
        assert_eq!(t.accent, Colour::Rgb(222, 182, 96));
        assert_eq!(t.error, Colour::Rgb(220, 95, 85));
        for p in PALETTES {
            for c in [
                p.text,
                p.muted,
                p.accent,
                p.secondary,
                p.ok,
                p.warn,
                p.error,
            ] {
                assert!(!matches!(c, Color::Indexed(i) if i >= 16), "{}", p.name);
            }
        }
    }
}
