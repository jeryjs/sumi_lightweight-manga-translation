//! Console formats for line-oriented processes (sumi serve under pm2 / systemd, D40).
//!
//! - [Console]: colour-coded and themed by the host ([Theme]). [stderr_colour] decides colour
//!   once: off for NO_COLOR, a non-terminal or TERM=dumb; CLICOLOR_FORCE / FORCE_COLOR turn it
//!   on for a pipe (pm2 shows ANSI). True colour is down-sampled to 256 or 16 colours.
//! - [Json]: one JSON object per line, for log collectors.
//!
//! Records with target [CONSOLE] are the host's own console lines, drawn without the level
//! column. Their kind field picks the shape: "banner" = the message as a title, then one aligned
//! row per field; anything else = one status line: a glyph coloured by the status field
//! (done|ok, failed|error, cancelled|warn; kind "stats" = a clock), the id field in the accent
//! colour, the message, the other fields. kind, status and id are consumed, not printed as k=v.

use std::fmt::Write as _;

use tracing::Level;

use crate::record::LogRecord;
use crate::sink::{Format, needs_quotes, rfc3339};

/// Target of console lines (banner, requests, stats); shown at the default stderr level.
pub const CONSOLE: &str = "sumi::console";
/// `kind` of a console record that is a terminal picture (the pairing QR): only [Console] draws
/// it; [Json] and [crate::Plain] (stderr of batch runs, the log file) skip it.
pub const ART: &str = "art";

/// A console picture record (see [ART]).
pub fn is_art(r: &LogRecord) -> bool {
    r.target == CONSOLE && r.field("kind") == Some(ART)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colour {
    /// the terminal's default foreground
    Default,
    /// one of the 16 ANSI colours: 0-7 normal, 8-15 bright
    Ansi(u8),
    Rgb(u8, u8, u8),
}

/// Console colour roles. The CLI maps its TUI palette onto these (one theme setting for both).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Theme {
    pub text: Colour,
    pub muted: Colour,
    pub accent: Colour,
    pub secondary: Colour,
    pub ok: Colour,
    pub warn: Colour,
    pub error: Colour,
}

impl Theme {
    /// The terminal's own colours.
    pub const SYSTEM: Theme = Theme {
        text: Colour::Default,
        muted: Colour::Ansi(8),
        accent: Colour::Ansi(6),
        secondary: Colour::Ansi(4),
        ok: Colour::Ansi(2),
        warn: Colour::Ansi(3),
        error: Colour::Ansi(1),
    };
}

/// Colours the output can show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Depth {
    Ansi16,
    Ansi256,
    True,
}

/// Colour for stderr from the environment and whether stderr is a terminal (None = no colour).
/// On a Windows console this also turns on VT processing.
pub fn stderr_colour() -> Option<Depth> {
    use std::io::IsTerminal;
    let tty = std::io::stderr().is_terminal() && enable_vt();
    detect(|k| std::env::var(k).ok(), tty)
}

/// The colour decision; env reads a variable (injected for tests).
pub fn detect(env: impl Fn(&str) -> Option<String>, terminal: bool) -> Option<Depth> {
    let set = |k: &str| env(k).filter(|v| !v.is_empty());
    if set("NO_COLOR").is_some() {
        return None;
    }
    let forced = ["CLICOLOR_FORCE", "FORCE_COLOR"]
        .iter()
        .any(|k| set(k).is_some_and(|v| v != "0" && v != "false"));
    let term = env("TERM").unwrap_or_default();
    if !forced && (!terminal || term == "dumb") {
        return None;
    }
    let ct = env("COLORTERM").unwrap_or_default().to_ascii_lowercase();
    Some(
        if ct == "truecolor" || ct == "24bit" || set("WT_SESSION").is_some() || cfg!(windows) {
            Depth::True
        } else if term.contains("256") {
            Depth::Ansi256
        } else {
            Depth::Ansi16
        },
    )
}

#[cfg(windows)]
fn enable_vt() -> bool {
    use windows_sys::Win32::System::Console::{
        ENABLE_VIRTUAL_TERMINAL_PROCESSING, GetConsoleMode, GetStdHandle, STD_ERROR_HANDLE,
        SetConsoleMode,
    };
    // SAFETY: console mode calls on this process's own stderr handle
    unsafe {
        let h = GetStdHandle(STD_ERROR_HANDLE);
        let mut mode = 0;
        if GetConsoleMode(h, &mut mode) == 0 {
            // a terminal that is not a console (mintty / msys pty) understands ANSI itself
            return true;
        }
        mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING != 0
            || SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
    }
}

#[cfg(not(windows))]
fn enable_vt() -> bool {
    true
}

const ANSI16: [(u8, u8, u8); 16] = [
    (0, 0, 0),
    (205, 0, 0),
    (0, 205, 0),
    (205, 205, 0),
    (0, 0, 238),
    (205, 0, 205),
    (0, 205, 205),
    (229, 229, 229),
    (127, 127, 127),
    (255, 0, 0),
    (0, 255, 0),
    (255, 255, 0),
    (92, 92, 255),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 255),
];

fn ansi(n: u8) -> String {
    let n = n & 15;
    if n < 8 {
        (30 + n).to_string()
    } else {
        (90 + n - 8).to_string()
    }
}

fn nearest16(r: u8, g: u8, b: u8) -> u8 {
    let d = |(x, y, z): (u8, u8, u8)| {
        let f = |a: u8, c: u8| (i32::from(a) - i32::from(c)).pow(2);
        f(x, r) + f(y, g) + f(z, b)
    };
    (0..16u8)
        .min_by_key(|&i| d(ANSI16[i as usize]))
        .unwrap_or(7)
}

fn cube(r: u8, g: u8, b: u8) -> u8 {
    let s = |v: u8| ((u16::from(v) * 5 + 127) / 255) as u8;
    16 + 36 * s(r) + 6 * s(g) + s(b)
}

fn colour_code(c: Colour, d: Depth) -> Option<String> {
    match c {
        Colour::Default => None,
        Colour::Ansi(n) => Some(ansi(n)),
        Colour::Rgb(r, g, b) => Some(match d {
            Depth::True => format!("38;2;{r};{g};{b}"),
            Depth::Ansi256 => format!("38;5;{}", cube(r, g, b)),
            Depth::Ansi16 => ansi(nearest16(r, g, b)),
        }),
    }
}

/// Themed human format for stderr.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Console {
    pub theme: Theme,
    /// None = no escape sequences at all
    pub colour: Option<Depth>,
    /// HH:MM:SS (UTC, like sumi.log) first; off under pm2/journald, which add their own
    pub time: bool,
}

const TIME_PAD: &str = "         ";

impl Console {
    fn put(&self, out: &mut String, c: Colour, bold: bool, s: &str) {
        let Some(d) = self.colour else {
            out.push_str(s);
            return;
        };
        let code = colour_code(c, d);
        if code.is_none() && !bold {
            out.push_str(s);
            return;
        }
        out.push_str("\x1b[");
        if bold {
            out.push('1');
            if code.is_some() {
                out.push(';');
            }
        }
        if let Some(code) = code {
            out.push_str(&code);
        }
        out.push('m');
        out.push_str(s);
        out.push_str("\x1b[0m");
    }

    fn kv(&self, out: &mut String, k: &str, v: &str) {
        out.push(' ');
        self.put(out, self.theme.muted, false, &format!("{k}="));
        if needs_quotes(v) {
            self.put(out, self.theme.text, false, &format!("{v:?}"));
        } else {
            self.put(out, self.theme.text, false, v);
        }
    }

    /// Single-line fields inline, multi-line ones returned for [Console::rest].
    fn fields<'a>(
        &self,
        out: &mut String,
        fields: impl Iterator<Item = &'a (String, String)>,
    ) -> Vec<(&'a str, &'a str)> {
        let mut blocks = Vec::new();
        for (k, v) in fields {
            if v.contains('\n') {
                blocks.push((k.as_str(), v.as_str()));
            } else {
                self.kv(out, k, v);
            }
        }
        blocks
    }

    fn pad(&self) -> &'static str {
        if self.time { TIME_PAD } else { "" }
    }

    fn rest<'a>(
        &self,
        out: &mut String,
        msg: impl Iterator<Item = &'a str>,
        blocks: &[(&str, &str)],
    ) {
        let pad = self.pad();
        for line in msg {
            out.push_str(pad);
            out.push_str("    ");
            self.put(out, self.theme.text, false, line);
            out.push('\n');
        }
        for (k, v) in blocks {
            out.push_str(pad);
            out.push_str("  ");
            self.put(out, self.theme.muted, false, &format!("{k}:"));
            out.push('\n');
            for line in v.lines() {
                out.push_str(pad);
                out.push_str("    ");
                self.put(out, self.theme.muted, false, line);
                out.push('\n');
            }
        }
    }

    fn banner(&self, r: &LogRecord, out: &mut String) {
        let t = self.theme;
        self.put(out, t.accent, true, r.message.lines().next().unwrap_or(""));
        out.push('\n');
        let rows: Vec<&(String, String)> = r.fields.iter().filter(|(k, _)| k != "kind").collect();
        let w = rows
            .iter()
            .map(|(k, _)| k.chars().count())
            .max()
            .unwrap_or(0);
        let indent = format!("{}  {}  ", self.pad(), " ".repeat(w));
        for (k, v) in rows {
            out.push_str(self.pad());
            out.push_str("  ");
            self.put(out, t.muted, false, &format!("{k:<w$}"));
            out.push_str("  ");
            for (i, line) in v.lines().enumerate() {
                if i > 0 {
                    out.push('\n');
                    out.push_str(&indent);
                }
                self.put(out, t.text, false, line);
            }
            out.push('\n');
        }
    }

    /// A terminal picture: the message lines as they are, light on black when colour is on (so a
    /// light-module QR keeps its polarity on light terminals too).
    fn art(&self, r: &LogRecord, out: &mut String) {
        for line in r.message.lines() {
            out.push_str(self.pad());
            out.push_str("  ");
            if self.colour.is_some() {
                out.push_str("\x1b[97;40m");
                out.push_str(line);
                out.push_str("\x1b[0m");
            } else {
                out.push_str(line);
            }
            out.push('\n');
        }
    }

    fn status_line(&self, r: &LogRecord, out: &mut String) {
        let t = self.theme;
        let (glyph, c) = match (r.field("status"), r.field("kind")) {
            (Some("done" | "ok"), _) => ("✓", t.ok),
            (Some("failed" | "error"), _) => ("✗", t.error),
            (Some("cancelled" | "warn"), _) => ("⊘", t.warn),
            (_, Some("stats")) => ("◷", t.secondary),
            _ => ("•", t.accent),
        };
        self.put(out, c, true, glyph);
        out.push(' ');
        if let Some(id) = r.field("id") {
            self.put(out, t.accent, false, id);
            out.push(' ');
        }
        let mut msg = r.message.lines();
        self.put(out, t.text, false, msg.next().unwrap_or(""));
        let blocks = self.fields(
            out,
            r.fields
                .iter()
                .filter(|(k, _)| !matches!(k.as_str(), "kind" | "status" | "id")),
        );
        out.push('\n');
        self.rest(out, msg, &blocks);
    }
}

impl Format for Console {
    fn format(&self, r: &LogRecord, out: &mut String) {
        if is_art(r) {
            self.art(r, out);
            return;
        }
        let t = self.theme;
        if self.time {
            self.put(out, t.muted, false, &rfc3339(r.time)[11..19]);
            out.push(' ');
        }
        if r.target == CONSOLE {
            if r.field("kind") == Some("banner") {
                self.banner(r, out);
            } else {
                self.status_line(r, out);
            }
            return;
        }
        let (lc, bold) = if r.level == Level::ERROR {
            (t.error, true)
        } else if r.level == Level::WARN {
            (t.warn, true)
        } else if r.level == Level::INFO {
            (t.ok, false)
        } else if r.level == Level::DEBUG {
            (t.secondary, false)
        } else {
            (t.muted, false)
        };
        self.put(out, lc, bold, &format!("{:<5}", r.level.as_str()));
        out.push(' ');
        if let Some(j) = &r.job {
            self.put(out, t.accent, false, &format!("[{j}]"));
            out.push(' ');
        }
        let mut msg = r.message.lines();
        self.put(out, t.text, false, msg.next().unwrap_or(""));
        let blocks = self.fields(out, r.fields.iter());
        out.push('\n');
        self.rest(out, msg, &blocks);
    }
}

/// One JSON object per line: ts (UTC RFC 3339), level, target, job (if any), msg, fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Json;

fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

impl Format for Json {
    fn format(&self, r: &LogRecord, out: &mut String) {
        if is_art(r) {
            return;
        }
        out.push_str("{\"ts\":");
        json_str(out, &rfc3339(r.time));
        out.push_str(",\"level\":");
        json_str(out, r.level.as_str());
        out.push_str(",\"target\":");
        json_str(out, &r.target);
        if let Some(j) = &r.job {
            out.push_str(",\"job\":");
            json_str(out, j);
        }
        out.push_str(",\"msg\":");
        json_str(out, &r.message);
        if !r.fields.is_empty() {
            out.push_str(",\"fields\":{");
            for (i, (k, v)) in r.fields.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_str(out, k);
                out.push(':');
                json_str(out, v);
            }
            out.push('}');
        }
        out.push_str("}\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(level: Level, target: &str, msg: &str, fields: &[(&str, &str)]) -> LogRecord {
        let mut r = LogRecord::new(level, target, msg);
        r.fields = fields
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        r
    }

    fn fmt(f: &impl Format, r: &LogRecord) -> String {
        let mut s = String::new();
        f.format(r, &mut s);
        s
    }

    const MONO: Console = Console {
        theme: Theme::SYSTEM,
        colour: None,
        time: false,
    };

    #[test]
    fn art_is_drawn_only_by_the_human_console() {
        let r = rec(
            Level::INFO,
            CONSOLE,
            "\u{2588}\u{2580}\n\u{2584} ",
            &[("kind", ART)],
        );
        assert_eq!(fmt(&MONO, &r), "  \u{2588}\u{2580}\n  \u{2584} \n");
        assert_eq!(fmt(&Json, &r), "");
        assert_eq!(fmt(&crate::Plain::STDERR, &r), "");
        assert_eq!(fmt(&crate::Plain::FILE, &r), "");
    }

    #[test]
    fn mono_log_line_matches_plain() {
        let mut r = rec(
            Level::WARN,
            "sumi_engine::pipeline",
            "translation failed",
            &[
                ("stage", "translate"),
                ("error", "HTTP 500: busy now"),
                ("bt", "0: a\n1: b"),
            ],
        );
        r.job = Some("ab12".into());
        assert_eq!(fmt(&MONO, &r), fmt(&crate::Plain::STDERR, &r));
    }

    #[test]
    fn console_lines_have_their_own_shape() {
        let r = rec(
            Level::INFO,
            CONSOLE,
            "done 2.61s",
            &[
                ("kind", "request"),
                ("status", "done"),
                ("id", "a1b2c3d4"),
                ("src", "upload"),
                ("blocks", "9"),
            ],
        );
        assert_eq!(
            fmt(&MONO, &r),
            "✓ a1b2c3d4 done 2.61s src=upload blocks=9\n"
        );
        let b = rec(
            Level::INFO,
            CONSOLE,
            "sumi serve 0.6.1",
            &[
                ("kind", "banner"),
                ("url", "http://127.0.0.1:5031"),
                ("token", "sumi-x"),
                ("tier", "gpu-8g"),
                ("models", "a\nb"),
            ],
        );
        assert_eq!(
            fmt(&MONO, &b),
            "sumi serve 0.6.1\n  url     http://127.0.0.1:5031\n  token   sumi-x\n  tier    gpu-8g\n  models  a\n          b\n"
        );
        let s = rec(Level::INFO, CONSOLE, "idle", &[("kind", "stats")]);
        assert_eq!(fmt(&MONO, &s), "◷ idle\n");
    }

    #[test]
    fn colour_follows_theme_and_depth() {
        let r = rec(
            Level::INFO,
            CONSOLE,
            "x",
            &[("kind", "request"), ("status", "done")],
        );
        let c = Console {
            colour: Some(Depth::True),
            ..MONO
        };
        assert!(
            fmt(&c, &r).starts_with("\x1b[1;32m✓\x1b[0m x"),
            "{:?}",
            fmt(&c, &r)
        );
        let theme = Theme {
            ok: Colour::Rgb(110, 185, 140),
            ..Theme::SYSTEM
        };
        let at = |d| {
            fmt(
                &Console {
                    theme,
                    colour: Some(d),
                    time: false,
                },
                &r,
            )
        };
        assert!(at(Depth::True).starts_with("\x1b[1;38;2;110;185;140m✓"));
        assert!(at(Depth::Ansi256).starts_with("\x1b[1;38;5;115m✓"));
        assert!(at(Depth::Ansi16).starts_with("\x1b[1;90m✓"));
        // default text colour adds no escape
        assert!(at(Depth::True).ends_with("\x1b[0m x\n"));
    }

    #[test]
    fn time_column_pads_continuations() {
        let c = Console { time: true, ..MONO };
        let s = fmt(&c, &rec(Level::INFO, "t", "a\nb", &[]));
        let lines: Vec<&str> = s.lines().collect();
        assert_eq!(lines[0].len(), 9 + "INFO  a".len(), "{s:?}");
        assert_eq!(lines[1], "             b");
    }

    #[test]
    fn json_is_one_escaped_line() {
        let mut r = rec(Level::INFO, "t", "a \"q\"\nb", &[("k", "v\t\u{1}")]);
        r.job = Some("j1".into());
        let s = fmt(&Json, &r);
        assert!(s.starts_with("{\"ts\":\""), "{s}");
        assert!(
            s.ends_with("Z\",\"level\":\"INFO\",\"target\":\"t\",\"job\":\"j1\",\"msg\":\"a \\\"q\\\"\\nb\",\"fields\":{\"k\":\"v\\t\\u0001\"}}\n"),
            "{s}"
        );
        assert_eq!(s.matches('\n').count(), 1);
    }

    #[test]
    fn colour_detection() {
        let env = |vars: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                vars.iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| v.to_string())
            }
        };
        assert_eq!(
            detect(env(&[("NO_COLOR", "1"), ("CLICOLOR_FORCE", "1")]), true),
            None
        );
        assert_eq!(detect(env(&[]), false), None);
        assert_eq!(detect(env(&[("TERM", "dumb")]), true), None);
        assert!(detect(env(&[("CLICOLOR_FORCE", "1")]), false).is_some());
        assert_eq!(detect(env(&[("FORCE_COLOR", "0")]), false), None);
        assert_eq!(
            detect(env(&[("COLORTERM", "truecolor")]), true),
            Some(Depth::True)
        );
        let t256 = detect(env(&[("TERM", "xterm-256color")]), true);
        assert_eq!(
            t256,
            Some(if cfg!(windows) {
                Depth::True
            } else {
                Depth::Ansi256
            })
        );
        // NO_COLOR set but empty does not count (no-color.org)
        assert!(detect(env(&[("NO_COLOR", "")]), true).is_some());
    }

    #[test]
    fn console_lines_shown_at_the_default_stderr_level() {
        assert_eq!(crate::stderr_directive("warn"), "warn,sumi::console=info");
        assert_eq!(crate::stderr_directive("info"), "info,sumi::console=info");
        assert_eq!(crate::stderr_directive("error"), "error");
        assert_eq!(
            crate::stderr_directive("debug,sumi::console=warn"),
            "debug,sumi::console=warn"
        );
    }
}
