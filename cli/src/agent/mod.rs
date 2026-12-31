//! The contract every command keeps for scripts and coding agents (D46): one exit-code table
//! ([`exit`], printed in every `--help` as [`EXIT_CODES`]), one JSON error object
//! `{"ok":false,"error":{"code","message"}}` on stdout in `--json` modes, NDJSON output (one
//! object per line, flushed), and no interactive screen without a terminal.

pub mod config_cmd;
pub mod doctor;
pub mod models_cmd;

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};
pub use sumi_server::launch::{EXIT_CODES, exit};

/// An error with its exit code and machine-readable code.
#[derive(Debug)]
pub struct Coded {
    pub exit: u8,
    pub code: &'static str,
    pub message: String,
}

impl std::fmt::Display for Coded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Coded {}

pub fn coded(exit: u8, code: &'static str, message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(Coded {
        exit,
        code,
        message: message.into(),
    })
}

/// A bad argument (exit 2, code `usage`).
pub fn usage(message: impl Into<String>) -> anyhow::Error {
    coded(exit::USAGE, "usage", message)
}

/// Exit code and machine code of an error: a [`Coded`] or serve [`UsageError`] anywhere in the
/// chain, else 1 / `error`.
///
/// [`UsageError`]: sumi_server::launch::UsageError
pub fn classify(e: &anyhow::Error) -> (u8, &'static str) {
    for c in e.chain() {
        if let Some(c) = c.downcast_ref::<Coded>() {
            return (c.exit, c.code);
        }
        if c.downcast_ref::<sumi_server::launch::UsageError>()
            .is_some()
        {
            return (exit::USAGE, "usage");
        }
    }
    (exit::ERROR, "error")
}

/// The JSON error object of `--json` modes.
pub fn error_json(code: &str, message: &str) -> Value {
    json!({ "ok": false, "error": { "code": code, "message": message } })
}

/// One NDJSON line on stdout, flushed (a reader sees each event as it happens).
pub fn emit(v: &Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{v}");
    let _ = out.flush();
}

/// stdin and stdout are both an interactive terminal.
pub fn interactive() -> bool {
    std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

/// Refuse an interactive command without a terminal (it would wait forever for keys).
pub fn require_terminal(what: &str) -> anyhow::Result<()> {
    if interactive() {
        return Ok(());
    }
    Err(coded(
        exit::USAGE,
        "no_terminal",
        format!(
            "{what} is interactive and needs a terminal on stdin and stdout. Without one use: \
             sumi --json INPUT... (translate pages), sumi serve (API server), \
             sumi config get|set|unset|validate|paths (settings), sumi doctor --json, \
             sumi download-models --json"
        ),
    ))
}

static PARTIAL: AtomicBool = AtomicBool::new(false);
static JSON: AtomicBool = AtomicBool::new(false);

/// The command runs in a `--json` mode: a fatal error is also a JSON error object on stdout.
pub fn set_json_mode(on: bool) {
    JSON.store(on, Ordering::Relaxed);
}

pub fn json_mode() -> bool {
    JSON.load(Ordering::Relaxed)
}

/// Some pages or models failed: the run ends with exit 3 ([`exit::PARTIAL`]).
pub fn mark_partial() {
    PARTIAL.store(true, Ordering::Relaxed);
}

pub fn partial() -> bool {
    PARTIAL.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;

    #[test]
    fn codes_survive_context() {
        let e = Err::<(), _>(coded(exit::USAGE, "unknown_key", "nope"))
            .context("while setting")
            .unwrap_err();
        assert_eq!(classify(&e), (2, "unknown_key"));
        let s = anyhow::Error::new(sumi_server::launch::UsageError("bad".into()));
        assert_eq!(classify(&s), (2, "usage"));
        assert_eq!(classify(&anyhow::anyhow!("x")), (1, "error"));
        assert_eq!(
            error_json("usage", "m").to_string(),
            r#"{"error":{"code":"usage","message":"m"},"ok":false}"#
        );
    }
}
