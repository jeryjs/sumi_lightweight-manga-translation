//! `sumi` interactive TUI (mouse-first, keyboard-complete).

mod app;
pub mod config_editor;
mod inputs;
mod models_dialog;
mod select_dialog;
mod theme;
mod ui;
mod worker;

use std::io::{IsTerminal, stdout};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use sumi_log::capture::{Console, TerminalGuard};

use sumi::config::Config;
use sumi::engine::PipelineOptions;
use sumi_runtime::runtime::DevicePref;

pub use inputs::collect_images;

/// Select the palette by name (system, ai, matcha, sakura, sumi).
pub fn set_theme(name: &str) {
    theme::set(name);
}

/// True when stdin and stdout are both an interactive terminal.
pub fn interactive() -> bool {
    std::io::stdin().is_terminal() && stdout().is_terminal()
}

/// The terminal while a TUI runs: it draws on the real console while the process's stdout and
/// stderr (Rust prints and native libraries alike) are captured into the log. Dropping it, or a
/// fatal panic, restores the terminal and the streams.
pub struct Screen {
    pub term: Terminal<CrosstermBackend<Console>>,
    // dropped after term (fields drop in order)
    _guard: TerminalGuard,
}

impl Screen {
    pub fn open() -> Result<Self> {
        let (guard, mut console) =
            TerminalGuard::start(restore).context("taking over the terminal")?;
        enable_raw_mode()?;
        execute!(
            console,
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableBracketedPaste
        )?;
        let term = Terminal::new(CrosstermBackend::new(console))?;
        Ok(Self {
            term,
            _guard: guard,
        })
    }
}

/// Undo the terminal setup of [Screen::open]; the guard runs it once.
fn restore() {
    let _ = disable_raw_mode();
    if let Ok(mut c) = Console::open() {
        let _ = execute!(
            c,
            DisableMouseCapture,
            DisableBracketedPaste,
            LeaveAlternateScreen
        );
    }
}

pub fn run(
    cfg: &Config,
    opts: PipelineOptions,
    pref: DevicePref,
    out: Option<PathBuf>,
    inputs: Vec<PathBuf>,
) -> Result<()> {
    let mut app = app::App::new(cfg, opts, pref, out, inputs);
    let mut screen = Screen::open()?;
    let term = &mut screen.term;

    let res = (|| -> Result<()> {
        while !app.quit {
            app.tick();
            term.draw(|f| ui::draw(f, &mut app))?;
            if event::poll(Duration::from_millis(66))? {
                // drain bursts (mouse moves) before redrawing
                loop {
                    app.on_event(event::read()?);
                    if !event::poll(Duration::ZERO)? {
                        break;
                    }
                }
            }
        }
        Ok(())
    })();

    app.shutdown();
    drop(screen);
    res
}
