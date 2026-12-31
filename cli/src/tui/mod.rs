//! `sumi` interactive TUI (mouse-first, keyboard-complete).
//!
//! Layout: `shell` (message loop, tab bar, overlay stack, routing), `views/` (tabs),
//! `overlays/` (palette, models, choose models, settings), `widgets/` (hit map + focus ring,
//! buttons, scroll, text input), `commands` (every binding), `state` (shared data and
//! non-blocking actions), `engine` (the persistent engine worker), `sysinfo` (the VRAM / RAM
//! sampler of the Status tab).

mod clipboard;
mod commands;
mod engine;
mod inputs;
mod overlays;
mod server;
mod shell;
mod state;
mod sysinfo;
mod theme;
mod toast;
mod views;
mod widgets;

use std::io::{IsTerminal, stdout};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use sumi_log::capture::{Console, TerminalGuard};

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
struct Screen {
    term: Terminal<CrosstermBackend<Console>>,
    // dropped after term (fields drop in order)
    _guard: TerminalGuard,
}

impl Screen {
    fn open() -> Result<Self> {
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

fn session(
    config: &Path,
    opts: PipelineOptions,
    pref: DevicePref,
    out: Option<PathBuf>,
    inputs: Vec<PathBuf>,
    setup: impl FnOnce(&mut shell::Shell),
) -> Result<()> {
    let (waker, rx) = shell::channel_pair();
    let mut st = state::State::new(opts, pref, out, inputs, waker);
    let logs = Box::new(views::logs::Logs::new(&st.waker));
    let status = Box::new(views::status::Status::new(&st.waker));
    let mut sh = shell::Shell::new(
        vec![
            Box::new(views::translate::Translate::default()),
            logs,
            status,
        ],
        config.to_path_buf(),
    );
    setup(&mut sh);
    let mut screen = Screen::open()?;
    let res = shell::run(&mut screen.term, &mut sh, &mut st, rx);
    st.shutdown();
    drop(screen);
    res
}

/// The interactive TUI. The Models overlay opens first when something needed is missing.
pub fn run(
    config: &Path,
    opts: PipelineOptions,
    pref: DevicePref,
    out: Option<PathBuf>,
    inputs: Vec<PathBuf>,
) -> Result<()> {
    session(config, opts, pref, out, inputs, |_| {})
}

/// `sumi config`: the Settings overlay alone; closing it quits.
pub fn run_config(config: &Path) -> Result<()> {
    session(
        config,
        PipelineOptions::default(),
        DevicePref::Auto,
        None,
        Vec::new(),
        |sh| sh.open_settings(true),
    )
}
