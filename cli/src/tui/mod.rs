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

use anyhow::Result;
use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use sumi::config::Config;
use sumi::engine::PipelineOptions;
use sumi_runtime::runtime::DevicePref;

pub use inputs::collect_images;

/// Select the palette by name (`system`, `ai`, `matcha`, `sakura`, `sumi`).
pub fn set_theme(name: &str) {
    theme::set(name);
}

/// True when stdin and stdout are both an interactive terminal.
pub fn interactive() -> bool {
    std::io::stdin().is_terminal() && stdout().is_terminal()
}

/// Raw mode + alternate screen + mouse capture + bracketed paste; panic hook restores the terminal.
fn enter() -> Result<()> {
    enable_raw_mode()?;
    execute!(
        stdout(),
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste
    )?;
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore();
        prev(info);
    }));
    Ok(())
}

fn restore() {
    let _ = disable_raw_mode();
    let _ = execute!(
        stdout(),
        DisableMouseCapture,
        DisableBracketedPaste,
        LeaveAlternateScreen
    );
}

pub fn run(
    cfg: &Config,
    opts: PipelineOptions,
    pref: DevicePref,
    out: Option<PathBuf>,
    inputs: Vec<PathBuf>,
) -> Result<()> {
    let mut app = app::App::new(cfg, opts, pref, out, inputs);

    enter()?;
    let mut term = Terminal::new(CrosstermBackend::new(stdout()))?;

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
    restore();
    res
}
