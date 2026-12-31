//! Process-wide logging for sumi: one tracing pipeline, three sinks, one level setting.
//!
//! - [Ring]: bounded in-memory records with a per-job index (the TUI reads it).
//! - A rotating file, <dir>/sumi.log (current + one backup, 10 MB each).
//! - stderr through a [Format], only outside the TUI ([Mode::Stderr]). sumi serve uses
//!   [console::Console] or [console::Json]; its console lines ([console::CONSOLE]: banner,
//!   requests, stats) show at the default stderr level ([stderr_directive]).
//!
//! The level ([LevelSpec], resolved by [level::resolve]) applies to every sink and can be changed
//! while running with [set_level]; [on_level_change] lets ONNX Runtime's own severity follow it.
//! Events are attributed to a job through the innermost span named "job" (its id field is the
//! key). [capture] moves the process's stdout/stderr into the log while the TUI owns the
//! terminal; [panic] logs panics; [watch] wakes a ring reader (the TUI's Logs view) after new
//! records, at a bounded rate.

pub mod capture;
pub mod console;
mod file;
mod filter;
pub mod level;
pub mod panic;
mod record;
mod ring;
mod sink;
pub mod watch;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context as _, Result, anyhow, bail};
use tracing_subscriber::prelude::*;
use tracing_subscriber::{Layer, Registry};

pub use level::{LevelSpec, Source, Verbosity};
pub use record::{JobKey, LogRecord};
pub use ring::{MAX_RECORD_BYTES, Ring, RingLayer};
pub use sink::{Format, Plain};
pub use tracing::level_filters::LevelFilter;

/// Records kept in memory.
pub const RING_CAPACITY: usize = 20_000;
/// Name of the span that attributes events to a job; its id field is the job key.
pub const JOB_SPAN: &str = "job";
/// File name of the log in [Options::dir].
pub const LOG_FILE: &str = "sumi.log";
/// Size at which the log file rotates (the previous file is kept as sumi.log.1).
pub const FILE_MAX_BYTES: u64 = 10 * 1024 * 1024;

/// Where logs go besides the ring and the file.
pub enum Mode {
    /// The TUI owns the terminal: nothing is written to stderr.
    Tui,
    /// Line-oriented stderr in this format (sumi serve, batch runs).
    Stderr(Box<dyn Format>),
}

impl Mode {
    /// stderr with the built-in [Plain] format.
    pub fn stderr() -> Self {
        Self::Stderr(Box::new(Plain::STDERR))
    }
}

pub struct Options {
    pub mode: Mode,
    /// Directory of the log file; None keeps the log in memory (and on stderr) only.
    pub dir: Option<PathBuf>,
    pub level: LevelSpec,
}

type Listener = Arc<dyn Fn(LevelFilter) + Send + Sync>;

struct State {
    ring: Arc<Ring>,
    /// ring and file
    sinks: Vec<filter::Handle>,
    stderr: Option<filter::Handle>,
    spec: Mutex<LevelSpec>,
    max: Mutex<LevelFilter>,
    listeners: Mutex<Vec<Listener>>,
}

static STATE: OnceLock<State> = OnceLock::new();

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The stderr directive with the console lines ([console::CONSOLE]) at info whenever stderr shows
/// warnings (the default): a quiet setting (error/off) hides them, a directive naming the target wins.
pub(crate) fn stderr_directive(d: &str) -> String {
    let base = LevelSpec {
        sinks: d.to_string(),
        stderr: String::new(),
        source: Source::Default,
    }
    .base();
    if d.contains(console::CONSOLE) || base < LevelFilter::WARN {
        d.to_string()
    } else {
        format!("{d},{}=info", console::CONSOLE)
    }
}

/// True when a stderr sink is installed (capture must not run then).
pub(crate) fn stderr_active() -> bool {
    STATE.get().is_some_and(|s| s.stderr.is_some())
}

/// The ring installed by [init], if any.
pub fn ring() -> Option<&'static Arc<Ring>> {
    STATE.get().map(|s| &s.ring)
}

/// Install the global subscriber and the panic hook. Call once, before other threads log.
pub fn init(opts: Options) -> Result<Arc<Ring>> {
    if STATE.get().is_some() {
        bail!("logging is already initialised");
    }
    let spec = opts.level;
    let ring = Ring::new(RING_CAPACITY);
    let mut layers: Vec<Box<dyn Layer<Registry> + Send + Sync>> = Vec::new();
    let mut sinks = Vec::new();

    let (f, max_sinks) = level::filter(&spec.sinks)?;
    let (f, h) = filter::SinkFilter::new(f);
    layers.push(RingLayer::new(ring.clone()).with_filter(f).boxed());
    sinks.push(h);

    let mut file_err = None;
    if let Some(d) = &opts.dir {
        let path = d.join(LOG_FILE);
        match file::Rotating::open(path.clone(), FILE_MAX_BYTES) {
            Ok(file) => {
                let (f, h) = filter::SinkFilter::new(level::filter(&spec.sinks)?.0);
                let l = sink::LineLayer {
                    out: sink::FileOut(Mutex::new(file)),
                    format: Box::new(Plain::FILE),
                    skip_fatal_panics: false,
                };
                layers.push(l.with_filter(f).boxed());
                sinks.push(h);
            }
            Err(e) => file_err = Some(format!("{}: {e}", path.display())),
        }
    }

    let mut max = max_sinks;
    let stderr = match opts.mode {
        Mode::Tui => None,
        Mode::Stderr(format) => {
            let (f, m) = level::filter(&stderr_directive(&spec.stderr))?;
            max = max.max(m);
            let (f, h) = filter::SinkFilter::new(f);
            let l = sink::LineLayer {
                out: sink::Stderr,
                format,
                skip_fatal_panics: true,
            };
            layers.push(l.with_filter(f).boxed());
            Some(h)
        }
    };

    tracing_subscriber::registry()
        .with(layers)
        .try_init()
        .context("installing the log subscriber")?;
    let _ = STATE.set(State {
        ring: ring.clone(),
        sinks,
        stderr,
        spec: Mutex::new(spec.clone()),
        max: Mutex::new(max),
        listeners: Mutex::new(Vec::new()),
    });
    panic::install();
    if let Some(e) = file_err {
        tracing::warn!(error = %e, "log file unavailable; logging to memory only");
    }
    tracing::debug!(level = %spec.sinks, stderr = %spec.stderr, source = ?spec.source, "logging started");
    Ok(ring)
}

/// The level in effect (None before [init]).
pub fn level() -> Option<LevelSpec> {
    STATE.get().map(|s| lock(&s.spec).clone())
}

/// Most verbose level any sink can record now (OFF before [init]).
pub fn max_level() -> LevelFilter {
    STATE.get().map_or(LevelFilter::OFF, |s| *lock(&s.max))
}

/// Change the level of every sink while running.
pub fn set_level(spec: LevelSpec) -> Result<()> {
    let st = STATE
        .get()
        .ok_or_else(|| anyhow!("logging is not initialised"))?;
    // build every filter first: an invalid setting changes nothing
    let (_, mut max) = level::filter(&spec.sinks)?;
    let mut sinks = Vec::new();
    for _ in &st.sinks {
        sinks.push(level::filter(&spec.sinks)?.0);
    }
    let stderr = match &st.stderr {
        Some(_) => {
            let (f, m) = level::filter(&stderr_directive(&spec.stderr))?;
            max = max.max(m);
            Some(f)
        }
        None => None,
    };
    for (h, f) in st.sinks.iter().zip(sinks) {
        h.reload(f)
            .map_err(|e| anyhow!("reloading the log level: {e}"))?;
    }
    if let (Some(h), Some(f)) = (&st.stderr, stderr) {
        h.reload(f)
            .map_err(|e| anyhow!("reloading the log level: {e}"))?;
    }
    *lock(&st.spec) = spec;
    *lock(&st.max) = max;
    let listeners = lock(&st.listeners).clone();
    for l in listeners {
        l(max);
    }
    Ok(())
}

/// Call f with [max_level] now and after every [set_level] (no-op before [init]).
pub fn on_level_change(f: impl Fn(LevelFilter) + Send + Sync + 'static) {
    let Some(st) = STATE.get() else { return };
    let f: Listener = Arc::new(f);
    f(max_level());
    lock(&st.listeners).push(f);
}
