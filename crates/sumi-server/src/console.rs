//! sumi serve's console (D40): the start-up banner, one line per request and periodic stats.
//! Every line is a tracing event with target [CONSOLE]; the host's stderr formatter (sumi-log
//! console::Console or Json) draws it, and it lands in sumi.log and the ring like any record.
//! Request lines come from the typed job feed ([crate::State::jobs]). Stage changes are debug
//! lines (`SUMI_LOG=warn,sumi::console=debug` shows them).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use std::sync::Arc;
use sumi_log::console::{ART, CONSOLE};
use tokio::sync::broadcast::{Receiver, error::RecvError};

use crate::State;
use crate::events::{JobEvent, Kind, Position, Source};

/// Seconds between stats lines unless --stats says otherwise.
pub const DEFAULT_STATS_SECS: u64 = 60;
/// Order of the stage timings in a done line; other keys follow alphabetically.
const STAGES: [&str; 7] = [
    "fetch",
    "detect",
    "ocr",
    "translate",
    "inpaint",
    "letter",
    "sfx",
];

/// Console settings resolved from the serve flags (banner facts the state does not keep).
#[derive(Debug, Clone)]
pub struct Options {
    /// seconds between stats lines; 0 = none. A quiet period prints no line.
    pub stats_secs: u64,
    /// the listen address and where host and port came from
    pub bind: String,
    /// the tier and why it was picked
    pub tier: String,
    /// where the model catalogue came from
    pub catalogue: String,
    /// the file holding the token: DATA_DIR/token (generated or reused) or --token-file
    pub token_file: Option<PathBuf>,
    /// false (`--token-hidden` / `[serve] show_token = false`): the banner names the file instead
    pub show_token: bool,
    /// routed translator profiles on this machine (profile, base_url): the shared-GPU hint
    pub local_llm: Vec<(String, String)>,
}

/// Stands in for a hidden token.
const HIDDEN: &str = "\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}";

/// The banner's token row: the token (and its file), or a mask that says where to find it.
fn token_text(token: &str, show: bool, file: Option<&std::path::Path>) -> String {
    match (show, file) {
        (true, Some(f)) => format!("{token}  (saved in {})", f.display()),
        (true, None) => token.to_string(),
        (false, Some(f)) => format!("{HIDDEN} (see {})", f.display()),
        (false, None) => format!("{HIDDEN} (set by --token)"),
    }
}

/// The id as shown: the first 12 characters (the log's job key, D40).
fn short(id: &str) -> &str {
    id.get(..12).unwrap_or(id)
}

/// 840ms, 2.61s
pub fn dur(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:.2}s", ms / 1000.0)
    } else {
        format!("{ms:.0}ms")
    }
}

fn source(s: &Source) -> String {
    match s {
        Source::Upload => "upload".into(),
        Source::Url(u) => {
            let u = u.split_once("://").map_or(u.as_str(), |x| x.1);
            if u.chars().count() > 48 {
                format!("{}…", u.chars().take(47).collect::<String>())
            } else {
                u.to_string()
            }
        }
    }
}

fn page(p: &Position) -> String {
    format!("{} ch.{} p.{}", p.series, p.chapter, p.page)
}

/// "detect 120ms · ocr 300ms · …": the pipeline stages in order (sub-timings and the total stay in
/// the job feed, /v1 and the JSON log).
pub fn stage_times(t: &BTreeMap<String, f64>) -> String {
    let mut keys: Vec<&String> = t.keys().filter(|k| STAGES.contains(&k.as_str())).collect();
    keys.sort_by_key(|k| {
        (
            STAGES.iter().position(|s| s == k).unwrap_or(STAGES.len()),
            (*k).clone(),
        )
    });
    keys.iter()
        .map(|k| format!("{k} {}", dur(t[*k])))
        .collect::<Vec<_>>()
        .join(" · ")
}

/// The start-up banner (after LISTENING on stdout).
pub(crate) fn banner(state: &State, o: &Options, url: &str, ready: Duration) {
    let s = &state.settings;
    let w = s.models.keys().map(String::len).max().unwrap_or(0);
    let models = s
        .models
        .iter()
        .map(|(k, v)| {
            let active = v.first().map_or("", |m| m.trim_end_matches('*'));
            match v.len() {
                0 | 1 => format!("{k:<w$}  {active}"),
                n => format!("{k:<w$}  {active}  (+{} installed)", n - 1),
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let token = token_text(&s.token, o.show_token, o.token_file.as_deref());
    tracing::info!(
        target: CONSOLE,
        kind = "banner",
        url,
        token = %token,
        device = %s.device,
        tier = %o.tier,
        models = %models,
        catalogue = %o.catalogue,
        bind = %o.bind,
        data = %s.data_dir.display(),
        ready = %format!("{:.1}s", ready.as_secs_f64()),
        "{} · API v1 · ready",
        s.server_name
    );
}

/// The pairing QR (D45) right after the banner, then a line pointing at its PNG. A hidden token
/// prints no QR (the PNG is still written, next to the token file). The QR is an [ART] record:
/// only the human console draws it; the JSON format and the log file skip it. `art` false: a
/// host that draws the QR itself (the TUI) gets the lines without the picture.
pub(crate) fn pairing(p: &crate::pairing::Pairing, show_token: bool, art: bool) {
    if art
        && show_token
        && let Some(qr) = &p.qr
    {
        tracing::info!(target: CONSOLE, kind = ART, "{qr}");
    }
    let urls = p.urls.join(" ");
    match (&p.png, show_token) {
        (Ok(png), true) => tracing::info!(
            target: CONSOLE,
            kind = "pairing",
            urls = %urls,
            "pair a phone: scan the QR from the translation settings; if the QR is not legible, open {}",
            png.display()
        ),
        (Ok(png), false) => tracing::info!(
            target: CONSOLE,
            kind = "pairing",
            urls = %urls,
            "pairing QR (holds the token, so not shown here): open {}",
            png.display()
        ),
        (Err(e), _) => tracing::warn!(
            target: CONSOLE,
            kind = "pairing",
            status = "warn",
            urls = %urls,
            "pairing QR unavailable: {e}"
        ),
    }
    if !p.lan {
        tracing::warn!(
            target: CONSOLE,
            kind = "pairing",
            status = "warn",
            "no LAN address found: a phone cannot reach this server (bind 0.0.0.0 or a LAN address)"
        );
    }
}

/// One warning line when the stages loaded on CUDA and a routed translator is on this machine.
pub(crate) fn colocated(state: &State, o: &Options) {
    let cuda = crate::colocated::on_cuda(state.devices.iter().map(|(_, d)| d.as_str()));
    if let Some(m) = crate::colocated::message(cuda, &o.local_llm) {
        tracing::warn!(target: CONSOLE, kind = "hint", status = "warn", "{m}");
    }
}

/// Shutdown started (a signal arrived).
pub(crate) fn stopping(state: &State, signal: &str) {
    let snap = state.snapshot();
    let running = snap.iter().filter(|j| j.state == "running").count();
    let queued = snap.iter().filter(|j| j.state == "queued").count();
    tracing::info!(
        target: CONSOLE,
        kind = "lifecycle",
        status = "warn",
        signal,
        running,
        queued,
        "shutting down: the running page stops at its next check, queued pages are dropped"
    );
}

/// A stop signal arrived before the server was listening: the load is abandoned.
pub(crate) fn stopped_while_loading(signal: &str) {
    tracing::info!(
        target: CONSOLE,
        kind = "lifecycle",
        status = "warn",
        signal,
        "stopped while loading models"
    );
}

/// Open connections were still open after the grace period; they are closed by the exit.
pub(crate) fn closed_connections() {
    tracing::info!(
        target: CONSOLE,
        kind = "lifecycle",
        status = "warn",
        "open connections closed (event streams, unfinished requests)"
    );
}

/// A second stop signal: exit at once.
pub(crate) fn forced(signal: &str) {
    tracing::info!(
        target: CONSOLE,
        kind = "lifecycle",
        status = "warn",
        signal,
        "forced exit"
    );
}

/// The server has stopped and freed the engine.
pub(crate) fn stopped() {
    tracing::info!(target: CONSOLE, kind = "lifecycle", status = "ok", "stopped");
}

struct Live {
    created: Instant,
    blocks: usize,
}

#[derive(Default)]
struct Window {
    done: usize,
    failed: usize,
    cancelled: usize,
    /// engine totals (ms) of the jobs done in this window
    totals: Vec<f64>,
}

/// Follow the job feed until the task is aborted: request lines, and a stats line every
/// `stats_secs` when anything happened or is pending.
pub(crate) async fn run(state: Arc<State>, mut rx: Receiver<JobEvent>, stats_secs: u64) {
    let mut live: HashMap<String, Live> = HashMap::new();
    let mut win = Window::default();
    let period = Duration::from_secs(stats_secs.max(1));
    let mut tick = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            ev = rx.recv() => match ev {
                Ok(ev) => on_event(&mut live, &mut win, ev),
                Err(RecvError::Lagged(n)) => tracing::warn!(
                    target: CONSOLE,
                    kind = "request",
                    status = "warn",
                    "console fell behind: {n} job events not shown"
                ),
                Err(RecvError::Closed) => return,
            },
            _ = tick.tick(), if stats_secs > 0 => stats(&state, &mut win, stats_secs),
        }
    }
}

fn on_event(live: &mut HashMap<String, Live>, win: &mut Window, ev: JobEvent) {
    let id = short(&ev.id);
    match ev.kind {
        Kind::Created {
            source: src,
            position,
            opts,
            depth,
        } => {
            live.insert(
                ev.id.clone(),
                Live {
                    created: ev.at,
                    blocks: 0,
                },
            );
            let depth_text = depth.map_or_else(|| "default".to_string(), |d| d.to_string());
            tracing::info!(
                target: CONSOLE,
                kind = "request",
                id,
                src = %source(&src),
                page = position.as_ref().map(|p| display(page(p))),
                depth = %depth_text,
                opts = %opts,
                "received"
            );
        }
        Kind::Restarted => {
            live.insert(
                ev.id.clone(),
                Live {
                    created: ev.at,
                    blocks: 0,
                },
            );
            tracing::info!(target: CONSOLE, kind = "request", id, "restarted");
        }
        Kind::Queued { pos } => {
            tracing::debug!(target: CONSOLE, kind = "request", id, "queued #{pos}")
        }
        Kind::Stage { stage } => {
            tracing::debug!(target: CONSOLE, kind = "request", id, "▸ {stage}")
        }
        Kind::Blocks { n } => {
            if let Some(l) = live.get_mut(&ev.id) {
                l.blocks = n;
            }
        }
        Kind::Patch => {}
        Kind::Done {
            timings_ms,
            context_used,
            ..
        } => {
            let l = live.remove(&ev.id);
            let wall = l
                .as_ref()
                .map(|l| ev.at.duration_since(l.created).as_secs_f64() * 1000.0);
            let total = timings_ms.get("total").copied().or(wall).unwrap_or(0.0);
            win.done += 1;
            win.totals.push(total);
            let stages = stage_times(&timings_ms);
            let sep = if stages.is_empty() { "" } else { " · " };
            let ctx = match context_used.as_deref() {
                Some("") => "none",
                Some(s) => s,
                None => "-",
            };
            tracing::info!(
                target: CONSOLE,
                kind = "request",
                status = "done",
                id,
                blocks = l.as_ref().map_or(0, |l| l.blocks),
                context_used = %ctx,
                wall = wall.map(|w| display(dur(w))),
                "done {}{sep}{stages}",
                dur(total)
            );
        }
        Kind::Failed {
            code,
            message,
            stage,
        } => {
            live.remove(&ev.id);
            win.failed += 1;
            let at = stage.map(|s| format!(" at {s}")).unwrap_or_default();
            tracing::warn!(
                target: CONSOLE,
                kind = "request",
                status = "failed",
                id,
                code = %code,
                "failed{at}: {message}"
            );
        }
        Kind::Cancelled => {
            live.remove(&ev.id);
            win.cancelled += 1;
            tracing::info!(target: CONSOLE, kind = "request", status = "cancelled", id, "cancelled");
        }
        Kind::Moved { from } => {
            if let Some(l) = live.remove(&from) {
                live.insert(ev.id.clone(), l);
            }
            tracing::debug!(target: CONSOLE, kind = "request", id, "fetched (was {})", short(&from));
        }
        Kind::Evicted => {
            tracing::debug!(target: CONSOLE, kind = "request", id, "evicted from the cache")
        }
    }
}

/// Nearest-rank percentile of sorted values.
fn pct(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn stats(state: &State, win: &mut Window, secs: u64) {
    let snap = state.snapshot();
    let queued = snap.iter().filter(|j| j.state == "queued").count();
    let running = snap.iter().filter(|j| j.state == "running").count();
    if win.done + win.failed + win.cancelled + queued + running == 0 {
        return;
    }
    let mut t = std::mem::take(&mut win.totals);
    t.sort_by(f64::total_cmp);
    let lat = if t.is_empty() {
        String::new()
    } else {
        format!(" · p50 {} p90 {}", dur(pct(&t, 0.5)), dur(pct(&t, 0.9)))
    };
    tracing::info!(
        target: CONSOLE,
        kind = "stats",
        done = win.done,
        failed = win.failed,
        cancelled = win.cancelled,
        queued,
        running,
        "last {secs}s{lat}"
    );
    *win = Window::default();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn records(f: impl FnOnce()) -> Vec<std::sync::Arc<sumi_log::LogRecord>> {
        use tracing_subscriber::prelude::*;
        let ring = sumi_log::Ring::new(64);
        let sub = tracing_subscriber::registry().with(sumi_log::RingLayer::new(ring.clone()));
        tracing::subscriber::with_default(sub, f);
        ring.since(0, 64)
    }

    /// The TUI draws the QR itself (art = false) but still logs the pairing line; a hidden token
    /// never gets the picture.
    #[test]
    fn pairing_art_only_when_asked_and_shown() {
        let dir = std::env::temp_dir().join(format!("sumi-u8-pair-{}", std::process::id()));
        let p = crate::pairing::Pairing::new("192.168.1.9:5031".parse().unwrap(), "t", &dir);
        let kinds = |art, show| {
            records(|| pairing(&p, show, art))
                .iter()
                .map(|r| r.field("kind").unwrap_or("").to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(kinds(true, true), [ART, "pairing"]);
        assert_eq!(kinds(false, true), ["pairing"]);
        assert_eq!(kinds(true, false), ["pairing"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn durations_and_stage_order() {
        assert_eq!(dur(840.4), "840ms");
        assert_eq!(dur(2614.0), "2.61s");
        let t: BTreeMap<String, f64> = [
            ("total", 2614.0),
            ("inpaint", 512.0),
            ("detect", 120.0),
            ("zeta", 1.0),
            ("ocr", 300.0),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        assert_eq!(stage_times(&t), "detect 120ms · ocr 300ms · inpaint 512ms");
        assert_eq!(pct(&[1.0, 2.0, 3.0, 4.0], 0.5), 3.0);
        assert_eq!(pct(&[5.0], 0.9), 5.0);
    }

    #[test]
    fn hidden_token_names_its_file_and_never_the_token() {
        let f = std::path::Path::new("data/token");
        assert_eq!(
            token_text("sumi-ab", true, Some(f)),
            "sumi-ab  (saved in data/token)"
        );
        assert_eq!(token_text("sumi-ab", true, None), "sumi-ab");
        let hidden = token_text("sumi-ab", false, Some(f));
        assert_eq!(hidden, format!("{HIDDEN} (see data/token)"));
        assert_eq!(HIDDEN.chars().count(), 8);
        let flag = token_text("sumi-ab", false, None);
        assert!(
            !hidden.contains("sumi-ab") && !flag.contains("sumi-ab"),
            "{flag}"
        );
    }

    #[test]
    fn short_ids_and_sources() {
        assert_eq!(short("0123456789abcdef"), "0123456789ab");
        assert_eq!(short("abc"), "abc");
        assert_eq!(source(&Source::Upload), "upload");
        assert_eq!(
            source(&Source::Url("https://cdn.example.org/a.webp".into())),
            "cdn.example.org/a.webp"
        );
        let long = format!("https://{}", "x".repeat(60));
        assert_eq!(source(&Source::Url(long)).chars().count(), 48);
    }
}
