//! `sumi serve` (D35): argument parsing and start-up of the API v1 server. The `sumi`
//! executable is the only host; it passes the raw arguments after `serve` plus the defaults it
//! owns ([`Host`]: project root, runtime, translator settings, tier and `[serve]` from sumi.toml).

use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};
use sumi_engine::inpaint::{InpaintKind, InpaintMode};
use sumi_engine::runtime::RuntimeConfig;
use sumi_engine::{EngineConfig, MemCaps, Tier, TranslateConfig};
use sumi_runtime::bind::{self, Layer};

use crate::{DEFAULT_HOST, DEFAULT_PORT, ServerConfig, Settings, TestHooks};

/// Defaults the host application owns; every one can be overridden by a flag.
#[derive(Debug, Clone)]
pub struct Host {
    /// folder with runtime/ and assets/ (`--root` overrides)
    pub root: PathBuf,
    /// folder with the model sub-folders
    pub models_dir: PathBuf,
    pub runtime: RuntimeConfig,
    /// translator profiles + routes from the host's config with keys resolved; Err = why they
    /// could not be resolved (reported only when `--backend config` needs them)
    pub translate: Result<sumi_translate::TranslateSettings, String>,
    /// (label, bind layer) of the host's config file, below flags and env (S1)
    pub config: Option<(String, Layer)>,
    /// None = auto-pick at load (`--tier` overrides)
    pub tier: Option<Tier>,
    /// per-stage model overrides by catalogue id (`[models]` in sumi.toml)
    pub overrides: sumi_engine::catalog::Overrides,
    /// try CUDA (`--no-gpu` turns it off)
    pub gpu: bool,
    /// show the bearer token in the banner and the log (`[serve] show_token`; `--token-hidden`
    /// overrides)
    pub show_token: bool,
    /// server default for options.instructions (`[translate] instructions`, D43)
    pub instructions: String,
    /// server default for options.vision (`[translate] vision`, D44)
    pub vision: bool,
}

/// The token in `DATA_DIR/token`, or a new `sumi-<32 hex>` one written there (D29).
fn generated_token(data_dir: &std::path::Path) -> Result<String> {
    let path = data_dir.join("token");
    if let Ok(t) = std::fs::read_to_string(&path) {
        let t = t.trim();
        if !t.is_empty() {
            return Ok(t.to_string());
        }
    }
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| anyhow::anyhow!("generate token: {e}"))?;
    let token = format!(
        "sumi-{}",
        bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
    );
    std::fs::create_dir_all(data_dir).with_context(|| format!("create {}", data_dir.display()))?;
    std::fs::write(&path, &token).with_context(|| format!("write {}", path.display()))?;
    Ok(token)
}

/// Exit codes of `sumi` and `sumi serve`: one table, printed in every `--help`.
pub mod exit {
    pub const OK: u8 = 0;
    /// config, runtime, models, I/O (stderr, or a JSON error object with --json)
    pub const ERROR: u8 = 1;
    /// bad arguments, or an interactive command without a terminal
    pub const USAGE: u8 = 2;
    /// some pages (batch) or models (download-models) failed
    pub const PARTIAL: u8 = 3;
    /// forced stop: a second Ctrl-C / SIGTERM ([`crate::EXIT_FORCED`])
    pub const FORCED: u8 = 130;
}

macro_rules! exit_codes {
    () => {
        "Exit codes:
  0    success
  1    error: config, runtime, models, I/O (stderr; a JSON error object on stdout with --json)
  2    bad arguments, or an interactive command (tui, config) without a terminal
  3    partly failed: some pages (batch) or models (download-models) failed
  130  forced stop (a second Ctrl-C / SIGTERM)
"
    };
}

/// The exit-code table ([`exit`]) as shown in every `--help`.
pub const EXIT_CODES: &str = exit_codes!();

/// A bad `sumi serve` argument; the host exits with [`exit::USAGE`].
#[derive(Debug)]
pub struct UsageError(pub String);

impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UsageError {}

/// `sumi serve --help` (and `sumi help serve`).
pub const USAGE: &str = concat!(
    "\
sumi serve — the Sumi API v1 HTTP server (stop with Ctrl-C / SIGTERM; a second one forces it)

USAGE:
  sumi [--config FILE] serve [OPTIONS]

Options:
  --host HOST              bind address (default 0.0.0.0 = all interfaces; env HOST)
  --port PORT              bind port (default 5031; 0 = free port; env PORT)
  --token TOKEN            bearer token (default: a generated sumi-<random> token, saved as
                           DATA_DIR/token and reused on later starts; printed at start)
  --token-file PATH        read the bearer token from a file (overrides --token)
  --token-hidden           keep the token out of the banner and every log line (the banner
                           names its file instead; default: [serve] show_token in sumi.toml)
  --data-dir DIR           spool/cache directory (default sumi-server-data)
  --root DIR               dir with models/, runtime/, assets/ (default: the sumi project root)
  --layout-dir DIR         layout model dir (default ROOT/models/layout-highres)
  --ocr-dir DIR            OCR model dir (default by --source-lang: zh ROOT/models/ocr-paddle-zh,
                           else ROOT/models/ocr-charspot-base, or -small if only it is installed)
  --inpaint FILE           LaMa ONNX (default ROOT/models/inpaint-lama/lama-manga-dynamic.onnx)
  --inpaint-fallback FILE  int8 Liiesl fallback (default ROOT/models/inpaint-lama-int8/*.onnx if present)
  --tier TIER              model tier: auto|gpu-8g|gpu-4g|cpu-16g|mobile-8g|lite-4g (default auto =
                           picked from free VRAM/RAM at start, D33; logged with the reason)
  --inpaint-mode MODE      auto|whole|buckets|windows (default auto)
  --inpaint-kind KIND      ogkalu|liiesl|nano (default ogkalu)
  --inpaint-mem MB         inpaint memory cap (default 4096)
  --backend BACKEND        config|local|none (default config = [translate.route] and profiles in
                           sumi.toml, keys from the OS keyring / env / file; local = every
                           language offline; none = no translation)
  --source-lang LANG       engine source language: auto|ja|zh|ko|es|fr|pt|ru (default auto = each
                           page's majority script, checked with the routed OCR; OCR and the
                           local translator follow ja)
  --translate-mem MB       translate memory cap override
  --no-warm                skip the warm-up run at load
  --no-gpu                 run CPU-only (device reports cpu)
  --no-server-fetch        disable image.url server fetch
  --queue-max N            queued jobs before busy (default 64)
  --cache-bytes N          blob LRU cap in bytes (default 4 GiB; 0 = unlimited)
  --max-upload N           max upload/fetch bytes (default 50 MiB)
  --wait-max SECS          ?wait= clamp (default 60)
  --priority-hold SECS     priority=stream hold without SSE (default 30)
  --ping SECS              SSE keep-alive interval (default 15)
  --fetch-timeout SECS     server fetch timeout (default 10)
  --context-kinds LIST     info.context.kinds, comma list (default source)
  --retry-after SECS       Retry-After on busy (default 2)
  --quiet                  log errors only (same as sumi -q); hides the console lines too
  --log-format FORMAT      console on stderr: human (themed by [ui] theme / --theme; colour unless
                           NO_COLOR or not a terminal, CLICOLOR_FORCE=1 forces it) | json (one
                           object per line); default [log] format in sumi.toml, else human
  --stats SECS             stats line interval, 0 = off (default 60; quiet periods print none)
  --test-hooks             enable test-only fault injection (protocol conformance tests):
    --busy                   every new job -> 503 busy
    --fail-fetch KIND        server fetch fails: forbidden|bad_image|timeout
    --fail-stage STAGE       jobs fail when they reach STAGE
    --fail-code CODE         error code for --fail-stage (default internal)
    --hold-stage STAGE       the first job reaching STAGE holds the GPU until restarted/cancelled
    --partial                translate jobs finish as partial (a line left untranslated)
  --help                   show this help
  --version                print the version and exit

Bind address: host and port each come from --host / --port, else env HOST / PORT,
else [serve] in sumi.toml, else 0.0.0.0:5031. The result and its source are logged at start.

",
    exit_codes!()
);

/// Parse `args` (everything after `sumi serve`) and serve until SIGINT / SIGTERM.
pub fn run(args: impl IntoIterator<Item = String> + Send, host: &Host) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    // stop signals are watched before anything else: a Ctrl-C while flags, token and config are
    // resolved stops cleanly instead of reaching the default handler
    let mut sigs = {
        let _rt = rt.enter();
        crate::signals()
    };
    let prepared = std::thread::scope(|s| {
        let (tx, rx) = tokio::sync::oneshot::channel();
        s.spawn(move || {
            let _ = tx.send(parse(args, host));
        });
        rt.block_on(async {
            tokio::select! {
                r = rx => r.map_err(|_| anyhow::anyhow!("serve start-up thread panicked"))?,
                Some(sig) = sigs.recv() => {
                    crate::console::stopped_while_loading(sig);
                    std::process::exit(0);
                }
            }
        })
    })?;
    match prepared {
        Parsed::Run(p) => rt.block_on(crate::serve_with(*p, sigs)),
        Parsed::Help => {
            print!("{USAGE}");
            Ok(())
        }
        Parsed::Version => {
            println!("{}", crate::product());
            Ok(())
        }
    }
}

/// The listen address of `sumi serve` and the TUI's server (S1): host and port each come from
/// `flags` > env HOST / PORT > the host's config (`[serve]`) > 0.0.0.0:5031.
pub fn listen(
    flags: &Layer,
    host: &Host,
    env: impl Fn(&str) -> Option<String>,
) -> Result<bind::Bind> {
    bind::resolve(
        flags,
        env,
        host.config.as_ref().map(|(p, l)| (p.as_str(), l)),
        DEFAULT_HOST,
        DEFAULT_PORT,
    )
}

/// A resolved server configuration, ready to [`start`].
pub struct Prepared {
    pub cfg: ServerConfig,
    /// what `sumi serve`'s console shows (an embedding host draws its own)
    pub console: crate::console::Options,
}

/// A server running in this process (the TUI's "Serve API"): its own tokio runtime on a thread.
/// [`ServerHandle::stop`] (or dropping it) shuts down gracefully: no new connections, waiting
/// jobs dropped, the running page stopped at its next check, models freed.
pub struct ServerHandle {
    pub state: std::sync::Arc<crate::State>,
    /// connectable URL on this machine (loopback for a wildcard bind)
    pub url: String,
    pub token: String,
    pub bind: std::net::SocketAddr,
    /// the listen address and where host and port came from (as in the banner)
    pub bind_desc: String,
    /// the pairing QR (D45) for `bind`; its PNG is in the data dir
    pub pairing: crate::pairing::Pairing,
    /// the token may be shown (`[serve] show_token`, `--token-hidden`)
    pub show_token: bool,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<Result<()>>>,
}

/// Load the engine, bind and serve on a new thread; returns once listening (or the error).
/// Blocks for the model load: call it off the UI thread. The console lines of `sumi serve`
/// (banner, pairing, requests, stats, shutdown) go to the log as well, so an embedding host's
/// log view shows them; the QR picture is left to the host.
pub fn start(p: Prepared) -> Result<ServerHandle> {
    let started = std::time::Instant::now();
    let console = p.console.clone();
    let (bind_desc, show_token) = (console.bind.clone(), console.show_token);
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let thread = std::thread::Builder::new()
        .name("sumi-server".into())
        .spawn(move || -> Result<()> {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_name("sumi-http")
                .build()?;
            rt.block_on(async move {
                let state = match crate::State::new(p.cfg) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = ready_tx.send(Err(anyhow!("{e:#}")));
                        return Ok(());
                    }
                };
                let listener = match crate::bind(&state).await {
                    Ok(l) => l,
                    Err(e) => {
                        state.close_engine();
                        let _ = ready_tx.send(Err(e));
                        return Ok(());
                    }
                };
                let addr = listener.local_addr()?;
                let url = bind::connect_url(addr);
                // subscribe before anyone can connect, so no request is missed
                let feed = state.jobs.subscribe();
                crate::console::banner(&state, &console, &url, started.elapsed());
                let pair = crate::pairing::Pairing::new(
                    addr,
                    &state.settings.token,
                    &state.settings.data_dir,
                );
                crate::console::pairing(&pair, console.show_token, false);
                crate::console::colocated(&state, &console);
                let follow =
                    tokio::spawn(crate::console::run(state.clone(), feed, console.stats_secs));
                let _ = ready_tx.send(Ok((state.clone(), addr, pair)));
                let st = state.clone();
                let r = crate::serve_until(state, listener, async move {
                    let _ = stop_rx.await;
                    crate::console::stopping(&st, "stop");
                })
                .await;
                follow.abort();
                if r.is_ok() {
                    crate::console::stopped();
                }
                r
            })
        })?;
    match ready_rx.recv() {
        Ok(Ok((state, bind, pairing))) => Ok(ServerHandle {
            url: bind::connect_url(bind),
            token: state.settings.token.clone(),
            state,
            bind,
            bind_desc,
            pairing,
            show_token,
            shutdown: Some(stop_tx),
            thread: Some(thread),
        }),
        Ok(Err(e)) => {
            let _ = thread.join();
            Err(e)
        }
        Err(_) => match thread.join() {
            Ok(Err(e)) => Err(e),
            _ => Err(anyhow!("server thread ended while starting")),
        },
    }
}

impl std::fmt::Debug for ServerHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // the token stays out of debug output
        f.debug_struct("ServerHandle")
            .field("url", &self.url)
            .field("bind", &self.bind)
            .finish_non_exhaustive()
    }
}

impl ServerHandle {
    /// Graceful shutdown; returns once the server thread ended.
    pub fn stop(mut self) -> Result<()> {
        self.shut()
    }

    fn shut(&mut self) -> Result<()> {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        match self.thread.take().map(|t| t.join()) {
            Some(Ok(r)) => r,
            Some(Err(_)) => Err(anyhow!("server thread panicked")),
            None => Ok(()),
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        let _ = self.shut();
    }
}

/// What `sumi serve ARGS` asks for.
pub enum Parsed {
    Run(Box<Prepared>),
    Help,
    Version,
}

/// [`parse`] for an embedding host that builds its own arguments: `None` = `--help` or
/// `--version` was given (nothing to start).
pub fn prepare(args: impl IntoIterator<Item = String>, host: &Host) -> Result<Option<Prepared>> {
    Ok(match parse(args, host)? {
        Parsed::Run(p) => Some(*p),
        Parsed::Help | Parsed::Version => None,
    })
}

/// Parse `args` and resolve the configuration (no output). Argument errors are [`UsageError`]s.
pub fn parse(args: impl IntoIterator<Item = String>, host: &Host) -> Result<Parsed> {
    let mut args = args.into_iter();
    let mut settings = Settings::default();
    let mut token_file: Option<PathBuf> = None;
    let mut show_token = host.show_token;
    settings.defaults.instructions = host.instructions.trim().to_string();
    settings.defaults.vision = host.vision;
    let n = settings.defaults.instructions.chars().count();
    if n > crate::config::MAX_INSTRUCTIONS {
        bail!(
            "[translate] instructions has {n} characters, at most {} are allowed",
            crate::config::MAX_INSTRUCTIONS
        );
    }
    let (mut flag_host, mut flag_port) = (None::<String>, None::<u16>);
    let (mut root, mut layout_dir, mut ocr_dir, mut inpaint, mut inpaint_fallback) = (
        None::<PathBuf>,
        None::<PathBuf>,
        None::<PathBuf>,
        None::<PathBuf>,
        None::<Option<PathBuf>>,
    );
    let (mut backend, mut source_lang) = ("config".to_string(), "auto".to_string());
    let (mut mode, mut kind) = (InpaintMode::Auto, InpaintKind::Ogkalu);
    let mut gpu = host.gpu;
    let mut tier = host.tier;
    let mut warm = true;
    let mut inpaint_mem: usize = MemCaps::default().inpaint;
    let mut translate_mem: Option<usize> = None;
    let mut device: Option<String> = None;
    let mut test_hooks = false;
    let mut hooks = TestHooks::default();
    let mut hook_flags: Vec<String> = Vec::new();
    let mut stats_secs = crate::console::DEFAULT_STATS_SECS;
    const STAGES: [&str; 6] = ["detect", "ocr", "translate", "inpaint", "letter", "sfx"];

    // every error in here is a bad argument (exit 2)
    let early = (|| -> Result<Option<Parsed>> {
        while let Some(a) = args.next() {
            let mut val = |name: &str| {
                args.next()
                    .with_context(|| format!("missing value for {name}"))
            };
            match a.as_str() {
                "--host" => {
                    let v = val("--host")?;
                    bind::check_host(&v).map_err(|e| anyhow!("--host {v:?}: {e}"))?;
                    flag_host = Some(v)
                }
                "--port" => {
                    let v = val("--port")?;
                    flag_port =
                        Some(bind::parse_port(&v).map_err(|e| anyhow!("--port {v:?}: {e}"))?)
                }
                "--token" => settings.token = val("--token")?,
                "--token-file" => token_file = Some(PathBuf::from(val("--token-file")?)),
                "--token-hidden" => show_token = false,
                "--data-dir" => settings.data_dir = PathBuf::from(val("--data-dir")?),
                "--root" => root = Some(PathBuf::from(val("--root")?)),
                "--layout-dir" => layout_dir = Some(PathBuf::from(val("--layout-dir")?)),
                "--ocr-dir" => ocr_dir = Some(PathBuf::from(val("--ocr-dir")?)),
                "--inpaint" => inpaint = Some(PathBuf::from(val("--inpaint")?)),
                "--inpaint-fallback" => {
                    inpaint_fallback = Some(Some(PathBuf::from(val("--inpaint-fallback")?)))
                }
                "--inpaint-mode" => {
                    mode = match val("--inpaint-mode")?.as_str() {
                        "auto" => InpaintMode::Auto,
                        "whole" => InpaintMode::Whole,
                        "buckets" => InpaintMode::Buckets,
                        "windows" => InpaintMode::Windows,
                        m => bail!("unknown --inpaint-mode {m}"),
                    }
                }
                "--inpaint-kind" => {
                    kind = match val("--inpaint-kind")?.as_str() {
                        "ogkalu" => InpaintKind::Ogkalu,
                        "liiesl" => InpaintKind::Liiesl,
                        "nano" => InpaintKind::Nano,
                        k => bail!("unknown --inpaint-kind {k}"),
                    }
                }
                "--inpaint-mem" => inpaint_mem = val("--inpaint-mem")?.parse()?,
                "--backend" => {
                    backend = val("--backend")?;
                    if !matches!(backend.as_str(), "config" | "local" | "none") {
                        bail!("--backend must be config, local or none (got {backend:?})");
                    }
                }
                "--source-lang" => {
                    source_lang = val("--source-lang")?;
                    if source_lang != "auto" && sumi_engine::Lang::parse(&source_lang).is_none() {
                        bail!("--source-lang must be auto, ja, zh, ko, es, fr, pt or ru (got {source_lang:?})");
                    }
                }
                "--translate-mem" => translate_mem = Some(val("--translate-mem")?.parse()?),
                "--no-warm" => warm = false,
                "--no-gpu" => gpu = false,
                "--tier" => {
                    tier = sumi_engine::Tier::parse(&val("--tier")?).map_err(|e| anyhow!(e))?
                }
                "--no-server-fetch" => settings.server_fetch = false,
                "--queue-max" => settings.queue_max = val("--queue-max")?.parse()?,
                "--cache-bytes" => settings.cache_bytes = val("--cache-bytes")?.parse()?,
                "--max-upload" => settings.max_upload_bytes = val("--max-upload")?.parse()?,
                "--wait-max" => settings.max_wait_s = val("--wait-max")?.parse()?,
                "--priority-hold" => {
                    settings.priority_hold_secs = val("--priority-hold")?.parse()?
                }
                "--ping" => settings.ping_secs = val("--ping")?.parse()?,
                "--fetch-timeout" => {
                    settings.fetch_timeout_secs = val("--fetch-timeout")?.parse()?
                }
                "--context-kinds" => {
                    settings.context.kinds = val("--context-kinds")?
                        .split(',')
                        .filter(|k| !k.is_empty())
                        .map(String::from)
                        .collect()
                }
                "--retry-after" => settings.retry_after_s = val("--retry-after")?.parse()?,
                "--device" => device = Some(val("--device")?),
                // the host applies it as the log level before start-up (same as sumi -q)
                "--quiet" => {}
                // the host picks the formatter before logging starts; checked here
                "--log-format" => {
                    let v = val("--log-format")?;
                    if !matches!(v.as_str(), "human" | "json") {
                        bail!("--log-format must be human or json (got {v:?})");
                    }
                }
                "--stats" => {
                    let v = val("--stats")?;
                    stats_secs = v
                        .parse()
                        .map_err(|_| anyhow!("--stats {v:?}: expected whole seconds"))?;
                }
                "--test-hooks" => test_hooks = true,
                "--busy" => {
                    hook_flags.push(a.clone());
                    hooks.busy = true
                }
                "--fail-fetch" => {
                    hook_flags.push(a.clone());
                    let k = val("--fail-fetch")?;
                    if !["forbidden", "bad_image", "timeout"].contains(&k.as_str()) {
                        bail!("--fail-fetch must be forbidden|bad_image|timeout");
                    }
                    hooks.fail_fetch = Some(k)
                }
                "--fail-stage" | "--hold-stage" => {
                    hook_flags.push(a.clone());
                    let s = val(&a)?;
                    if !STAGES.contains(&s.as_str()) {
                        bail!("{a}: unknown stage {s}");
                    }
                    if a == "--fail-stage" {
                        hooks.fail_stage = Some(s)
                    } else {
                        hooks.hold_stage = Some(s)
                    }
                }
                "--partial" => {
                    hook_flags.push(a.clone());
                    hooks.partial = true
                }
                "--fail-code" => {
                    hook_flags.push(a.clone());
                    hooks.fail_code = Some(val("--fail-code")?)
                }
                "--help" | "-h" => return Ok(Some(Parsed::Help)),
                "--version" | "-V" => return Ok(Some(Parsed::Version)),
                other => bail!("unknown argument {other} (see sumi serve --help)"),
            }
        }
        if !test_hooks && !hook_flags.is_empty() {
            bail!(
                "{} requires --test-hooks (test-only fault injection)",
                hook_flags.join(", ")
            );
        }
        Ok(None)
    })()
    .map_err(|e| anyhow::Error::new(UsageError(format!("{e:#}"))))?;
    if let Some(r) = early {
        return Ok(r);
    }
    let listen = listen(
        &Layer {
            host: flag_host,
            port: flag_port,
        },
        host,
        bind::process_env,
    )?;
    tracing::info!(bind = %listen, "bind address");
    let bind_desc = listen.to_string();
    settings.host = listen.host;
    settings.port = listen.port;
    let mut token_path = None;
    if let Some(f) = token_file {
        settings.token = std::fs::read_to_string(&f)
            .with_context(|| format!("read token file {}", f.display()))?
            .trim()
            .to_string();
        token_path = Some(f);
    }
    if settings.token.is_empty() {
        let f = settings.data_dir.join("token");
        settings.token = generated_token(&settings.data_dir)?;
        if show_token {
            tracing::info!(token = %settings.token, file = %f.display(), "bearer token");
        } else {
            tracing::info!(file = %f.display(), "bearer token (hidden)");
        }
        token_path = Some(f);
    }
    // --root replaces every host default derived from the project root
    let (root, models, runtime_base, translate_base) = match root {
        Some(r) => {
            let m = r.join("models");
            let t = host
                .translate
                .clone()
                .map(|t| sumi_translate::TranslateSettings {
                    models_dir: m.clone(),
                    ..t
                });
            (r.clone(), m, RuntimeConfig::from_root(&r), t)
        }
        None => (
            host.root.clone(),
            host.models_dir.clone(),
            host.runtime.clone(),
            host.translate.clone(),
        ),
    };
    let layout = layout_dir.unwrap_or_else(|| models.join("layout-highres"));
    // D24 routing: zh -> Paddle, ja -> charspot (small tier if only it is installed)
    let ocr = ocr_dir.unwrap_or_else(|| sumi_engine::models::ocr_dir(&models, &source_lang));
    let inpaint = inpaint.unwrap_or_else(|| models.join("inpaint-lama/lama-manga-dynamic.onnx"));
    let fallback = match inpaint_fallback {
        Some(v) => v,
        None => {
            let p = models.join("inpaint-lama-int8/lama-manga_int8.onnx");
            p.is_file().then_some(p)
        }
    };
    let base = device.unwrap_or_else(|| if gpu { "cuda".into() } else { "cpu".into() });
    settings.device = device_desc(
        &base,
        gpu_name().as_deref(),
        sumi_engine::stages::total_vram_mib(),
    );

    let runtime = RuntimeConfig {
        translate_mem_mb: translate_mem.unwrap_or(runtime_base.translate_mem_mb),
        cuda: gpu,
        ..runtime_base
    };
    let mut translate = match backend.as_str() {
        "none" => None,
        "local" => Some(TranslateConfig {
            lang: source_lang,
            settings: sumi_translate::TranslateSettings::local(models.clone()),
        }),
        _ => Some(TranslateConfig {
            lang: source_lang,
            settings: translate_base.map_err(|e| anyhow!("translator: {e}"))?,
        }),
    };
    // D43: capabilities of every routed endpoint (short timeouts) before identity and /v1/info
    if let Some(t) = translate.as_mut() {
        sumi_translate::profile::resolve_caps_all(&mut t.settings);
    }
    let mut engine = EngineConfig {
        runtime,
        gpu,
        mem: MemCaps {
            inpaint: inpaint_mem,
            ..MemCaps::default()
        },
        layout_main: layout.join("koharu-layout-highres.onnx"),
        layout_head: layout.join("koharu-layout-highres-mask-head-fp16.onnx"),
        tier,
        models_dir: models,
        overrides: host.overrides.clone(),
        ocr_dir: ocr,
        inpaint,
        inpaint_kind: kind,
        inpaint_mode: mode,
        warm_up: warm,
        inpaint_fallback: fallback,
        dialogue_font: root.join("assets/fonts/anime_ace.ttf"),
        sfx_font: root.join("assets/fonts/Bangers-Regular.ttf"),
        translate,
    };
    // D33: resolve once here so the identity (job ids, D27) and /v1/info see the loaded tier
    let (picked, why) = engine.resolve_tier();
    tracing::info!(tier = picked.as_str(), reason = %why, "model tier");
    let tier_desc = format!("{} ({why})", picked.as_str());
    engine.tier = Some(picked);
    let resolved = engine.resolve_models(picked).context("resolving models")?;
    for f in &resolved.fallbacks {
        tracing::warn!("{f}");
    }
    let local_llm = engine
        .translate
        .as_ref()
        .map(|t| crate::colocated::local_endpoints(&t.settings))
        .unwrap_or_default();
    let (cat, src) = engine.catalog();
    let remote = engine.translate.as_ref().and_then(|t| {
        t.settings
            .endpoint(sumi_translate::primary(&t.lang))
            .map(|(name, _)| name.to_string())
    });
    settings.models = info_models(&cat, &resolved, &engine.models_dir, remote.as_deref());
    settings.tier = info_tier(&resolved, &engine.overrides);
    settings.translators = info_translators(engine.translate.as_ref(), &settings.languages_source);
    settings.translator_features =
        info_translator_features(engine.translate.as_ref(), &settings.languages_source);
    let active: Vec<String> = settings
        .models
        .iter()
        .map(|(k, v)| format!("{k}={}", v[0]))
        .collect();
    tracing::info!(catalogue = %src, models = %active.join(" "), "models");
    Ok(Parsed::Run(Box::new(Prepared {
        cfg: ServerConfig {
            settings,
            engine,
            hooks,
        },
        console: crate::console::Options {
            stats_secs,
            bind: bind_desc,
            tier: tier_desc,
            catalogue: src.to_string(),
            token_file: token_path,
            show_token,
            local_llm,
        },
    })))
}

/// `/v1/info` device with familiar detail after the backend name, so "cuda" reads as a graphics
/// card: "cuda (NVIDIA GeForce RTX 4070, 12 GB)", "cpu (16 threads)". Display only: the job
/// identity uses the gpu flag, not this string.
pub fn device_desc(base: &str, gpu: Option<&str>, vram_mib: Option<u64>) -> String {
    if base == "cpu" {
        return match std::thread::available_parallelism() {
            Ok(n) => format!("cpu ({} threads)", n.get()),
            Err(_) => "cpu".to_string(),
        };
    }
    match (gpu.map(str::trim).filter(|g| !g.is_empty()), vram_mib) {
        (Some(g), Some(m)) => format!("{base} ({g}, {} GB)", (m + 512) / 1024),
        (Some(g), None) => format!("{base} ({g})"),
        _ => base.to_string(),
    }
}

/// GPU 0 name via nvidia-smi; None when unavailable.
pub fn gpu_name() -> Option<String> {
    let o = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&o.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    (!s.is_empty()).then_some(s)
}

/// `/v1/info` tier: the preset actually running. "manual" when a `[models]` override is in
/// effect (one set aside for the language does not count), else the resolved preset name.
pub fn info_tier(
    r: &sumi_engine::catalog::Resolved,
    overrides: &sumi_engine::catalog::Overrides,
) -> String {
    let applied = overrides.iter().any(|(st, id)| {
        r.id(*st) == Some(id.as_str()) && !r.fallbacks.iter().any(|f| f.stage == *st)
    });
    if applied {
        "manual".to_string()
    } else {
        r.preset.as_str().to_string()
    }
}

/// `/v1/info` translators: per source language "local", the endpoint profile ("name (model)"), or "none".
pub fn info_translators(
    t: Option<&sumi_engine::TranslateConfig>,
    langs: &[String],
) -> std::collections::BTreeMap<String, String> {
    langs
        .iter()
        .filter(|l| l.as_str() != "auto")
        .map(|l| {
            let v = match t {
                None => "none".to_string(),
                Some(t) => match t.settings.endpoint(l) {
                    None => "local".to_string(),
                    Some((name, s)) => match &s.model {
                        Some(m) if !m.is_empty() => format!("{name} ({m})"),
                        _ => name.to_string(),
                    },
                },
            };
            (l.clone(), v)
        })
        .collect()
}

/// `/v1/info` translator_features: per source language routed to an endpoint, whether it honours
/// instructions (every prompt-taking translator) and the page image (accepted images). Languages
/// on a local translator are absent (D43/D44).
pub fn info_translator_features(
    t: Option<&sumi_engine::TranslateConfig>,
    langs: &[String],
) -> std::collections::BTreeMap<String, crate::config::TranslatorFeatures> {
    let Some(t) = t else {
        return Default::default();
    };
    langs
        .iter()
        .filter(|l| l.as_str() != "auto")
        .filter_map(|l| {
            t.settings.endpoint(l).map(|(_, s)| {
                (
                    l.clone(),
                    crate::config::TranslatorFeatures {
                        instructions: true,
                        vision: s.accepts_image(),
                    },
                )
            })
        })
        .collect()
}

/// `/v1/info` models: per stage the active model first (marked `*`), then the other installed
/// catalogue models of that stage the engine can load. A remote translator shows as its profile.
pub fn info_models(
    cat: &sumi_engine::catalog::Catalog,
    r: &sumi_engine::catalog::Resolved,
    models: &std::path::Path,
    remote_translate: Option<&str>,
) -> std::collections::BTreeMap<String, Vec<String>> {
    use sumi_engine::catalog::Stage;
    let mut out = std::collections::BTreeMap::new();
    for (st, id) in &r.models {
        let active = match (st, remote_translate) {
            (Stage::Translate, Some(b)) => b.to_string(),
            _ => id.clone(),
        };
        let mut v = vec![format!("{active}*")];
        for m in &cat.models {
            if m.stage == *st
                && m.id != active
                && m.wired()
                && !m.companion()
                && m.installed(models)
            {
                v.push(m.id.clone());
            }
        }
        out.insert(st.as_str().to_string(), v);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host(cfg: Option<Layer>) -> Host {
        let root = std::env::temp_dir();
        Host {
            runtime: RuntimeConfig::from_root(&root),
            models_dir: root.join("models"),
            root,
            translate: Err("unused".into()),
            config: cfg.map(|l| ("s.toml".to_string(), l)),
            tier: None,
            overrides: Default::default(),
            gpu: false,
            show_token: true,
            instructions: String::new(),
            vision: false,
        }
    }

    /// `sumi serve` and the TUI's server share this: flags > env > [serve] > 0.0.0.0:5031.
    #[test]
    fn listen_precedence_is_flags_env_serve_default() {
        let none = |_: &str| None::<String>;
        let serve = Layer {
            host: Some("192.168.1.9".into()),
            port: Some(6000),
        };
        let b = listen(&Layer::default(), &host(None), none).unwrap();
        assert_eq!(b.addr(), "0.0.0.0:5031");
        let b = listen(&Layer::default(), &host(Some(serve.clone())), none).unwrap();
        assert_eq!(
            b.to_string(),
            "192.168.1.9:6000 (host: config s.toml, port: config s.toml)"
        );
        let env = |k: &str| (k == "PORT").then(|| "7000".to_string());
        let b = listen(&Layer::default(), &host(Some(serve.clone())), env).unwrap();
        assert_eq!(b.addr(), "192.168.1.9:7000");
        let flags = Layer {
            host: Some("127.0.0.1".into()),
            port: Some(0),
        };
        let b = listen(&flags, &host(Some(serve)), env).unwrap();
        assert_eq!(b.to_string(), "127.0.0.1:0 (host: --host, port: --port)");
    }

    /// `sumi serve` argument parsing honours [serve] host/port (no flags, no env).
    #[test]
    fn parse_uses_serve_section() {
        let serve = Layer {
            host: Some("127.0.0.1".into()),
            port: Some(6123),
        };
        let b = listen(&Layer::default(), &host(Some(serve)), |_| None).unwrap();
        assert_eq!((b.host.as_str(), b.port), ("127.0.0.1", 6123));
    }
    use sumi_engine::catalog::{Catalog, Overrides, resolve};

    #[test]
    fn device_desc_names_the_card() {
        assert_eq!(
            device_desc(
                "cuda",
                Some("NVIDIA GeForce RTX 5070 Ti Laptop GPU"),
                Some(12227)
            ),
            "cuda (NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12 GB)"
        );
        assert_eq!(device_desc("cuda", None, None), "cuda");
        assert_eq!(device_desc("cuda", Some(" "), Some(8000)), "cuda");
        assert!(device_desc("cpu", Some("x"), Some(1)).starts_with("cpu"));
    }

    #[test]
    fn info_tier_is_manual_only_when_an_override_is_applied() {
        let cat = Catalog::embedded();
        let none = Overrides::new();
        let r = resolve(&cat, Tier::Gpu8, &none, "ja").unwrap();
        assert_eq!(info_tier(&r, &none), "gpu-8g");
        let mut o = Overrides::new();
        o.insert(
            sumi_engine::catalog::Stage::Inpaint,
            "inpaint-lama-int8".into(),
        );
        let r = resolve(&cat, Tier::Gpu8, &o, "ja").unwrap();
        assert_eq!(info_tier(&r, &o), "manual");
    }

    #[test]
    fn info_models_mark_the_active_model_per_stage() {
        let cat = Catalog::embedded();
        let r = resolve(&cat, Tier::Mobile8, &Overrides::new(), "ja").unwrap();
        let none = std::env::temp_dir().join("sumi-no-models");
        let m = info_models(&cat, &r, &none, None);
        assert_eq!(m["detect"], vec!["layout-h792*".to_string()]);
        assert_eq!(m["inpaint"], vec!["inpaint-nano*".to_string()]);
        assert_eq!(m["ocr"][0], "ocr-charspot-base*");
        let m = info_models(&cat, &r, &none, Some("openai"));
        assert_eq!(m["translate"], vec!["openai*".to_string()]);
        assert!(!m.contains_key("mask"));
    }
}
