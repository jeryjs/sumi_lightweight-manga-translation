//! `sumi` CLI (bare `sumi` in a terminal opens the TUI):
//!   sumi [tui] [INPUT...]          interactive mouse TUI
//!   sumi config                    edit sumi.toml in a TUI
//!   sumi [--config FILE] [-q|-v|-vv] INPUT... [-o OUTDIR] [PIPELINE FLAGS]
//!   sumi serve [SERVER FLAGS]          API v1 server (sumi-server library; `sumi serve --help`)
//!   sumi download-models [KEY...]
//!
//! PIPELINE FLAGS: --backend config|local, --lang auto|ja|zh, --device auto|cuda|cpu,
//!   --no-sfx, --no-uppercase, --debug, --meta
//!
//! Defaults for `--device` and `--backend` (and paths, GPU cap, translator endpoint) come from
//! `sumi.toml` at the project root; CLI flags override the config.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Result, anyhow};
use clap::{Args, Parser, Subcommand};

use sumi::config::{self, Config};
use sumi::engine::{BatchEvent, EngineHost, PageInfo, PipelineOptions, default_out_dir};
use sumi::models;
use sumi_log::Verbosity;
use sumi_runtime::runtime::{DevicePref, project_root};

mod tui;

#[derive(Parser, Debug)]
#[command(
    name = "sumi",
    version,
    about = "Local light manga translation pipeline (JP->EN): detect, OCR, translate, inpaint, letter (incl. SFX)",
    subcommand_negates_reqs = true
)]
struct Cli {
    /// config file (default: `<root>/sumi.toml` when present)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// log more: -v info, -vv debug (default: [log] level, SUMI_LOG / RUST_LOG override it)
    #[arg(long, short = 'v', global = true, action = clap::ArgAction::Count)]
    verbose: u8,

    /// log errors only
    #[arg(long, short = 'q', global = true, conflicts_with = "verbose")]
    quiet: bool,

    /// colour theme of the TUI and the sumi serve console: system (terminal colours), ai, matcha,
    /// sakura, sumi
    /// (default: `[ui].theme` from sumi.toml, else sumi)
    #[arg(long, global = true, value_parser = ["system", "ai", "matcha", "sakura", "sumi"])]
    theme: Option<String>,

    #[command(subcommand)]
    command: Option<Command>,

    /// input page images or folders (searched recursively); none = open the TUI
    inputs: Vec<PathBuf>,

    /// output directory
    #[arg(short = 'o', long = "out")]
    out: Option<PathBuf>,

    /// machine-readable output: one JSON object per page on stdout (NDJSON), logs on stderr.
    /// Exit codes: 0 ok, 1 fatal error, 2 bad arguments, 3 some pages failed
    #[arg(long)]
    json: bool,

    #[command(flatten)]
    pipe: PipelineArgs,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Interactive mouse TUI (default when `sumi` runs without inputs in a terminal)
    Tui {
        /// pre-load these pages / folders
        inputs: Vec<PathBuf>,
        /// output directory
        #[arg(short = 'o', long = "out")]
        out: Option<PathBuf>,
        #[command(flatten)]
        pipe: PipelineArgs,
    },
    /// Edit sumi.toml in a TUI
    Config,
    /// Show detected hardware, the defaults picked for it, and model/runtime status
    Doctor,
    /// Run the Sumi API v1 server (bearer token; flags: `sumi serve --help`)
    #[command(disable_help_flag = true)]
    Serve {
        /// server flags, parsed by the sumi-server library
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Download the free ONNX model stack from Hugging Face into `models/`
    DownloadModels {
        /// only fetch these models: layout-highres, ocr-charspot-base, ocr-charspot-small,
        /// inpaint-lama, inpaint-lama-int8, translate, zh-ocr, zh-translate (default: all used)
        keys: Vec<String>,
    },
}

/// Pipeline flags shared by the batch run and `serve`.
#[derive(Args, Debug)]
struct PipelineArgs {
    /// translator: config (`[translate.route]` and endpoint profiles in sumi.toml; keys from the
    /// OS keyring, an env var or the file) or local (every language offline) (default: config)
    #[arg(long, value_parser = ["config", "local"])]
    backend: Option<String>,

    /// source language of the pages: auto (each page's majority script), ja (Japanese manga)
    /// or zh (Chinese manhua) (default: `[translate].source` from sumi.toml, else auto)
    #[arg(long, value_parser = ["auto", "ja", "zh"])]
    lang: Option<String>,

    /// onnxruntime device: auto (CUDA where it helps), cuda, or cpu
    /// (default: `[runtime].device` from sumi.toml, else auto)
    #[arg(long, value_parser = ["auto", "cuda", "cpu"])]
    device: Option<String>,

    /// model preset: auto (picked from free VRAM/RAM), gpu-8g, gpu-4g, cpu-16g, mobile-8g, lite-4g
    /// (default: `[models].preset` from sumi.toml, else auto; `[models]` stage overrides still apply)
    #[arg(long, value_parser = ["auto", "gpu-8g", "gpu-4g", "cpu-16g", "mobile-8g", "lite-4g"])]
    tier: Option<String>,

    /// disable SFX (onomatopoeia) translation and lettering
    #[arg(long)]
    no_sfx: bool,

    /// keep translation casing instead of ALL CAPS comic style
    #[arg(long)]
    no_uppercase: bool,

    /// also write the clean plate (`<stem>-03-clean.png`)
    /// (default: `[output].debug` from sumi.toml, else off)
    #[arg(long)]
    debug: bool,

    /// also write `<stem>.json` page metadata (default: `[output].meta`, else off)
    #[arg(long)]
    meta: bool,
}

impl PipelineArgs {
    /// Merge flags with `sumi.toml` defaults.
    fn resolve(&self, cfg: &Config) -> Result<(PipelineOptions, DevicePref)> {
        let device = self.device.as_deref().unwrap_or(&cfg.runtime.device);
        let pref: DevicePref = device
            .parse()
            .map_err(|_| anyhow!("invalid device {device:?} (expected auto, cuda or cpu)"))?;
        let opts = PipelineOptions {
            debug: self.debug || cfg.output.debug,
            meta: self.meta || cfg.output.meta,
            backend: self.backend.clone().unwrap_or_else(|| "config".into()),
            lang: self
                .lang
                .clone()
                .unwrap_or_else(|| cfg.translate.source.clone()),
            uppercase: !self.no_uppercase,
            sfx: !self.no_sfx,
            tier: self
                .tier
                .clone()
                .unwrap_or_else(|| cfg.models.preset.clone()),
            instructions: config::translate_cfg().instructions,
            vision: config::translate_cfg().vision,
        };
        Ok((opts, pref))
    }
}

/// Set when at least one page failed in a batch run (exit code 3).
static PAGE_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn main() -> ExitCode {
    // one version users see: this executable's (banner, /v1/info server)
    sumi_server::set_product("sumi", env!("CARGO_PKG_VERSION"));
    sumi::config::install_runtime_settings();
    match run() {
        Ok(()) if PAGE_FAILED.load(std::sync::atomic::Ordering::Relaxed) => ExitCode::from(3),
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn load(opts: &PipelineOptions, pref: DevicePref) -> Result<EngineHost> {
    anyhow::ensure!(
        sumi_runtime::runtime::ort_dll_path().is_some(),
        "ONNX Runtime not found: put onnxruntime.dll next to sumi.exe (or in runtime/ort/)"
    );
    let miss = models::missing_required(opts);
    anyhow::ensure!(
        miss.is_empty(),
        "missing models: {} (in {}). Run: sumi download-models  (or open sumi and press m)",
        miss.join(", "),
        sumi::config::models_dir().display()
    );
    for w in models::warnings(opts) {
        tracing::warn!("{w}");
    }
    let host = EngineHost::load(opts, pref)?;
    tracing::info!(secs = format!("{:.2}", host.load_secs), "models loaded");
    Ok(host)
}

/// Install the log pipeline. Level: -q / -v / -vv > SUMI_LOG > RUST_LOG > [log] level > defaults.
/// stderr gets `stderr` outside the TUI.
fn start_logging(
    cfg: &Config,
    verbosity: Verbosity,
    tui: bool,
    stderr: Box<dyn sumi_log::Format>,
) -> Result<()> {
    let level = sumi_log::level::resolve(verbosity, |k| std::env::var(k).ok(), cfg.log_level())?;
    sumi_log::init(sumi_log::Options {
        mode: if tui {
            sumi_log::Mode::Tui
        } else {
            sumi_log::Mode::Stderr(stderr)
        },
        dir: Some(config::log_dir()),
        level,
    })?;
    sumi_log::on_level_change(sumi_runtime::runtime::set_ort_log_level);
    if cfg.runtime.verbose.is_some() {
        tracing::warn!(
            "runtime.verbose in sumi.toml is replaced by [log] level (error|warn|info|debug|trace); remove it"
        );
    }
    Ok(())
}

/// sumi serve's console format (D40): --log-format > [log] format > human, themed by --theme >
/// [ui] theme. Batch runs keep the plain format.
fn serve_console(args: &[String], cfg: &Config, theme: Option<&str>) -> Box<dyn sumi_log::Format> {
    use std::io::IsTerminal;
    let flag = args
        .iter()
        .position(|a| a == "--log-format")
        .and_then(|i| args.get(i + 1));
    match flag.map(String::as_str).or(cfg.log.format.as_deref()) {
        Some("json") => Box::new(sumi_log::console::Json),
        _ => Box::new(sumi_log::console::Console {
            theme: sumi::palette::console_theme(theme.unwrap_or(&cfg.ui.theme)),
            colour: sumi_log::console::stderr_colour(),
            // pm2 / journald stamp lines themselves
            time: std::io::stderr().is_terminal(),
        }),
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let cfg = config::init(cli.config.as_deref())?;
    // the TUI owns the terminal: logs go to the ring and the file only
    let tui = match &cli.command {
        Some(Command::Tui { .. } | Command::Config) => true,
        None => cli.inputs.is_empty() && tui::interactive(),
        _ => false,
    };
    // sumi serve --quiet is the same as sumi -q
    let serve_quiet = matches!(&cli.command, Some(Command::Serve { args }) if args.iter().any(|a| a == "--quiet"));
    let stderr: Box<dyn sumi_log::Format> = match &cli.command {
        Some(Command::Serve { args }) => serve_console(args, cfg, cli.theme.as_deref()),
        _ => Box::new(sumi_log::Plain::STDERR),
    };
    start_logging(
        cfg,
        Verbosity::from_flags(cli.verbose, cli.quiet || serve_quiet),
        tui,
        stderr,
    )?;
    tui::set_theme(cli.theme.as_deref().unwrap_or(&cfg.ui.theme));
    match cli.command {
        Some(Command::DownloadModels { keys }) => {
            let opts = PipelineOptions {
                lang: cfg.translate.source.clone(),
                ..Default::default()
            };
            return models::download_models(&keys, &opts);
        }
        Some(Command::Serve { args }) => {
            let label = config::config_path(cli.config.as_deref())
                .display()
                .to_string();
            let host = sumi::engine::serve_host(label)?;
            return sumi_server::launch::run(args, &host);
        }
        Some(Command::Tui { inputs, out, pipe }) => {
            let (opts, pref) = pipe.resolve(cfg)?;
            return tui::run(
                &config::config_path(cli.config.as_deref()),
                opts,
                pref,
                out,
                inputs,
            );
        }
        Some(Command::Doctor) => return doctor(cfg),
        Some(Command::Config) => {
            return tui::run_config(&config::config_path(cli.config.as_deref()));
        }
        None => {}
    }

    if cli.inputs.is_empty() {
        if tui::interactive() {
            let (opts, pref) = cli.pipe.resolve(cfg)?;
            return tui::run(
                &config::config_path(cli.config.as_deref()),
                opts,
                pref,
                cli.out,
                Vec::new(),
            );
        }
        use clap::CommandFactory;
        Cli::command().print_help()?;
        return Ok(());
    }
    // folders expand to their images (recursive, sorted); plain files pass through
    let inputs: Vec<PathBuf> = cli
        .inputs
        .iter()
        .flat_map(|p| {
            if p.is_dir() {
                tui::collect_images(p)
            } else {
                vec![p.clone()]
            }
        })
        .collect();
    anyhow::ensure!(!inputs.is_empty(), "no images found in the given inputs");

    let (opts, pref) = cli.pipe.resolve(cfg)?;
    let out_dir = cli.out.unwrap_or_else(default_out_dir);
    let json = cli.json;
    let host = load(&opts, pref)?;
    tracing::info!(devices = %host.device_summary(), "engine ready");

    let t_all = Instant::now();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let (ok, failed) = host.run_batch(&inputs, &out_dir, &opts, &cancel, &mut |ev| match ev {
        BatchEvent::Start { .. } | BatchEvent::Stage { .. } => {}
        BatchEvent::Done {
            path, info, secs, ..
        } => {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            if json {
                println!(
                    "{}",
                    serde_json::json!({ "ok": true, "secs": (secs * 100.0).round() / 100.0, "page": info })
                );
            } else if let Err(e) = print_page(name, info, secs) {
                tracing::error!(page = name, error = %format!("{e:#}"), "page report failed");
            }
        }
        BatchEvent::Failed { path, error, .. } => {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            if json {
                println!(
                    "{}",
                    serde_json::json!({ "ok": false, "input": path.display().to_string(), "error": error })
                );
            } else {
                eprintln!("\n=== {name}: FAILED: {error}");
            }
        }
    });
    let secs = t_all.elapsed().as_secs_f64();
    if json {
        println!(
            "{}",
            serde_json::json!({ "done": true, "ok": ok, "failed": failed, "secs": (secs * 100.0).round() / 100.0, "out_dir": out_dir.display().to_string() })
        );
    } else {
        println!(
            "\n{ok} ok, {failed} failed in {secs:.1}s -> {}",
            out_dir.display()
        );
    }
    if failed > 0 {
        PAGE_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(())
}

fn print_page(name: &str, info: &PageInfo, dt: f64) -> Result<()> {
    println!(
        "\n=== {name} -> {}  ({dt:.1}s, {}x{})",
        info.output, info.size[0], info.size[1]
    );
    println!("   timings: {}", serde_json::to_string(&info.timings_s)?);
    for (i, b) in info.blocks.iter().enumerate() {
        if !b.translation.is_empty() {
            println!(
                "   #{i:<2} [{:6}] {:?} -> {:?}",
                b.kind, b.text, b.translation
            );
        } else if !b.text.is_empty() {
            println!("   #{i:<2} [{:6}] {:?} (not translated)", b.kind, b.text);
        }
    }
    Ok(())
}

fn doctor(cfg: &Config) -> Result<()> {
    let p = sumi_runtime::hardware::profile();
    let root = project_root();
    let ok = |b: bool| if b { "ok" } else { "MISSING" };
    println!("sumi {}", env!("CARGO_PKG_VERSION"));
    println!(
        "hardware   {} cores, CUDA runtime {}",
        p.cores,
        if p.cuda { "found" } else { "not found" }
    );
    println!(
        "profile    {} -> suggested device={} (config: {})",
        p.name(),
        p.device(),
        cfg.runtime.device
    );
    for lang in sumi_translate::ROUTED.iter().copied().chain(["default"]) {
        let target = if lang == "default" {
            cfg.translate
                .route
                .default
                .clone()
                .unwrap_or_else(|| "local".into())
        } else {
            cfg.translate.target(lang)
        };
        let desc = match cfg.translate.profiles.get(&target) {
            None => "local catalogue model".to_string(),
            Some(p) => format!(
                "{} @ {}, key {}",
                p.model,
                p.base_url,
                match (p.key_source(), sumi::config::resolve_key(p)) {
                    (_, Ok(Some(_))) => "ok",
                    (sumi::config::KeySource::None, Ok(None)) => "none",
                    _ => "MISSING",
                }
            ),
        };
        println!("translate  {lang:<7} -> {target} ({desc})");
    }
    println!("root       {}", root.display());
    println!("models     {}", sumi::config::models_dir().display());
    let opts = PipelineOptions {
        lang: cfg.translate.source.clone(),
        ..Default::default()
    };
    for m in models::status(&opts) {
        println!(
            "model      {:<20} {:<8} ({})",
            m.model.id,
            ok(m.present),
            m.need.label()
        );
    }
    println!(
        "ort        {}",
        ok(sumi_runtime::runtime::ort_dll_path().is_some())
    );
    Ok(())
}
