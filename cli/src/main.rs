//! `sumi` CLI (bare `sumi` in a terminal opens the TUI):
//!   sumi [tui] [INPUT...]                 interactive mouse TUI (needs a terminal)
//!   sumi config [get|set|unset|validate|paths|set-secret]   settings (bare: TUI editor)
//!   sumi [--config FILE] [-q|-v|-vv] INPUT... [-o OUTDIR] [--json] [PIPELINE FLAGS]
//!   sumi serve [SERVER FLAGS]             API v1 server (sumi-server library; `sumi help serve`)
//!   sumi doctor [--json] [--tier T]
//!   sumi download-models [ID...|--all] [--tier T] [--dry-run] [--json]
//!   sumi models status [--json] [--tier T]
//!   sumi bench run|score|diff|sheet|label|baseline   corpus benchmark (`sumi help bench`)
//!
//! PIPELINE FLAGS: --backend config|local, --lang auto|ja|zh, --device auto|cuda|cpu, --tier,
//!   --no-sfx, --no-uppercase, --debug, --meta
//!
//! Defaults for `--device` and `--backend` (and paths, GPU cap, translator endpoint) come from
//! `sumi.toml` at the project root; CLI flags override the config. Exit codes and the JSON error
//! object are shared by every command (`sumi::agent`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Result, anyhow};
use clap::{ArgGroup, Args, Parser, Subcommand};

use sumi::agent::{self, EXIT_CODES, config_cmd, doctor, exit, models_cmd, usage};
use sumi::bench::BenchCmd;
use sumi::config::{self, Config};
use sumi::engine::{BatchEvent, EngineHost, PageInfo, PipelineOptions, default_out_dir};
use sumi::models;
use sumi_log::Verbosity;
use sumi_runtime::runtime::DevicePref;

mod tui;

const TOP_HELP: &str = concat!(
    "Examples:
  sumi --json pages/ -o out        translate a folder, one JSON object per page (NDJSON)
  sumi doctor --json               hardware, tier, translators, models, paths
  sumi download-models --json      fetch the models the settings need
  sumi config set models.preset gpu-4g
  sumi serve --host 127.0.0.1      API server (first stdout line: LISTENING <url>)

With --json every error is one object on stdout: {\"ok\":false,\"error\":{\"code\",\"message\"}}.

",
    // keep in sync with sumi_server::launch::EXIT_CODES (asserted in tests)
    "Exit codes:
  0    success
  1    error: config, runtime, models, I/O (stderr; a JSON error object on stdout with --json)
  2    bad arguments, or an interactive command (tui, config) without a terminal
  3    partly failed: some pages (batch) or models (download-models) failed
  130  forced stop (a second Ctrl-C / SIGTERM)
"
);

#[derive(Parser, Debug)]
#[command(
    name = "sumi",
    version,
    about = "Local light manga translation pipeline (JP->EN): detect, OCR, translate, inpaint, letter (incl. SFX)",
    subcommand_negates_reqs = true,
    after_help = TOP_HELP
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

    /// machine-readable output: one JSON object per page on stdout (NDJSON), then a summary;
    /// logs on stderr; errors as {"ok":false,"error":{...}}
    #[arg(long)]
    json: bool,

    #[command(flatten)]
    pipe: PipelineArgs,
}

const TIERS: [&str; 7] = [
    "auto",
    "gpu-8g",
    "gpu-4g",
    "cpu-16g",
    "mobile-8g",
    "lite-4g",
    "manual",
];

#[derive(Subcommand, Debug)]
enum Command {
    /// Interactive mouse TUI (default when `sumi` runs without inputs in a terminal)
    #[command(after_help = EXIT_CODES)]
    Tui {
        /// pre-load these pages / folders
        inputs: Vec<PathBuf>,
        /// output directory
        #[arg(short = 'o', long = "out")]
        out: Option<PathBuf>,
        #[command(flatten)]
        pipe: PipelineArgs,
    },
    /// Read or change sumi.toml (no subcommand: edit it in a TUI)
    #[command(after_help = EXIT_CODES)]
    Config {
        #[command(subcommand)]
        action: Option<ConfigCmd>,
    },
    /// Show detected hardware, the tier and models the settings resolve to, translators, paths
    #[command(after_help = EXIT_CODES)]
    Doctor {
        /// one JSON object on stdout
        #[arg(long)]
        json: bool,
        /// judge the models for this preset (default: `[models].preset`)
        #[arg(long, value_parser = TIERS)]
        tier: Option<String>,
    },
    /// Run the Sumi API v1 server (bearer token; flags: `sumi serve --help`)
    #[command(disable_help_flag = true, override_help = sumi_server::launch::USAGE)]
    Serve {
        /// server flags, parsed by the sumi-server library
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Download models from the catalogue into `models/` (sha256-verified, present files skipped)
    #[command(after_help = EXIT_CODES)]
    DownloadModels {
        /// only fetch these catalogue ids, or `onnxruntime` (default: every model the settings
        /// need and miss, plus ONNX Runtime when it is not found)
        #[arg(conflicts_with = "all")]
        keys: Vec<String>,
        /// every downloadable catalogue model that is not installed
        #[arg(long)]
        all: bool,
        /// pick the models of this preset (default: `[models].preset`)
        #[arg(long, visible_alias = "preset", value_parser = TIERS)]
        tier: Option<String>,
        /// show what would be fetched, download nothing
        #[arg(long)]
        dry_run: bool,
        /// NDJSON events on stdout (plan, start, file, progress, done, failed, skipped) and a
        /// final summary object
        #[arg(long)]
        json: bool,
    },
    /// Model catalogue state
    #[command(after_help = EXIT_CODES)]
    Models {
        #[command(subcommand)]
        action: ModelsCmd,
    },
    /// Corpus benchmark: run a suite, score it, diff two runs, draw comparison sheets, label pages
    #[command(after_help = EXIT_CODES)]
    Bench {
        #[command(subcommand)]
        action: BenchCmd,
    },
}

#[derive(Subcommand, Debug)]
enum ModelsCmd {
    /// Every catalogue model: stage, installed, needed by the settings and why, size
    #[command(after_help = EXIT_CODES)]
    Status {
        #[arg(long)]
        json: bool,
        /// judge the models for this preset (default: `[models].preset`)
        #[arg(long, value_parser = TIERS)]
        tier: Option<String>,
    },
}

#[derive(Subcommand, Debug)]
enum ConfigCmd {
    /// Print the effective settings or one KEY (dotted, e.g. models.preset); secrets hidden
    #[command(after_help = EXIT_CODES)]
    Get {
        key: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Set KEY to VALUE (TOML literal: 5031, true, "text"; other text is a string); checked
    /// against the schema, comments kept, written atomically
    #[command(after_help = EXIT_CODES)]
    Set {
        key: String,
        value: String,
        /// always store VALUE as a string
        #[arg(long)]
        string: bool,
        #[arg(long)]
        json: bool,
    },
    /// Remove KEY (or a table) so its default applies
    #[command(after_help = EXIT_CODES)]
    Unset {
        key: String,
        #[arg(long)]
        json: bool,
    },
    /// Check that the config file parses and passes the schema checks
    #[command(after_help = EXIT_CODES)]
    Validate {
        #[arg(long)]
        json: bool,
    },
    /// Config file, root, models, logs, ONNX Runtime and output paths
    #[command(after_help = EXIT_CODES)]
    Paths {
        #[arg(long)]
        json: bool,
    },
    /// Set where a translator profile's API key comes from: the OS keyring (value read from
    /// stdin, never echoed) or an environment variable name
    #[command(after_help = EXIT_CODES, group(ArgGroup::new("source").required(true).args(["keyring", "env"])))]
    SetSecret {
        profile: String,
        /// store the key (one line on stdin) in the OS keyring
        #[arg(long)]
        keyring: bool,
        /// read the key from this environment variable at run time
        #[arg(long, value_name = "VAR")]
        env: Option<String>,
        #[arg(long)]
        json: bool,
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
    /// zh (Chinese manhua), ko (Korean manhwa), es, fr, pt or ru (default: `[translate].source`
    /// from sumi.toml, else auto)
    #[arg(long, value_parser = ["auto", "ja", "zh", "ko", "es", "fr", "pt", "ru"])]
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

    /// Batch-only flags other than --tier that were given.
    fn batch_flags(&self) -> Vec<&'static str> {
        [
            ("--backend", self.backend.is_some()),
            ("--lang", self.lang.is_some()),
            ("--device", self.device.is_some()),
            ("--no-sfx", self.no_sfx),
            ("--no-uppercase", self.no_uppercase),
            ("--debug", self.debug),
            ("--meta", self.meta),
        ]
        .into_iter()
        .filter_map(|(n, on)| on.then_some(n))
        .collect()
    }
}

fn main() -> ExitCode {
    // one version users see: this executable's (banner, /v1/info server)
    sumi_server::set_product("sumi", env!("CARGO_PKG_VERSION"));
    sumi::config::install_runtime_settings();
    match run() {
        Ok(()) if agent::partial() => ExitCode::from(exit::PARTIAL),
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            let (code, name) = agent::classify(&e);
            let msg = format!("{e:#}");
            if agent::json_mode() {
                agent::emit(&agent::error_json(name, &msg));
            }
            eprintln!("error: {msg}");
            ExitCode::from(code)
        }
    }
}

/// Parse the command line; clap's own errors keep exit 2 and become a JSON error object when
/// `--json` was given.
fn parse() -> Result<Cli> {
    match Cli::try_parse() {
        Ok(c) => Ok(c),
        Err(e) => {
            use clap::error::ErrorKind;
            if matches!(
                e.kind(),
                ErrorKind::DisplayHelp
                    | ErrorKind::DisplayVersion
                    | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
            ) {
                let _ = e.print();
                std::process::exit(if e.use_stderr() { 2 } else { 0 });
            }
            if std::env::args().any(|a| a == "--json") {
                agent::set_json_mode(true);
            }
            let text = e.render().to_string();
            let msg = text
                .trim()
                .strip_prefix("error: ")
                .unwrap_or(text.trim())
                .to_string();
            Err(usage(msg))
        }
    }
}

/// Top-level `--json` / `--tier` given before a subcommand: passed on where the subcommand uses
/// them, refused where it would ignore them (no silent no-ops).
fn check_top_level(cli: &Cli) -> Result<()> {
    let Some(cmd) = &cli.command else {
        return Ok(());
    };
    let name = match cmd {
        Command::Tui { .. } => "tui",
        Command::Config { action: None } => "config",
        Command::Config { .. } => "config <action>",
        Command::Doctor { .. } => "doctor",
        Command::Serve { .. } => "serve",
        Command::DownloadModels { .. } => "download-models",
        Command::Models { .. } => "models",
        Command::Bench { .. } => "bench",
    };
    if !cli.inputs.is_empty() || cli.out.is_some() {
        return Err(usage(format!(
            "INPUT and -o belong to a batch run (sumi [FLAGS] INPUT...), not to sumi {name}"
        )));
    }
    let flags = cli.pipe.batch_flags();
    if !flags.is_empty() {
        let hint = match cmd {
            Command::Tui { .. } => format!("put them after `tui`: sumi tui {}", flags.join(" ")),
            Command::Serve { .. } => "sumi serve has its own flags: sumi help serve".into(),
            _ => "they apply to batch runs only".into(),
        };
        return Err(usage(format!(
            "{} not used by sumi {name}; {hint}",
            flags.join(", ")
        )));
    }
    let takes_json = matches!(
        cmd,
        Command::Doctor { .. }
            | Command::DownloadModels { .. }
            | Command::Models { .. }
            | Command::Config { action: Some(_) }
    );
    if cli.json && !takes_json {
        return Err(usage(match cmd {
            Command::Serve { .. } => {
                "sumi serve has no --json; use sumi serve --log-format json".to_string()
            }
            Command::Bench { .. } => {
                "put --json after the bench action: sumi bench run --json ...".to_string()
            }
            _ => format!("--json is not available for sumi {name} (interactive)"),
        }));
    }
    let takes_tier = matches!(
        cmd,
        Command::Doctor { .. } | Command::DownloadModels { .. } | Command::Models { .. }
    );
    if cli.pipe.tier.is_some() && !takes_tier {
        return Err(usage(match cmd {
            Command::Serve { .. } => "put --tier after serve: sumi serve --tier TIER".to_string(),
            Command::Tui { .. } => "put --tier after tui: sumi tui --tier TIER".to_string(),
            Command::Bench { .. } => {
                "put --tier after the bench action: sumi bench run --tier TIER".to_string()
            }
            _ => format!("--tier is not used by sumi {name}"),
        }));
    }
    Ok(())
}

fn load(opts: &PipelineOptions, pref: DevicePref) -> Result<EngineHost> {
    anyhow::ensure!(
        sumi_runtime::runtime::ort_dll_path().is_some(),
        "ONNX Runtime not found: {} (or run: sumi download-models onnxruntime)",
        sumi_runtime::runtime::ort_missing_hint()
    );
    let miss = models::missing_required(opts);
    anyhow::ensure!(
        miss.is_empty(),
        "missing models: {} (in {}). Run: sumi download-models  (or open sumi and press m)",
        miss.join(", "),
        sumi::config::models_dir().display()
    );
    if let Some(g) = models::translator_gap(opts) {
        anyhow::bail!("{g}");
    }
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

/// Does the command write machine output with `--json`?
fn wants_json(cli: &Cli) -> bool {
    cli.json
        || match &cli.command {
            Some(Command::Doctor { json, .. })
            | Some(Command::DownloadModels { json, .. })
            | Some(Command::Models {
                action: ModelsCmd::Status { json, .. },
            }) => *json,
            Some(Command::Config { action: Some(a) }) => match a {
                ConfigCmd::Get { json, .. }
                | ConfigCmd::Set { json, .. }
                | ConfigCmd::Unset { json, .. }
                | ConfigCmd::Validate { json }
                | ConfigCmd::Paths { json }
                | ConfigCmd::SetSecret { json, .. } => *json,
            },
            Some(Command::Bench { action }) => action.json(),
            _ => false,
        }
}

fn run() -> Result<()> {
    let cli = parse()?;
    agent::set_json_mode(wants_json(&cli));
    check_top_level(&cli)?;
    // the interactive screens need a terminal: refuse before anything takes the console
    match &cli.command {
        Some(Command::Tui { .. }) => agent::require_terminal("sumi tui")?,
        Some(Command::Config { action: None }) => agent::require_terminal("sumi config")?,
        _ => {}
    }
    // `sumi config <action>` must work on a broken file (validate reports it, set can fix it)
    let config_action = matches!(&cli.command, Some(Command::Config { action: Some(_) }));
    let fallback;
    let cfg: &Config = match config::init(cli.config.as_deref()) {
        Ok(c) => c,
        Err(_) if config_action => {
            fallback = Config::default();
            &fallback
        }
        Err(e) => {
            return Err(agent::coded(
                exit::ERROR,
                "invalid_config",
                format!("{e:#}"),
            ));
        }
    };
    // the TUI owns the terminal: logs go to the ring and the file only
    let tui = match &cli.command {
        Some(Command::Tui { .. } | Command::Config { action: None }) => true,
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
    let top_tier = cli.pipe.tier.clone();
    match cli.command {
        Some(Command::DownloadModels {
            keys,
            all,
            tier,
            dry_run,
            json,
        }) => {
            let (opts, from) = doctor::options(cfg, tier.or(top_tier).as_deref());
            let pick = if all {
                models_cmd::Pick::All
            } else if keys.is_empty() {
                models_cmd::Pick::Needed
            } else {
                models_cmd::Pick::Ids(keys)
            };
            return models_cmd::download(&opts, from, pick, dry_run, json || cli.json);
        }
        Some(Command::Models {
            action: ModelsCmd::Status { json, tier },
        }) => {
            let (opts, from) = doctor::options(cfg, tier.or(top_tier).as_deref());
            return models_cmd::status(&opts, from, json || cli.json);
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
        Some(Command::Doctor { json, tier }) => {
            return doctor::run(cfg, tier.or(top_tier).as_deref(), json || cli.json);
        }
        Some(Command::Config { action: None }) => {
            return tui::run_config(&config::config_path(cli.config.as_deref()));
        }
        Some(Command::Config { action: Some(a) }) => {
            let path = config_cmd::target(cli.config.as_deref());
            let j = cli.json;
            return match a {
                ConfigCmd::Get { key, json } => config_cmd::get(&path, key.as_deref(), json || j),
                ConfigCmd::Set {
                    key,
                    value,
                    string,
                    json,
                } => config_cmd::set(&path, &key, &value, string, json || j),
                ConfigCmd::Unset { key, json } => config_cmd::unset(&path, &key, json || j),
                ConfigCmd::Validate { json } => config_cmd::validate(&path, json || j),
                ConfigCmd::Paths { json } => config_cmd::paths(&path, json || j),
                ConfigCmd::SetSecret {
                    profile,
                    keyring,
                    env,
                    json,
                } => {
                    let target = match env {
                        Some(v) if !keyring => config_cmd::SecretTarget::Env(v),
                        _ => config_cmd::SecretTarget::Keyring,
                    };
                    config_cmd::set_secret(&path, &profile, target, json || j)
                }
            };
        }
        Some(Command::Bench { action }) => return sumi::bench::dispatch(&action),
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
        if cli.json {
            return Err(usage(
                "no INPUT given: sumi --json INPUT... (page images or folders)",
            ));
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
    // last stage each page reached: a failure names it
    let mut stage: HashMap<usize, &'static str> = HashMap::new();
    let (ok, failed) = host.run_batch(&inputs, &out_dir, &opts, &cancel, &mut |ev| match ev {
        BatchEvent::Start { .. } => {}
        BatchEvent::Stage { index, stage: s } => {
            stage.insert(index, s);
        }
        BatchEvent::Done {
            path, info, secs, ..
        } => {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            if json {
                agent::emit(
                    &serde_json::json!({ "ok": true, "secs": (secs * 100.0).round() / 100.0, "page": info }),
                );
            } else if let Err(e) = print_page(name, info, secs) {
                tracing::error!(page = name, error = %format!("{e:#}"), "page report failed");
            }
        }
        BatchEvent::Failed {
            index, path, error, ..
        } => {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            if json {
                agent::emit(&serde_json::json!({
                    "ok": false,
                    "input": path.display().to_string(),
                    "error": {
                        "code": "page_failed",
                        "stage": stage.get(&index).copied(),
                        "message": error,
                    }
                }));
            } else {
                eprintln!("\n=== {name}: FAILED: {error}");
            }
        }
    });
    let secs = t_all.elapsed().as_secs_f64();
    if json {
        agent::emit(
            &serde_json::json!({ "done": true, "ok": ok, "failed": failed, "secs": (secs * 100.0).round() / 100.0, "out_dir": out_dir.display().to_string() }),
        );
    } else {
        println!(
            "\n{ok} ok, {failed} failed in {secs:.1}s -> {}",
            out_dir.display()
        );
    }
    if failed > 0 {
        agent::mark_partial();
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

#[cfg(test)]
mod tests {
    #[test]
    fn help_footer_matches_the_exit_code_table() {
        assert!(super::TOP_HELP.ends_with(super::EXIT_CODES));
    }
}
