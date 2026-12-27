//! `sumi` CLI (bare `sumi` in a terminal opens the TUI):
//!   sumi [tui] [INPUT...]          interactive mouse TUI
//!   sumi config                    edit sumi.toml in a TUI
//!   sumi [--config FILE] [-v] INPUT... [-o OUTDIR] [PIPELINE FLAGS]
//!   sumi serve [--host 127.0.0.1] [--port 7878] [--threads 4] [PIPELINE FLAGS]
//!   sumi download-models [KEY...]
//!
//! PIPELINE FLAGS: --backend local|openai, --device auto|cuda|cpu, --conf 0.30,
//!   --min-ocr-conf 0.5, --sfx-conf 0.25, --no-sfx, --no-layout-mask, --no-uppercase, --debug, --meta
//!
//! Defaults for `--device` and `--backend` (and paths, GPU cap, translator endpoint) come from
//! `sumi.toml` at the project root; CLI flags override the config.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Result, anyhow};
use clap::{Args, Parser, Subcommand};

use sumi::config::{self, Config};
use sumi::models;
use sumi::pipeline::{PageInfo, Pipeline, PipelineOptions, default_out_dir};
use sumi::runtime::{DevicePref, project_root};
use sumi::server::{self, ServeOptions};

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

    /// print model load time, unrounded stage timings and non-fatal errors
    #[arg(long, short = 'v', global = true)]
    verbose: bool,

    /// TUI colour theme: system (terminal colours), ai, matcha, sakura, sumi
    /// (default: `[ui].theme` from sumi.toml, else system)
    #[arg(long, global = true, value_parser = ["system", "ai", "matcha", "sakura", "sumi"])]
    theme: Option<String>,

    #[command(subcommand)]
    command: Option<Command>,

    /// input page images or folders (searched recursively); none = open the TUI
    inputs: Vec<PathBuf>,

    /// output directory
    #[arg(short = 'o', long = "out")]
    out: Option<PathBuf>,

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
    /// Serve the pipeline over a local HTTP API (models load once)
    Serve(ServeArgs),
    /// Download the free ONNX model stack from Hugging Face into `models/`
    DownloadModels {
        /// only fetch these models: detector, ocr, inpaint, translate, moji-detect,
        /// baberu-ocr, koharu-layout (default: all)
        keys: Vec<String>,
    },
}

#[derive(Args, Debug)]
struct ServeArgs {
    /// address to bind (use 0.0.0.0 to expose on the network)
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// port to listen on
    #[arg(long, short = 'p', default_value_t = 7878)]
    port: u16,

    /// HTTP worker threads (pages still run one at a time)
    #[arg(long, default_value_t = 4)]
    threads: usize,

    #[command(flatten)]
    pipe: PipelineArgs,
}

/// Pipeline flags shared by the batch run and `serve`.
#[derive(Args, Debug)]
struct PipelineArgs {
    /// translation backend: local fume translator or any OpenAI-compatible endpoint
    /// (default: `[translate].backend` from sumi.toml, else local)
    #[arg(long, value_parser = ["local", "openai"])]
    backend: Option<String>,

    /// onnxruntime device: auto (CUDA where it helps), cuda, or cpu
    /// (default: `[runtime].device` from sumi.toml, else auto)
    #[arg(long, value_parser = ["auto", "cuda", "cpu"])]
    device: Option<String>,

    /// detector confidence threshold
    #[arg(long, default_value_t = 0.30)]
    conf: f32,

    /// drop blocks whose mean OCR token probability is below this
    #[arg(long, default_value_t = 0.5)]
    min_ocr_conf: f32,

    /// Moji SFX detector confidence threshold
    #[arg(long, default_value_t = 0.25)]
    sfx_conf: f32,

    /// disable SFX (onomatopoeia) detection, translation and lettering
    #[arg(long)]
    no_sfx: bool,

    /// disable Koharu glyph masks (fall back to rectangle inpaint masks)
    #[arg(long)]
    no_layout_mask: bool,

    /// keep translation casing instead of ALL CAPS comic style
    #[arg(long)]
    no_uppercase: bool,

    /// also write debug images: detector boxes, inpaint mask, clean plate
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
            backend: self
                .backend
                .clone()
                .unwrap_or_else(|| cfg.translate.backend.clone()),
            conf: self.conf,
            uppercase: !self.no_uppercase,
            min_ocr_conf: self.min_ocr_conf,
            sfx: !self.no_sfx,
            sfx_conf: self.sfx_conf,
            layout_mask: !self.no_layout_mask,
        };
        Ok((opts, pref))
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn load(opts: &PipelineOptions, pref: DevicePref) -> Result<Pipeline> {
    let t = Instant::now();
    let pipeline = Pipeline::new(opts, pref)?;
    if config::verbose() {
        eprintln!("models loaded in {:.2}s", t.elapsed().as_secs_f64());
    }
    Ok(pipeline)
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let cfg = config::init(cli.config.as_deref())?;
    if cli.verbose {
        config::set_verbose_override();
    }
    tui::set_theme(cli.theme.as_deref().unwrap_or(&cfg.ui.theme));
    match cli.command {
        Some(Command::DownloadModels { keys }) => {
            let root = project_root();
            println!("models -> {}", root.join("models").display());
            return models::download_models(&root, &keys);
        }
        Some(Command::Serve(s)) => {
            let (opts, pref) = s.pipe.resolve(cfg)?;
            let pipeline = load(&opts, pref)?;
            let so = ServeOptions {
                host: s.host,
                port: s.port,
                threads: s.threads,
            };
            return server::serve(pipeline, opts, pref, &so);
        }
        Some(Command::Tui { inputs, out, pipe }) => {
            let (opts, pref) = pipe.resolve(cfg)?;
            return tui::run(cfg, opts, pref, out, inputs);
        }
        Some(Command::Config) => {
            return tui::config_editor::run(
                &config::config_path(cli.config.as_deref()),
                cfg.clone(),
            );
        }
        None => {}
    }

    if cli.inputs.is_empty() {
        if tui::interactive() {
            let (opts, pref) = cli.pipe.resolve(cfg)?;
            return tui::run(cfg, opts, pref, cli.out, Vec::new());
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
    let mut pipeline = load(&opts, pref)?;
    println!("{}", pipeline.device_summary(pref));

    for inp in &inputs {
        let t0 = Instant::now();
        let info: PageInfo = pipeline.process_page(inp, &out_dir, &opts)?;
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "\n=== {} -> {}  ({dt:.1}s, {}x{})",
            inp.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
            info.output,
            info.size[0],
            info.size[1]
        );
        println!("   timings: {}", serde_json::to_string(&info.timings_s)?);
        for (i, b) in info.blocks.iter().enumerate() {
            if !b.text.is_empty() {
                println!(
                    "   #{i:<2} [{:6}] {:?} -> {:?}",
                    b.kind, b.text, b.translation
                );
            } else {
                println!("   #{i:<2} [{:6}] (skipped: no japanese text)", b.kind);
            }
        }
    }
    println!("\nJSON: {}", out_dir.display());
    Ok(())
}
