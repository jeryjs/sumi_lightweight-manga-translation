//! `sumi` CLI:
//!   sumi [--config FILE] INPUT... [-o OUTDIR] [--backend local|openai] [--conf 0.30]
//!        [--no-uppercase] [--no-debug] [--device auto|cuda|cpu] [--min-ocr-conf 0.5]
//!        [--no-sfx] [--sfx-conf 0.25] [--no-layout-mask] [--verbose]
//!   sumi download-models [KEY...]
//!
//! Defaults for `--device` and `--backend` (and paths, GPU cap, translator endpoint) come from
//! `sumi.toml` at the project root; CLI flags override the config.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Result, anyhow};
use clap::{Args, Parser, Subcommand};

use sumi::config;
use sumi::models;
use sumi::pipeline::{PageInfo, Pipeline, PipelineOptions, default_out_dir};
use sumi::runtime::{DevicePref, project_root};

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
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    run: RunArgs,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Download the free ONNX model stack from Hugging Face into `models/`
    DownloadModels {
        /// only fetch these models: detector, ocr, inpaint, translate, moji-detect,
        /// baberu-ocr, koharu-layout (default: all)
        keys: Vec<String>,
    },
}

#[derive(Args, Debug)]
struct RunArgs {
    /// input page images (JPEG or PNG)
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// output directory
    #[arg(short = 'o', long = "out")]
    out: Option<PathBuf>,

    /// translation backend: local fume translator or any OpenAI-compatible endpoint
    /// (default: `[translate].backend` from sumi.toml, else local)
    #[arg(long, value_parser = ["local", "openai"])]
    backend: Option<String>,

    /// detector confidence threshold
    #[arg(long, default_value_t = 0.30)]
    conf: f32,

    /// keep translation casing instead of ALL CAPS comic style
    #[arg(long)]
    no_uppercase: bool,

    /// skip debug artifacts (detect/mask/clean plate)
    #[arg(long)]
    no_debug: bool,

    /// onnxruntime device: auto (CUDA where it helps), cuda, or cpu
    /// (default: `[runtime].device` from sumi.toml, else auto)
    #[arg(long, value_parser = ["auto", "cuda", "cpu"])]
    device: Option<String>,

    /// drop blocks whose mean OCR token probability is below this (default 0.5)
    #[arg(long, default_value_t = 0.5)]
    min_ocr_conf: f32,

    /// disable SFX (onomatopoeia) detection, translation and lettering
    #[arg(long)]
    no_sfx: bool,

    /// Moji SFX detector confidence threshold (default 0.25)
    #[arg(long, default_value_t = 0.25)]
    sfx_conf: f32,

    /// disable Koharu glyph masks (fall back to rectangle inpaint masks)
    #[arg(long)]
    no_layout_mask: bool,

    /// print model load time, unrounded stage timings and non-fatal errors
    #[arg(long, short = 'v')]
    verbose: bool,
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

fn run() -> Result<()> {
    let cli = Cli::parse();
    let cfg = config::init(cli.config.as_deref())?;
    if cli.run.verbose {
        config::set_verbose_override();
    }
    if let Some(cmd) = cli.command {
        match cmd {
            Command::DownloadModels { keys } => {
                let root = project_root();
                println!("models -> {}", root.join("models").display());
                return models::download_models(&root, &keys);
            }
        }
    }
    let args = cli.run;
    let device = args
        .device
        .clone()
        .unwrap_or_else(|| cfg.runtime.device.clone());
    let pref: DevicePref = device
        .parse()
        .map_err(|_| anyhow!("invalid device {device:?} (expected auto, cuda or cpu)"))?;
    let backend = args
        .backend
        .clone()
        .unwrap_or_else(|| cfg.translate.backend.clone());
    let out_dir = args.out.unwrap_or_else(default_out_dir);
    let opts = PipelineOptions {
        debug: !args.no_debug,
        backend,
        conf: args.conf,
        uppercase: !args.no_uppercase,
        min_ocr_conf: args.min_ocr_conf,
        sfx: !args.no_sfx,
        sfx_conf: args.sfx_conf,
        layout_mask: !args.no_layout_mask,
    };

    let t_load = Instant::now();
    let mut pipeline = Pipeline::new(&opts, pref)?;
    if config::verbose() {
        eprintln!("models loaded in {:.2}s", t_load.elapsed().as_secs_f64());
    }
    println!("{}", pipeline.device_summary(pref));

    for inp in &args.inputs {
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
