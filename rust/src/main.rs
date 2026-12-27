//! `manga-rs` CLI — mirrors `python -m pipeline.cli`:
//!   manga-rs INPUT... [-o OUTDIR] [--backend local|openai] [--conf 0.30] [--no-uppercase]
//!            [--no-debug] [--device auto|cuda|cpu] [--min-ocr-conf 0.5] [--no-sfx]
//!            [--sfx-conf 0.25] [--no-layout-mask]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;

use manga_translate::pipeline::{PageInfo, Pipeline, PipelineOptions, default_out_dir};
use manga_translate::runtime::DevicePref;

#[derive(Parser, Debug)]
#[command(
    name = "manga-rs",
    version,
    about = "Local light manga translation pipeline (JP->EN)"
)]
struct Args {
    /// input page images
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// output directory
    #[arg(short = 'o', long = "out")]
    out: Option<PathBuf>,

    /// translation backend: local fume translator (default) or any OpenAI-compatible endpoint
    #[arg(long, default_value = "local", value_parser = ["local", "openai"])]
    backend: String,

    /// detector confidence threshold
    #[arg(long, default_value_t = 0.30)]
    conf: f32,

    /// keep translation casing instead of ALL CAPS comic style
    #[arg(long)]
    no_uppercase: bool,

    /// skip debug artifacts (detect/mask/clean plate)
    #[arg(long)]
    no_debug: bool,

    /// onnxruntime device: auto (CUDA if available), cuda, or cpu
    #[arg(long, default_value = "auto", value_parser = ["auto", "cuda", "cpu"])]
    device: String,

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
    let args = Args::parse();
    let pref: DevicePref = args.device.parse().expect("device validated by clap");
    let out_dir = args.out.unwrap_or_else(default_out_dir);
    let opts = PipelineOptions {
        debug: !args.no_debug,
        backend: args.backend.clone(),
        conf: args.conf,
        uppercase: !args.no_uppercase,
        min_ocr_conf: args.min_ocr_conf,
        sfx: !args.no_sfx,
        sfx_conf: args.sfx_conf,
        layout_mask: !args.no_layout_mask,
    };

    let t_load = Instant::now();
    let mut pipeline = Pipeline::new(&opts, pref)?;
    if std::env::var("MT_VERBOSE").is_ok() {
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
