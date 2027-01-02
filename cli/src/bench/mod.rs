//! `sumi bench`: run a corpus suite through the engine (public [`crate::engine::EngineHost`] API
//! only), score it (labels, negatives, lettering, residue, perf, optional pairwise LLM judge),
//! diff two runs per tag, and draw comparison sheets. Agent contract (D46): `--json` NDJSON
//! events, one JSON error object, the shared exit-code table (3 = pages failed or a gated metric
//! regressed).

pub mod diff;
pub mod draw;
pub mod judge;
pub mod label;
pub mod metrics;
pub mod run;
pub mod score;
pub mod sheet;
pub mod suite;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use serde_json::{Value, json};

use crate::agent::{self, EXIT_CODES, exit};

/// Bench folder (runs, labels, baseline), relative to the working directory.
pub const BENCH_DIR: &str = ".bench";

const LANGS: [&str; 8] = ["auto", "ja", "zh", "ko", "es", "fr", "pt", "ru"];
const TIERS: [&str; 6] = [
    "auto",
    "gpu-8g",
    "gpu-4g",
    "cpu-16g",
    "mobile-8g",
    "lite-4g",
];

#[derive(Subcommand, Debug)]
pub enum BenchCmd {
    /// run a suite through the engine: per-page stage timings, peak RAM/VRAM, outputs, run.json
    #[command(after_help = EXIT_CODES)]
    Run(RunArgs),
    /// objective metrics of a run (labels, negatives, lettering, residue, perf); --judge adds
    /// the position-swapped LLM judge against --vs
    #[command(after_help = EXIT_CODES)]
    Score(ScoreArgs),
    /// per-metric, per-tag deltas of two scored runs, regressions first (exit 3 when a gated
    /// metric regresses)
    #[command(after_help = EXIT_CODES)]
    Diff(DiffArgs),
    /// side-by-side JPEG sheets per page and stage, detection grids and index.html
    #[command(after_help = EXIT_CODES)]
    Sheet(SheetArgs),
    /// write draft labels (from a run) and the local HTML labeller for them
    #[command(after_help = EXIT_CODES)]
    Label(LabelArgs),
    /// the run every engine change is compared with (.bench/baseline)
    #[command(after_help = EXIT_CODES)]
    Baseline {
        #[command(subcommand)]
        action: BaselineCmd,
    },
}

#[derive(Subcommand, Debug)]
pub enum BaselineCmd {
    /// make RUN the baseline
    #[command(after_help = EXIT_CODES)]
    Set {
        run: String,
        #[arg(long)]
        json: bool,
    },
    /// print the baseline run
    #[command(after_help = EXIT_CODES)]
    Show {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args, Debug)]
pub struct RunArgs {
    /// suite manifest (corpus.toml: [[page]] id, path, sha256, lang, split, tags)
    #[arg(long)]
    pub suite: PathBuf,
    /// pages of one split (negative = pages that must come out untouched)
    #[arg(long, default_value = "all", value_parser = suite::SPLITS)]
    pub split: String,
    /// only pages carrying any of these tags (comma separated)
    #[arg(long, value_delimiter = ',')]
    pub tags: Vec<String>,
    /// only these page ids (comma separated)
    #[arg(long, value_delimiter = ',')]
    pub ids: Vec<String>,
    /// at most N pages (manifest order)
    #[arg(long)]
    pub limit: Option<usize>,
    /// run name (default: TIER-UNIXTIME)
    #[arg(long)]
    pub name: Option<String>,
    /// run folder (default: .bench/runs/NAME)
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// folder the manifest's relative page paths start from (default: the working directory)
    #[arg(long)]
    pub root: Option<PathBuf>,
    /// model preset (default: [models].preset from sumi.toml)
    #[arg(long, value_parser = TIERS)]
    pub tier: Option<String>,
    /// onnxruntime device (default: [runtime].device)
    #[arg(long, value_parser = ["auto", "cuda", "cpu"])]
    pub device: Option<String>,
    /// translator: config or local (default: config)
    #[arg(long, value_parser = ["config", "local"])]
    pub backend: Option<String>,
    /// source language (default: auto, each page's majority script)
    #[arg(long, value_parser = LANGS)]
    pub lang: Option<String>,
    /// disable SFX translation and lettering
    #[arg(long)]
    pub no_sfx: bool,
    /// run even when another process keeps the GPU busy (>10% utilisation); run.json flags it
    #[arg(long)]
    pub allow_busy: bool,
    /// NDJSON events on stdout: {"event":"page",...} per page, then {"done":true,...}
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct ScoreArgs {
    /// run name, run folder, or `baseline`
    pub run: String,
    /// labels folder (<id>.json per page; default .bench/labels)
    #[arg(long)]
    pub labels: Option<PathBuf>,
    /// also use labels not yet reviewed by a person (drafts pre-filled from a run)
    #[arg(long)]
    pub unreviewed: bool,
    /// second run: OCR agreement on matched boxes, and the judge's opponent
    #[arg(long)]
    pub vs: Option<String>,
    /// translator profile (sumi.toml [translate.profiles]) used as the pairwise judge (needs --vs)
    #[arg(long, requires = "vs")]
    pub judge: Option<String>,
    /// judge at most N pages (manifest order)
    #[arg(long)]
    pub judge_pages: Option<usize>,
    /// calibration set for the judge (default: the built-in set)
    #[arg(long)]
    pub calibration: Option<PathBuf>,
    /// allow a judge from the same model family as a run's translator
    #[arg(long)]
    pub allow_same_family: bool,
    /// seed of the judge's label and line-order randomisation
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct DiffArgs {
    /// the reference run (name, folder, or `baseline`)
    pub a: String,
    /// the run compared with it
    pub b: String,
    /// group deltas: tag (every tag, language and split) or none (overall only)
    #[arg(long, default_value = "tag", value_parser = ["tag", "none"])]
    pub by: String,
    /// also list unchanged metrics
    #[arg(long)]
    pub all: bool,
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct SheetArgs {
    /// runs, one column each (name, folder, or `baseline`)
    #[arg(required = true)]
    pub runs: Vec<String>,
    /// stages to draw (comma separated): boxes, masks, plate, final
    #[arg(long, value_delimiter = ',', default_value = "boxes,masks,plate,final", value_parser = ["boxes", "masks", "plate", "final"])]
    pub stage: Vec<String>,
    /// only pages carrying any of these tags
    #[arg(long, value_delimiter = ',')]
    pub tags: Vec<String>,
    /// only these page ids
    #[arg(long, value_delimiter = ',')]
    pub ids: Vec<String>,
    /// pages per row of the detection grid
    #[arg(long, default_value_t = 3)]
    pub grid: usize,
    /// labels folder: dashed label boxes and the zoom row (default .bench/labels)
    #[arg(long)]
    pub labels: Option<PathBuf>,
    /// output folder (default: <first run>/sheets, or .bench/sheets/A_vs_B for several runs)
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct LabelArgs {
    /// run whose outputs pre-fill the drafts
    pub run: String,
    /// pages to label (comma separated)
    #[arg(long, value_delimiter = ',')]
    pub ids: Vec<String>,
    /// pick the labelled subset: 2 pages per major tag + 2 negatives
    #[arg(long)]
    pub pick: bool,
    /// labels folder (default .bench/labels)
    #[arg(long)]
    pub labels: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
}

impl BenchCmd {
    /// The subcommand writes machine output (errors become a JSON error object).
    pub fn json(&self) -> bool {
        match self {
            BenchCmd::Run(a) => a.json,
            BenchCmd::Score(a) => a.json,
            BenchCmd::Diff(a) => a.json,
            BenchCmd::Sheet(a) => a.json,
            BenchCmd::Label(a) => a.json,
            BenchCmd::Baseline {
                action: BaselineCmd::Set { json, .. } | BaselineCmd::Show { json },
            } => *json,
        }
    }
}

pub fn dispatch(cmd: &BenchCmd) -> Result<()> {
    match cmd {
        BenchCmd::Run(a) => run::run(a),
        BenchCmd::Score(a) => score::run(a),
        BenchCmd::Diff(a) => diff::run(a),
        BenchCmd::Sheet(a) => sheet::run(a),
        BenchCmd::Label(a) => label::run(a),
        BenchCmd::Baseline { action } => baseline(action),
    }
}

fn baseline_file() -> PathBuf {
    Path::new(BENCH_DIR).join("baseline")
}

fn baseline(cmd: &BaselineCmd) -> Result<()> {
    match cmd {
        BaselineCmd::Set { run, json } => {
            let dir = run_dir(run)?;
            std::fs::create_dir_all(BENCH_DIR)?;
            std::fs::write(baseline_file(), format!("{}\n", dir.display()))?;
            if *json {
                agent::emit(&json!({ "ok": true, "baseline": dir.display().to_string() }));
            } else {
                println!("baseline -> {}", dir.display());
            }
        }
        BaselineCmd::Show { json } => {
            let dir = baseline_path()?;
            if *json {
                agent::emit(&json!({ "ok": true, "baseline": dir.display().to_string() }));
            } else {
                println!("{}", dir.display());
            }
        }
    }
    Ok(())
}

fn baseline_path() -> Result<PathBuf> {
    let text = std::fs::read_to_string(baseline_file()).map_err(|_| {
        agent::coded(
            exit::ERROR,
            "no_baseline",
            "no bench baseline yet: sumi bench baseline set RUN",
        )
    })?;
    Ok(PathBuf::from(text.trim()))
}

/// A run folder from a name (under .bench/runs), a path, or `baseline`.
pub fn run_dir(s: &str) -> Result<PathBuf> {
    let p = if s == "baseline" {
        baseline_path()?
    } else {
        PathBuf::from(s)
    };
    [p.clone(), Path::new(BENCH_DIR).join("runs").join(&p)]
        .into_iter()
        .find(|d| d.join("run.json").is_file())
        .ok_or_else(|| {
            agent::coded(
                exit::ERROR,
                "no_run",
                format!(
                    "no bench run {s:?} (a folder with run.json, a name under .bench/runs, or baseline)"
                ),
            )
        })
}

pub fn read_json(p: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", p.display()))
}

pub fn write_json(p: &Path, v: &Value) -> Result<()> {
    std::fs::write(p, serde_json::to_string_pretty(v)?)
        .with_context(|| format!("writing {}", p.display()))
}

/// The page records of a run (pages.jsonl, suite order).
pub fn read_pages(run: &Path) -> Result<Vec<Value>> {
    let p = run.join("pages.jsonl");
    let text = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).with_context(|| format!("parsing {}", p.display())))
        .collect()
}

/// Tags of a page record plus its lang:XX and split:XX groups.
pub fn groups(rec: &Value) -> Vec<String> {
    let mut g: Vec<String> = rec["tags"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|t| t.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    if let Some(l) = rec["lang"].as_str() {
        g.push(format!("lang:{l}"));
    }
    if let Some(s) = rec["split"].as_str() {
        g.push(format!("split:{s}"));
    }
    g
}

pub fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

pub fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}
