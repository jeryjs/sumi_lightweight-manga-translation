//! Self-contained benchmark over `samples/*.jpg`: every run builds a fresh `Pipeline`
//! (what a CLI process pays in model loading) and processes all sample pages.
//!
//! Usage: cargo run --release --example bench_pages -- [--runs 3] [--fast]
//!   --fast  disables SFX, glyph masks and debug artifacts (`--no-sfx --no-layout-mask --no-debug`)

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, bail};
use sumi::pipeline::{Pipeline, PipelineOptions};
use sumi::runtime::{DevicePref, project_root};

const STAGES: [&str; 7] = [
    "detect",
    "ocr",
    "translate",
    "mask_model",
    "sfx",
    "inpaint",
    "typeset",
];

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 0 {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    } else {
        v[n / 2]
    }
}

fn main() -> Result<()> {
    let mut runs = 3usize;
    let mut fast = false;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--runs" => runs = it.next().and_then(|v| v.parse().ok()).unwrap_or(3),
            "--fast" => fast = true,
            other => bail!("unknown argument {other:?} (expected --runs N or --fast)"),
        }
    }
    let root = project_root();
    let mut samples: Vec<PathBuf> = std::fs::read_dir(root.join("samples"))
        .map_err(|e| anyhow::anyhow!("reading samples/: {e}"))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("png"))
        })
        .collect();
    samples.sort();
    if samples.is_empty() {
        bail!(
            "no sample images found in {}",
            root.join("samples").display()
        );
    }

    let opts = PipelineOptions {
        debug: !fast,
        sfx: !fast,
        layout_mask: !fast,
        ..Default::default()
    };
    let out_dir = std::env::temp_dir().join("sumi-bench");

    let mut load_ms = Vec::new();
    let mut wall_ms = Vec::new();
    let mut page_ms = Vec::new();
    let mut stage_sums: Vec<Vec<f64>> = vec![Vec::new(); STAGES.len()];
    for r in 0..runs {
        let t_all = Instant::now();
        let t_load = Instant::now();
        let mut pipeline = Pipeline::new(&opts, DevicePref::Auto)?;
        let load = t_load.elapsed().as_secs_f64();
        let mut stage_run = [0.0f64; STAGES.len()];
        for p in &samples {
            let t = Instant::now();
            let info = pipeline.process_page(p, &out_dir, &opts)?;
            page_ms.push(t.elapsed().as_secs_f64());
            let tms = &info.timings_s;
            let vals = [
                tms.detect,
                tms.ocr,
                tms.translate,
                tms.mask_model,
                tms.sfx,
                tms.inpaint,
                tms.typeset,
            ];
            for (i, v) in vals.iter().enumerate() {
                stage_run[i] += v.unwrap_or(0.0);
            }
        }
        let wall = t_all.elapsed().as_secs_f64();
        println!("run {}: load {:.2}s  total {:.2}s", r + 1, load, wall);
        load_ms.push(load);
        wall_ms.push(wall);
        for i in 0..STAGES.len() {
            stage_sums[i].push(stage_run[i] / samples.len() as f64);
        }
    }
    println!(
        "\nmode: {}   runs: {runs}   samples: {} ({})",
        if fast {
            "fast (no sfx / no layout mask / no debug)"
        } else {
            "full (default flags)"
        },
        samples.len(),
        samples
            .iter()
            .filter_map(|p| p.file_stem().and_then(|s| s.to_str()))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("median model load: {:.2}s", median(&mut load_ms));
    println!("median process wall: {:.2}s", median(&mut wall_ms));
    println!("median page time: {:.2}s", median(&mut page_ms));
    let stage_parts: Vec<String> = STAGES
        .iter()
        .enumerate()
        .map(|(i, k)| format!("{k} {:.2}", median(&mut stage_sums[i])))
        .collect();
    println!(
        "median per-page stage times (s): {}",
        stage_parts.join("  ")
    );
    Ok(())
}
