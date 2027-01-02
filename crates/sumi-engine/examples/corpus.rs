//! Corpus runner: every page through the GPU queue (stream mode), outputs to --out, per-stage
//! median timings and peak VRAM (nvidia-smi polled every 100 ms, minus the idle baseline).
//!
//! cargo run --release -p sumi-engine --example corpus -- --out DIR \
//!     --layout-dir D --ocr-dir D --inpaint F --inpaint-fallback F --root CLI_ROOT PAGES...

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use sumi_engine::inpaint::{InpaintKind, InpaintMode};
use sumi_engine::runtime::RuntimeConfig;
use sumi_engine::{Engine, EngineConfig, Event, GpuQueue, MemCaps, PageOptions, TranslateConfig};

fn vram_used() -> Option<u64> {
    let o = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// (working set, private commit) of this process now, in MiB.
#[cfg(windows)]
fn ram_now_mib() -> (u64, u64) {
    let c = pmc();
    ((c.ws >> 20) as u64, (c.commit >> 20) as u64)
}

#[cfg(windows)]
#[repr(C)]
struct Pmc {
    cb: u32,
    faults: u32,
    peak_ws: usize,
    ws: usize,
    qp: [usize; 4],
    commit: usize,
    peak_commit: usize,
}

#[cfg(windows)]
fn pmc() -> Pmc {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(p: *mut core::ffi::c_void, c: *mut Pmc, cb: u32) -> i32;
    }
    let mut c = Pmc {
        cb: std::mem::size_of::<Pmc>() as u32,
        faults: 0,
        peak_ws: 0,
        ws: 0,
        qp: [0; 4],
        commit: 0,
        peak_commit: 0,
    };
    // SAFETY: c is a PROCESS_MEMORY_COUNTERS-sized struct with cb set.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    let _ = (c.faults, c.qp);
    c
}

/// (peak working set, peak commit) of this process in MiB.
#[cfg(windows)]
fn peak_ram_mib() -> (u64, u64) {
    let c = pmc();
    ((c.peak_ws >> 20) as u64, (c.peak_commit >> 20) as u64)
}

/// (VmRSS, VmRSS) in MiB now on Linux/Android.
#[cfg(not(windows))]
fn ram_now_mib() -> (u64, u64) {
    let kb = status_kb("VmRSS:");
    (kb / 1024, kb / 1024)
}

#[cfg(not(windows))]
fn status_kb(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .unwrap_or(0)
}

/// Per-stage memory peaks: the stage label is the last stage the page entered; a sampler
/// thread reads the process memory every 20 ms and keeps the max per label.
#[derive(Default)]
struct StagePeaks {
    label: std::sync::Mutex<&'static str>,
    peaks: std::sync::Mutex<BTreeMap<&'static str, (u64, u64)>>,
}

impl StagePeaks {
    fn set(&self, l: &'static str) {
        *self.label.lock().unwrap() = l;
    }
    fn sample(&self) {
        let (ws, commit) = ram_now_mib();
        let l = *self.label.lock().unwrap();
        let mut p = self.peaks.lock().unwrap();
        let e = p.entry(l).or_default();
        *e = (e.0.max(ws), e.1.max(commit));
    }
}

/// (VmHWM, VmHWM) in MiB on Linux/Android.
#[cfg(not(windows))]
fn peak_ram_mib() -> (u64, u64) {
    let kb = status_kb("VmHWM:");
    (kb / 1024, kb / 1024)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut out, mut layout, mut ocr, mut inpaint, mut fallback, mut root) =
        (None, None, None, None, None, None);
    let mut context = false;
    let (mut mode, mut kind, mut inpaint_mem) = (
        InpaintMode::Whole,
        InpaintKind::Ogkalu,
        MemCaps::default().inpaint,
    );
    let (mut warm, mut translate_mem, mut ahead) = (true, None, false);
    let (mut tier, mut cpu, mut threads) = (None, false, None::<usize>);
    // unset = the machine's default (RuntimeConfig::from_root: small CPUs differ)
    let (mut spin, mut serial_translate, mut translate_threads) = (None, None, 0usize);
    let mut pages: Vec<PathBuf> = Vec::new();
    while let Some(a) = args.next() {
        let mut val = || args.next().context("missing value");
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(val()?)),
            "--backend" => {
                if val()? != "local" {
                    bail!("the corpus runner translates locally only (--backend local)");
                }
            }
            "--layout-dir" => layout = Some(PathBuf::from(val()?)),
            "--ocr-dir" => ocr = Some(PathBuf::from(val()?)),
            "--inpaint" => inpaint = Some(PathBuf::from(val()?)),
            "--inpaint-fallback" => fallback = Some(PathBuf::from(val()?)),
            "--root" => root = Some(PathBuf::from(val()?)),
            "--context" => context = true,
            "--inpaint-mode" => {
                mode = match val()?.as_str() {
                    "windows" => InpaintMode::Windows,
                    "buckets" => InpaintMode::Buckets,
                    "whole" => InpaintMode::Whole,
                    "auto" => InpaintMode::Auto,
                    m => bail!("unknown --inpaint-mode {m}"),
                }
            }
            "--inpaint-kind" => {
                kind = match val()?.as_str() {
                    "ogkalu" => InpaintKind::Ogkalu,
                    "liiesl" => InpaintKind::Liiesl,
                    "nano" => InpaintKind::Nano,
                    k => bail!("unknown --inpaint-kind {k}"),
                }
            }
            "--inpaint-mem" => inpaint_mem = val()?.parse()?,
            "--no-warm" => warm = false,
            "--ahead" => ahead = true,
            "--tier" => tier = sumi_engine::Tier::parse(&val()?).map_err(anyhow::Error::msg)?,
            "--cpu" => cpu = true,
            "--threads" => threads = Some(val()?.parse()?),
            "--spin" => spin = Some(true),
            "--no-spin" => spin = Some(false),
            "--serial-translate" => serial_translate = Some(true),
            "--parallel-translate" => serial_translate = Some(false),
            "--translate-threads" => translate_threads = val()?.parse()?,
            "--translate-mem" => translate_mem = Some(val()?.parse()?),
            _ => pages.push(PathBuf::from(a)),
        }
    }
    let out = out.context("--out required")?;
    let root = root.context("--root (cli dir with runtime/ and assets/) required")?;
    let layout = layout.context("--layout-dir required")?;
    if pages.is_empty() {
        bail!("no pages");
    }
    if ahead && context {
        bail!("--ahead submits every page up front: no previous-page context");
    }
    std::fs::create_dir_all(&out)?;
    let hw = sumi_runtime::hardware::cpu();
    eprintln!(
        "cores={} perf_cores={} default_threads={} small_cpu={}",
        hw.cores,
        hw.perf_cores,
        RuntimeConfig::from_root(&root).threads,
        hw.small()
    );
    let cfg = EngineConfig {
        runtime: RuntimeConfig {
            translate_mem_mb: translate_mem
                .unwrap_or(RuntimeConfig::from_root(&root).translate_mem_mb),
            cuda: !cpu,
            threads: threads.unwrap_or(RuntimeConfig::from_root(&root).threads),
            // an explicit --threads pins every session, the heavy graphs included
            heavy_threads: threads.unwrap_or(0),
            intra_spin: spin.unwrap_or(RuntimeConfig::from_root(&root).intra_spin),
            serial_translate: serial_translate
                .unwrap_or(RuntimeConfig::from_root(&root).serial_translate),
            translate_threads,
            ..RuntimeConfig::from_root(&root)
        },
        gpu: !cpu,
        mem: MemCaps {
            inpaint: inpaint_mem,
            ..MemCaps::default()
        },
        layout_main: layout.join("koharu-layout-highres.onnx"),
        layout_head: layout.join("koharu-layout-highres-mask-head-fp16.onnx"),
        tier,
        models_dir: root.join("models"),
        overrides: Default::default(),
        ocr_dir: ocr.context("--ocr-dir required")?,
        inpaint: inpaint.context("--inpaint required")?,
        inpaint_kind: kind,
        inpaint_mode: mode,
        warm_up: warm,
        inpaint_fallback: fallback,
        dialogue_font: root.join("assets/fonts/anime_ace.ttf"),
        sfx_font: root.join("assets/fonts/Bangers-Regular.ttf"),
        translate: Some(TranslateConfig {
            lang: "ja".into(),
            settings: sumi_translate::TranslateSettings::local(root.join("models")),
        }),
    };

    let idle = vram_used().unwrap_or(0);
    let peak = Arc::new(AtomicU64::new(idle));
    let stop = Arc::new(AtomicBool::new(false));
    let poller = {
        let (peak, stop) = (peak.clone(), stop.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if let Some(v) = vram_used() {
                    peak.fetch_max(v, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        })
    };

    let stage_peaks = Arc::new(StagePeaks::default());
    stage_peaks.set("load");
    let sampler = {
        let (sp, stop) = (stage_peaks.clone(), stop.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                sp.sample();
                std::thread::sleep(Duration::from_millis(20));
            }
        })
    };

    let t_load = Instant::now();
    let devices = Arc::new(std::sync::Mutex::new(Vec::new()));
    let d2 = devices.clone();
    let queue = GpuQueue::start(32, move || {
        let e = Engine::load(&cfg)?;
        let mut d = e.devices.clone();
        d.push(("tier", format!("{} ({})", e.tier.as_str(), e.tier_reason)));
        for (stage, why) in &e.cuda_fallbacks {
            d.push(("cuda_fallback", format!("{stage}: {why}")));
        }
        *d2.lock().unwrap() = d;
        Ok(e)
    })?;
    let load_s = t_load.elapsed().as_secs_f64();
    stage_peaks.set("between");
    let after_load = peak.load(Ordering::Relaxed);
    eprintln!(
        "loaded in {load_s:.2}s devices={:?} vram idle={idle} MiB after-load={after_load} MiB",
        devices.lock().unwrap()
    );

    let mut stages: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut rows = Vec::new();
    let mut previous: Vec<String> = Vec::new();
    let mut failed = 0;
    let t_run = Instant::now();
    // --ahead: submit every page up front (throughput; pipelining overlaps pages)
    let mut pre_rx = Vec::new();
    if ahead {
        for p in &pages {
            let img = image::open(p)
                .with_context(|| format!("open {}", p.display()))?
                .to_rgb8();
            let t = Instant::now();
            let (_, rx) = queue
                .submit(img, PageOptions::default(), true)
                .map_err(|b| anyhow::anyhow!("busy: {b:?}"))?;
            pre_rx.push(Some((t, rx)));
        }
    }
    for (n, p) in pages.iter().enumerate() {
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("page")
            .to_string();
        let (t, rx) = match pre_rx.get_mut(n).and_then(Option::take) {
            Some(v) => v,
            None => {
                let img = image::open(p)
                    .with_context(|| format!("open {}", p.display()))?
                    .to_rgb8();
                let opts = PageOptions {
                    previous_source: if context {
                        previous.clone()
                    } else {
                        Vec::new()
                    },
                    ..Default::default()
                };
                let t = Instant::now();
                let (_, rx) = queue
                    .submit(img, opts, true)
                    .map_err(|b| anyhow::anyhow!("busy: {b:?}"))?;
                (t, rx)
            }
        };
        let (mut n_blocks_ev, mut n_patch) = (0, 0);
        for ev in rx {
            match ev {
                Event::Blocks(_) => n_blocks_ev += 1,
                Event::Patch(_) => n_patch += 1,
                Event::Stage(s) => stage_peaks.set(s.as_str()),
                Event::Failed { stage, message } => {
                    failed += 1;
                    eprintln!("[{stem}] FAILED at {stage:?}: {message}");
                    break;
                }
                Event::Done(r) => {
                    let wall = t.elapsed().as_secs_f64() * 1000.0;
                    r.image.save(out.join(format!("{stem}-translated.png")))?;
                    for (k, v) in &r.timings_ms {
                        stages.entry((*k).to_string()).or_default().push(*v);
                    }
                    let blocks = r.blocks.len();
                    let translated = r.blocks.iter().filter(|b| b.translation.is_some()).count();
                    eprintln!(
                        "[{stem}] {wall:.0} ms blocks={blocks} translated={translated} patches={n_patch} blocks_events={n_blocks_ev} inpaint={} {:?}",
                        r.inpaint_model, r.timings_ms
                    );
                    std::fs::write(
                        out.join(format!("{stem}.json")),
                        serde_json::to_string_pretty(
                            &serde_json::json!({ "blocks": r.blocks, "timings_ms": r.timings_ms }),
                        )?,
                    )?;
                    rows.push(serde_json::json!({ "page": stem, "wall_ms": wall, "timings_ms": r.timings_ms, "blocks": blocks, "translated": translated, "patches": n_patch, "inpaint": r.inpaint_model }));
                    previous = r.source_lines.clone();
                    stage_peaks.set("between");
                    break;
                }
            }
        }
    }
    let elapsed_s = t_run.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    let _ = poller.join();
    let _ = sampler.join();
    let stage_mib: BTreeMap<&str, serde_json::Value> = stage_peaks
        .peaks
        .lock()
        .unwrap()
        .iter()
        .map(|(k, (ws, c))| (*k, serde_json::json!({ "ws": ws, "commit": c })))
        .collect();
    let peak = peak.load(Ordering::Relaxed);
    let medians: BTreeMap<String, f64> = stages
        .into_iter()
        .map(|(k, v)| (k, (median(v) * 10.0).round() / 10.0))
        .collect();
    let (ram_ws, ram_commit) = peak_ram_mib();
    let summary = serde_json::json!({
        "pages": pages.len(), "failed": failed, "load_s": load_s,
        "peak_ws_mib": ram_ws, "peak_commit_mib": ram_commit, "devices": *devices.lock().unwrap(),
        "vram_idle_mib": idle, "vram_after_load_mib": after_load, "vram_peak_mib": peak, "vram_peak_delta_mib": peak.saturating_sub(idle),
        "stage_peak_mib": stage_mib, "median_ms": medians, "context": context, "ahead": ahead, "elapsed_s": elapsed_s, "rows": rows,
    });
    std::fs::write(
        out.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    println!(
        "{}",
        serde_json::json!({ "pages": pages.len(), "failed": failed, "load_s": load_s, "peak_ws_mib": ram_ws, "peak_commit_mib": ram_commit, "vram_idle_mib": idle, "vram_peak_mib": peak, "stage_peak_mib": summary["stage_peak_mib"], "median_ms": summary["median_ms"] })
    );
    if failed > 0 {
        std::process::exit(3);
    }
    Ok(())
}
