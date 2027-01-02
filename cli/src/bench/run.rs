//! `sumi bench run`: stage the suite's pages under their ids (file stems repeat across
//! chapters), check their sha256, run them through [`EngineHost::run_batch`] with the clean plate
//! and page metadata on, sample RAM/VRAM, and write pages.jsonl + run.json.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use sumi_runtime::runtime::DevicePref;

use super::suite::{self, Page, Suite};
use super::{BENCH_DIR, RunArgs, round2, write_json};
use crate::agent::{self, exit};
use crate::config;
use crate::engine::{BatchEvent, EngineHost, PageInfo, PipelineOptions, Timings};
use crate::models;

/// (memory.used MiB, utilization.gpu %) of the first GPU.
pub fn gpu_query() -> Option<(u64, u64)> {
    let o = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let s = String::from_utf8_lossy(&o.stdout);
    let line = s.lines().next()?;
    let mut it = line.split(',').map(|v| v.trim().parse::<u64>().ok());
    Some((it.next()??, it.next()??))
}

#[derive(Clone, Copy)]
struct Sample {
    t: f64,
    rss: Option<u64>,
    vram: Option<u64>,
}

/// Process RSS and GPU memory every 200 ms on its own thread.
struct Sampler {
    stop: Arc<AtomicBool>,
    data: Arc<Mutex<Vec<Sample>>>,
    handle: Option<JoinHandle<()>>,
}

impl Sampler {
    fn start(t0: Instant, gpu: bool) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let data = Arc::new(Mutex::new(Vec::new()));
        let (s2, d2) = (stop.clone(), data.clone());
        let handle = std::thread::Builder::new()
            .name("bench-sampler".into())
            .spawn(move || {
                while !s2.load(Ordering::Relaxed) {
                    let vram = if gpu { gpu_query().map(|g| g.0) } else { None };
                    let s = Sample {
                        t: t0.elapsed().as_secs_f64(),
                        rss: sumi_engine::sysmem::process_rss_mib(),
                        vram,
                    };
                    d2.lock().unwrap_or_else(|e| e.into_inner()).push(s);
                    std::thread::sleep(Duration::from_millis(200));
                }
            })
            .ok();
        Self { stop, data, handle }
    }

    /// Peak (RSS, VRAM) sampled in [from, to + one period] (the last sample may be late).
    fn peak(&self, from: f64, to: f64) -> (Option<u64>, Option<u64>) {
        let d = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let win = || d.iter().filter(|s| s.t >= from && s.t <= to + 0.25);
        (
            win().filter_map(|s| s.rss).max(),
            win().filter_map(|s| s.vram).max(),
        )
    }

    fn finish(mut self) -> (Option<u64>, Option<u64>) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.peak(0.0, f64::MAX / 2.0)
    }
}

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let o = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn options(a: &RunArgs) -> Result<(PipelineOptions, DevicePref)> {
    let cfg = config::get();
    let device = a.device.as_deref().unwrap_or(&cfg.runtime.device);
    let pref: DevicePref = device.parse().map_err(|_| {
        agent::usage(format!(
            "invalid device {device:?} (expected auto, cuda or cpu)"
        ))
    })?;
    let t = config::translate_cfg();
    let opts = PipelineOptions {
        // the bench always keeps the clean plate and the page metadata
        debug: true,
        meta: true,
        backend: a.backend.clone().unwrap_or_else(|| "config".into()),
        lang: a.lang.clone().unwrap_or_else(|| "auto".into()),
        uppercase: true,
        sfx: !a.no_sfx,
        tier: a.tier.clone().unwrap_or_else(|| cfg.models.preset.clone()),
        instructions: t.instructions,
        vision: t.vision,
    };
    Ok((opts, pref))
}

/// Resolved model ids per stage (the model part of the D27 identity).
fn model_ids(opts: &PipelineOptions) -> Value {
    let (cat, origin) = models::catalog();
    match models::resolved(&cat, opts) {
        Ok(r) => {
            let ids: Map<String, Value> = r
                .models
                .iter()
                .map(|(s, id)| (format!("{s:?}").to_lowercase(), Value::from(id.clone())))
                .collect();
            json!({ "preset": r.preset.as_str(), "catalog": origin, "models": ids })
        }
        Err(e) => json!({ "error": format!("{e:#}") }),
    }
}

/// Translator routes and profile models (never keys or key sources).
pub fn translators(opts: &PipelineOptions) -> Value {
    if opts.backend == "local" {
        return json!({ "backend": "local" });
    }
    let t = config::translate_cfg();
    let profiles: Map<String, Value> = t
        .profiles
        .iter()
        .map(|(n, p)| (n.clone(), json!({ "preset": p.preset, "model": p.model })))
        .collect();
    json!({ "backend": opts.backend, "route": t.route, "profiles": profiles })
}

fn timings_ms(t: &Timings) -> Map<String, Value> {
    let mut m = Map::new();
    for (k, v) in [
        ("detect", t.detect),
        ("ocr", t.ocr),
        ("translate", t.translate),
        ("inpaint", t.inpaint),
        ("letter", t.letter),
        ("sfx", t.sfx),
        ("post", t.post),
        ("total", t.total),
    ] {
        if let Some(s) = v {
            m.insert(k.into(), json!((s * 1000.0).round()));
        }
    }
    m
}

fn base(p: &Page) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("event".into(), json!("page"));
    m.insert("id".into(), json!(p.id));
    m.insert("lang".into(), json!(p.lang));
    m.insert("split".into(), json!(p.split));
    m.insert("tags".into(), json!(p.tags));
    m
}

fn page_record(
    p: &Page,
    input: &str,
    info: &PageInfo,
    secs: f64,
    mem: (Option<u64>, Option<u64>),
) -> Value {
    let mut m = base(p);
    let (mut translated, mut untranslated, mut fallback) = (0, 0, 0);
    for b in &info.blocks {
        if !b.translation.trim().is_empty() {
            translated += 1;
        } else if b.kind != "sfx" && !b.text.trim().is_empty() {
            untranslated += 1;
        }
        fallback += usize::from(b.sfx_fallback);
    }
    m.insert("ok".into(), json!(true));
    m.insert("input".into(), json!(input));
    m.insert("secs".into(), json!(round2(secs)));
    m.insert("size".into(), json!(info.size));
    m.insert(
        "timings_ms".into(),
        Value::Object(timings_ms(&info.timings_s)),
    );
    m.insert("blocks".into(), json!(info.blocks.len()));
    m.insert("translated".into(), json!(translated));
    m.insert("untranslated".into(), json!(untranslated));
    m.insert("sfx_fallback".into(), json!(fallback));
    m.insert("inpaint_model".into(), json!(info.inpaint_model));
    m.insert("patches".into(), json!(info.patches));
    m.insert("peak_rss_mib".into(), json!(mem.0));
    m.insert("peak_vram_mib".into(), json!(mem.1));
    Value::Object(m)
}

fn fail_record(p: &Page, code: &str, stage: Option<&str>, message: &str) -> Value {
    let mut m = base(p);
    m.insert("ok".into(), json!(false));
    m.insert(
        "error".into(),
        json!({ "code": code, "stage": stage, "message": message }),
    );
    Value::Object(m)
}

/// Copy a page to `in/<id>.<ext>` after checking its sha256.
fn stage_input(root: &Path, p: &Page, in_dir: &Path) -> Result<PathBuf> {
    let src = suite::resolve(root, &p.path);
    if !src.is_file() {
        bail!("missing {}", src.display());
    }
    let sha = sumi_runtime::models::sha256_file(&src)?;
    if !sha.eq_ignore_ascii_case(&p.sha256) {
        bail!(
            "{} sha256 {} differs from the manifest {}",
            src.display(),
            &sha[..12.min(sha.len())],
            &p.sha256[..12.min(p.sha256.len())]
        );
    }
    let ext = src.extension().and_then(|e| e.to_str()).unwrap_or("png");
    let dst = in_dir.join(format!("{}.{ext}", p.id));
    std::fs::copy(&src, &dst).with_context(|| format!("copying {}", src.display()))?;
    Ok(dst)
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn run(a: &RunArgs) -> Result<()> {
    let json = a.json;
    let root = a.root.clone().unwrap_or_else(|| PathBuf::from("."));
    let suite = Suite::load(&a.suite)
        .map_err(|e| agent::coded(exit::ERROR, "bad_suite", format!("{e:#}")))?;
    let pages = suite.select(&a.split, &a.tags, &a.ids, a.limit);
    if pages.is_empty() {
        return Err(agent::usage(
            "no suite page matches --split / --tags / --ids",
        ));
    }
    let (opts, pref) = options(a)?;
    let name = a
        .name
        .clone()
        .unwrap_or_else(|| format!("{}-{}", opts.tier, now()));
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    {
        return Err(agent::usage(format!(
            "run name {name:?}: use letters, digits, - _ ."
        )));
    }
    let dir = a
        .out
        .clone()
        .unwrap_or_else(|| Path::new(BENCH_DIR).join("runs").join(&name));
    if dir.join("run.json").exists() {
        return Err(agent::coded(
            exit::ERROR,
            "run_exists",
            format!("{} already holds a run; pick another --name", dir.display()),
        ));
    }
    let missing = models::missing_required(&opts);
    if !missing.is_empty() {
        return Err(agent::coded(
            exit::ERROR,
            "models_missing",
            format!(
                "models missing for tier {}: {} (sumi download-models --tier {})",
                opts.tier,
                missing.join(", "),
                opts.tier
            ),
        ));
    }
    // the GPU must be idle: another process would skew timings and memory
    let gpu = pref.as_str() != "cpu";
    let at_start = if gpu { gpu_query() } else { None };
    let busy = at_start.is_some_and(|(_, util)| util > 10);
    if busy && !a.allow_busy {
        return Err(agent::coded(
            exit::ERROR,
            "gpu_busy",
            format!(
                "the GPU is {}% busy before the run; stop the other job or pass --allow-busy (the run is then flagged)",
                at_start.map_or(0, |g| g.1)
            ),
        ));
    }

    let (in_dir, pages_dir) = (dir.join("in"), dir.join("pages"));
    std::fs::create_dir_all(&in_dir).with_context(|| format!("creating {}", in_dir.display()))?;
    std::fs::create_dir_all(&pages_dir)?;
    let mut records: HashMap<String, Value> = HashMap::new();
    let mut staged: Vec<(Page, PathBuf)> = Vec::new();
    for p in &pages {
        match stage_input(&root, p, &in_dir) {
            Ok(d) => staged.push((p.clone(), d)),
            Err(e) => {
                let r = fail_record(p, "input", None, &format!("{e:#}"));
                if json {
                    agent::emit(&r);
                } else {
                    eprintln!("{}: FAILED input: {e:#}", p.id);
                }
                records.insert(p.id.clone(), r);
            }
        }
    }

    let t0 = Instant::now();
    let sampler = Sampler::start(t0, gpu);
    let host = EngineHost::load(&opts, pref)?;
    let load_s = host.load_secs;
    if let Some(w) = host.cuda_fallback_warning() {
        tracing::warn!("{w}");
    }
    if json {
        agent::emit(&json!({
            "event": "start", "run": name, "dir": dir.display().to_string(),
            "pages": pages.len(), "staged": staged.len(), "load_s": round2(load_s),
            "devices": host.devices(), "tier": opts.tier,
        }));
    } else {
        println!(
            "bench {name}: {} pages, {}",
            staged.len(),
            host.device_summary()
        );
    }

    let inputs: Vec<PathBuf> = staged.iter().map(|s| s.1.clone()).collect();
    let cancel = AtomicBool::new(false);
    let mut start: HashMap<usize, f64> = HashMap::new();
    let mut stage: HashMap<usize, &'static str> = HashMap::new();
    let t_batch = Instant::now();
    let (ok, failed) = host.run_batch(&inputs, &pages_dir, &opts, &cancel, &mut |ev| match ev {
        BatchEvent::Start { index, .. } => {
            start.insert(index, t0.elapsed().as_secs_f64());
        }
        BatchEvent::Stage { index, stage: s } => {
            stage.insert(index, s);
        }
        BatchEvent::Done {
            index, info, secs, ..
        } => {
            let (p, path) = &staged[index];
            let from = start.get(&index).copied().unwrap_or(0.0);
            let mem = sampler.peak(from, t0.elapsed().as_secs_f64());
            let input = format!(
                "in/{}",
                path.file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or_default()
            );
            let r = page_record(p, &input, info, secs, mem);
            if json {
                agent::emit(&r);
            } else {
                println!(
                    "{:<34} {:>6.1}s  {:>3} blocks  {:>3} translated  {} untranslated",
                    p.id,
                    secs,
                    info.blocks.len(),
                    r["translated"],
                    r["untranslated"]
                );
            }
            records.insert(p.id.clone(), r);
        }
        BatchEvent::Failed { index, error, .. } => {
            let p = &staged[index].0;
            let r = fail_record(p, "page_failed", stage.get(&index).copied(), &error);
            if json {
                agent::emit(&r);
            } else {
                eprintln!("{}: FAILED: {error}", p.id);
            }
            records.insert(p.id.clone(), r);
        }
    });
    let secs = t_batch.elapsed().as_secs_f64();
    let (peak_rss, peak_vram) = sampler.finish();
    let failed = failed + (pages.len() - staged.len());

    // pages.jsonl in suite order
    let mut lines = String::new();
    let mut totals: Vec<f64> = Vec::new();
    for p in &pages {
        if let Some(r) = records.get(&p.id) {
            lines.push_str(&r.to_string());
            lines.push('\n');
            if let Some(t) = r["timings_ms"]["total"].as_f64() {
                totals.push(t);
            }
        }
    }
    std::fs::write(dir.join("pages.jsonl"), lines)?;

    let cfg_path = config::active_path();
    let cfg_sha = if cfg_path.is_file() {
        sumi_runtime::models::sha256_file(&cfg_path).ok()
    } else {
        None
    };
    let repo = std::env::current_dir().unwrap_or_default();
    let dirty =
        git(&repo, &["status", "--porcelain", "--untracked-files=no"]).map(|s| s.lines().count());
    let metrics = json!({
        "p50_total_ms": super::metrics::percentile(&totals, 50.0),
        "p90_total_ms": super::metrics::percentile(&totals, 90.0),
        "pages_per_s": (secs > 0.0).then(|| round2(ok as f64 / secs)),
        "peak_rss_mib": peak_rss,
        "peak_vram_mib": peak_vram,
        "vram_before_mib": at_start.map(|g| g.0),
    });
    let mut langs: BTreeMap<&str, usize> = BTreeMap::new();
    for p in &pages {
        *langs.entry(p.lang.as_str()).or_default() += 1;
    }
    let run_json = json!({
        "version": 1,
        "name": name,
        "created_unix": now(),
        "suite": {
            "path": suite.path.display().to_string(), "sha256": suite.sha256,
            "root": root.display().to_string(),
            "split": a.split, "tags": a.tags, "ids": a.ids, "limit": a.limit,
            "pages": pages.len(), "langs": langs,
        },
        "identity": {
            "sumi_version": env!("CARGO_PKG_VERSION"),
            "git": git(&repo, &["rev-parse", "HEAD"]),
            "git_dirty_files": dirty,
            "config": cfg_path.display().to_string(),
            "config_sha256": cfg_sha,
            "models": model_ids(&opts),
            "translators": translators(&opts),
            "devices": host.devices(),
            "device_pref": pref.as_str(),
            "cuda_fallback": host.cuda_fallback_warning(),
        },
        "options": opts,
        "host": {
            "os": std::env::consts::OS,
            "gpu_util_at_start": at_start.map(|g| g.1),
            "gpu_busy": busy,
        },
        "load_s": round2(load_s),
        "secs": round2(secs),
        "ok": ok,
        "failed": failed,
        "metrics": metrics,
    });
    write_json(&dir.join("run.json"), &run_json)?;
    if json {
        agent::emit(&json!({
            "done": true, "run": name, "dir": dir.display().to_string(),
            "pages": pages.len(), "ok": ok, "failed": failed, "secs": round2(secs),
            "metrics": metrics,
        }));
    } else {
        println!(
            "\n{ok} ok, {failed} failed in {secs:.1}s (load {load_s:.1}s) -> {}",
            dir.display()
        );
    }
    if failed > 0 {
        agent::mark_partial();
    }
    Ok(())
}
