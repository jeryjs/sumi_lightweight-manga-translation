//! `sumi doctor [--json] [--tier T]`: hardware, the tier and models the settings resolve to,
//! translators (key state, never the key), paths and the runtime. Honours `[models] preset` and
//! `--tier` (the model needs follow the tier that would actually load).

use anyhow::Result;
use serde_json::{Value, json};

use crate::config::{self, Config, KeySource};
use crate::engine::PipelineOptions;
use crate::models::{self, Need};

/// Options doctor and download-models judge the models by: `--tier` > `[models] preset`, the
/// configured source language.
/// Also says where the tier came from (`--tier` or `[models] preset`) for the reason text.
pub fn options(cfg: &Config, tier: Option<&str>) -> (PipelineOptions, &'static str) {
    let from = if tier.is_some() {
        "--tier"
    } else {
        "[models] preset"
    };
    let opts = PipelineOptions {
        lang: cfg.translate.source.clone(),
        tier: tier.map_or_else(|| cfg.models.preset.clone(), str::to_string),
        ..Default::default()
    };
    (opts, from)
}

/// The tier the settings load and why: a fixed preset names its source, auto gives the pick's
/// reason.
pub fn effective(opts: &PipelineOptions, from: &str) -> (sumi_engine::Tier, String) {
    let (tier, why) = models::preset(opts);
    match models::preset_tier(&opts.tier) {
        Ok(Some(_)) => (tier, format!("set by {from}")),
        _ => (tier, why),
    }
}

/// Key state of a translator profile: ok | none | missing | error (never the key).
fn key_state(p: &config::Profile) -> (&'static str, &'static str) {
    let source = match p.key_source() {
        KeySource::Keyring(_) => "keyring",
        KeySource::Env(_) => "env",
        KeySource::Plain(_) => "file",
        KeySource::None => "none",
    };
    let state = match (p.key_source(), config::resolve_key(p)) {
        (_, Ok(Some(_))) => "ok",
        (KeySource::None, Ok(None)) => "none",
        (_, Ok(None)) | (_, Err(_)) => "missing",
    };
    (source, state)
}

fn translators(cfg: &Config) -> Vec<(String, String, Value, String)> {
    sumi_translate::ROUTED
        .iter()
        .copied()
        .chain(["default"])
        .map(|lang| {
            let target = if lang == "default" {
                cfg.translate
                    .route
                    .default
                    .clone()
                    .unwrap_or_else(|| "local".into())
            } else {
                cfg.translate.target(lang)
            };
            let (v, desc) = match cfg.translate.profiles.get(&target) {
                None => (
                    json!({"lang": lang, "route": target, "kind": "local"}),
                    "local catalogue model".to_string(),
                ),
                Some(p) => {
                    let (source, state) = key_state(p);
                    (
                        json!({"lang": lang, "route": target, "kind": "endpoint",
                               "preset": p.preset, "base_url": p.base_url, "model": p.model,
                               "key_source": source, "key_state": state}),
                        format!(
                            "{} @ {}, key {}",
                            p.model,
                            p.base_url,
                            match state {
                                "ok" => "ok",
                                "none" => "none",
                                _ => "MISSING",
                            }
                        ),
                    )
                }
            };
            (lang.to_string(), target, v, desc)
        })
        .collect()
}

pub fn run(cfg: &Config, tier: Option<&str>, json: bool) -> Result<()> {
    let p = sumi_runtime::hardware::profile();
    let root = config::project_root();
    let (opts, from) = options(cfg, tier);
    let status = models::status(&opts);
    let ort = sumi_runtime::runtime::ort_dll_path();
    let trs = translators(cfg);
    if !json {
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
        for (lang, target, _, desc) in &trs {
            println!("translate  {lang:<7} -> {target} ({desc})");
        }
        println!("root       {}", root.display());
        println!("models     {}", config::models_dir().display());
        for m in &status {
            println!(
                "model      {:<20} {:<8} ({})",
                m.model.id,
                ok(m.present),
                m.need.label()
            );
        }
        match &ort {
            Some(p) => println!("ort        ok ({})", p.display()),
            None if sumi_runtime::ortfetch::pin().is_some() => println!(
                "ort        MISSING: run `sumi download-models onnxruntime` (ONNX Runtime {})",
                sumi_runtime::ortfetch::VERSION
            ),
            None => println!(
                "ort        MISSING: {}",
                sumi_runtime::runtime::ort_missing_hint()
            ),
        }
        return Ok(());
    }
    let gpu = cfg.runtime.device != "cpu" && p.cuda;
    let (vram_total, vram_free) = if gpu {
        (
            sumi_engine::stages::total_vram_mib(),
            sumi_engine::stages::free_vram_mib(),
        )
    } else {
        (None, None)
    };
    let ram = sumi_engine::sysmem::ram();
    let (auto_tier, auto_reason) = models::auto_pick();
    let (tier_now, tier_reason) = effective(&opts, from);
    let missing = models::missing_required(&opts);
    let v = json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cores": p.cores,
        "cuda_runtime": p.cuda,
        // CUDA asked for (device != cpu) but it cannot load: every stage would run on CPU.
        // Per-stage session failures only show at engine load (log warning, TUI toast).
        "cuda_fallback": (cfg.runtime.device != "cpu" && !sumi_runtime::runtime::cuda_ready())
            .then(|| json!({
                "stages": ["detect", "ocr", "inpaint", "translate"],
                "reason": if p.cuda {
                    "CUDA/cuDNN runtime found but could not be loaded"
                } else {
                    "no CUDA runtime found"
                },
            })),
        "gpu": if gpu { sumi_server::launch::gpu_name() } else { None },
        "device": {"config": cfg.runtime.device, "suggested": p.device()},
        "vram_total_mib": vram_total,
        "vram_free_mib": vram_free,
        "ram_total_mib": ram.as_ref().map(|r| r.total_mib),
        "ram_free_mib": ram.as_ref().map(|r| r.avail_mib),
        "tier": {
            "preset": opts.tier,
            "effective": tier_now.as_str(),
            "reason": tier_reason,
            "auto": auto_tier.as_str(),
            "auto_reason": auto_reason,
        },
        "source_lang": opts.lang,
        "paths": {
            "config": config::active_path(),
            "config_exists": config::active_path().is_file(),
            "root": root,
            "models": config::models_dir(),
            "logs": config::log_dir(),
        },
        "ort": {
            "found": ort.is_some(),
            "path": ort,
            "fetch_version": sumi_runtime::ortfetch::VERSION,
            "fetchable": sumi_runtime::ortfetch::pin().is_some(),
        },
        "translators": trs.iter().map(|t| t.2.clone()).collect::<Vec<_>>(),
        "models": status.iter().map(model_json).collect::<Vec<_>>(),
        "ready": ort.is_some() && missing.is_empty() && models::translator_gap(&opts).is_none(),
        "missing_required": missing,
        "translator_missing": models::translator_gap(&opts),
        "shared_gpu_hint": shared_gpu_hint(gpu),
    });
    super::emit(&v);
    Ok(())
}

/// The shared-GPU hint (T5) when the stages would run on CUDA and a routed translator endpoint
/// is on this machine; null otherwise (or when the translator config does not resolve).
fn shared_gpu_hint(gpu: bool) -> Value {
    let local = config::translate_settings()
        .map(|t| sumi_server::colocated::local_endpoints(&t))
        .unwrap_or_default();
    match sumi_server::colocated::message(gpu, &local) {
        Some(m) => json!({
            "message": m,
            "endpoints": local.iter().map(|(n, u)| json!({"profile": n, "base_url": u})).collect::<Vec<_>>(),
        }),
        None => Value::Null,
    }
}

/// One model row of `doctor --json` and `models status --json`.
pub fn model_json(m: &models::ModelStatus) -> Value {
    json!({
        "id": m.model.id,
        "stage": m.model.stage.as_str(),
        "present": m.present,
        "need": m.need.label(),
        "why": m.why,
        "bytes": m.model.bytes(),
        "downloadable": m.downloadable(),
        "dir": m.dir,
    })
}

/// Is this model fetched by a plain `download-models` (needed and missing)?
pub fn wanted(m: &models::ModelStatus) -> bool {
    m.need != Need::Unused && !m.present
}
