//! Model catalog for the CLI's engine pipeline (`sumi doctor`, the TUI models dialog,
//! `sumi download-models`). The vision models are the engine's default set (D20,
//! [`sumi_engine::models::SPECS`]); the CLI adds the translators (Fume / Opus-MT) and the
//! Chinese OCR model that the engine loads through its zh route (D24).
//!
//! Everything comes from public Hugging Face ONNX repos; files already present with the
//! expected name are skipped, so re-running is cheap.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use sumi_engine::models as eng;
pub use sumi_runtime::models::{DlEvent, ModelInfo, ModelSpec, fetch, human, installed};

use crate::engine::PipelineOptions;

/// Offline JP->EN translator (Fume, sumi-translate).
pub const TRANSLATE: ModelSpec = ModelSpec {
    key: "translate",
    repo: "fumetodev/fumetotranslate-manga-ja-translator",
    local: "fume-translate",
    info: ModelInfo {
        mb: 439,
        about: "offline JP->EN translator (Fume, int8)",
        required: &[
            "int8/encoder.int8.onnx",
            "int8/decoder.int8.onnx",
            "int8/meta.json",
        ],
    },
    allow: &["int8/*", "run.py", "config.json"],
};

/// Chinese dialogue OCR (PaddleOCR PP-OCRv4 recogniser, D24).
pub const ZH_OCR: ModelSpec = ModelSpec {
    key: "zh-ocr",
    repo: "SWHL/RapidOCR",
    local: "ocr-paddle-zh",
    info: ModelInfo {
        mb: 11,
        about: "Chinese OCR (PaddleOCR v4)",
        required: &["PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"],
    },
    allow: &["PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"],
};

/// Offline ZH->EN translator (Opus-MT, sumi-translate; D24 fallback).
pub const ZH_TRANSLATE: ModelSpec = ModelSpec {
    key: "zh-translate",
    repo: "Xenova/opus-mt-zh-en",
    local: "opus-zh-en",
    info: ModelInfo {
        mb: 113,
        about: "offline ZH->EN translator (Opus-MT)",
        required: &[
            "tokenizer.json",
            "onnx/encoder_model_quantized.onnx",
            "onnx/decoder_model_merged_quantized.onnx",
        ],
    },
    allow: &[
        "config.json",
        "tokenizer.json",
        "onnx/encoder_model_quantized.onnx",
        "onnx/decoder_model_merged_quantized.onnx",
    ],
};

static SPECS: OnceLock<Vec<&'static ModelSpec>> = OnceLock::new();

/// Every model the CLI knows: the engine's defaults first (D20), then the CLI extras.
pub fn specs() -> &'static [&'static ModelSpec] {
    SPECS.get_or_init(|| {
        eng::SPECS
            .iter()
            .copied()
            .chain([&TRANSLATE, &ZH_OCR, &ZH_TRANSLATE])
            .collect()
    })
}

/// Folder holding the OCR model for `lang` (charspot for ja, Paddle for zh). For ja the small
/// charspot tier is used when the base model is missing.
pub fn ocr_dir(models: &Path, lang: &str) -> PathBuf {
    if lang == "zh" {
        return models.join(ZH_OCR.local);
    }
    if !installed(&eng::OCR_BASE, models) && installed(&eng::OCR_SMALL, models) {
        return models.join(eng::OCR_SMALL.local);
    }
    models.join(eng::OCR_BASE.local)
}

/// Hugging Face token: `[paths].hf_token` in sumi.toml, else the standard `HF_TOKEN` env var.
pub fn hf_token() -> Option<String> {
    crate::config::get()
        .paths
        .hf_token
        .clone()
        .filter(|t| !t.is_empty())
        .or_else(|| std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty()))
}

/// What a model is needed for under the current settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    Required,
    Optional,
    Unused,
}

impl Need {
    pub fn label(self) -> &'static str {
        match self {
            Need::Required => "required",
            Need::Optional => "optional",
            Need::Unused => "unused",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelStatus {
    pub spec: &'static ModelSpec,
    pub info: ModelInfo,
    pub need: Need,
    pub why: &'static str,
    pub present: bool,
    pub dir: PathBuf,
}

fn need_for(key: &str, opts: &PipelineOptions) -> (Need, &'static str) {
    let local = opts.backend == "local";
    let zh = opts.lang == "zh";
    match key {
        "layout-highres" => (Need::Required, "finds text, bubbles, SFX and glyph masks"),
        "inpaint-lama" => (Need::Required, "erases the original text"),
        "inpaint-lama-int8" => (
            Need::Optional,
            "LaMa fallback picked automatically when free VRAM is tight",
        ),
        "ocr-charspot-base" if !zh => (Need::Required, "reads Japanese dialogue"),
        "ocr-charspot-small" if !zh => (
            Need::Optional,
            "smaller OCR used when ocr-charspot-base is missing",
        ),
        "ocr-charspot-base" | "ocr-charspot-small" => (Need::Unused, "other source language"),
        "zh-ocr" if zh => (Need::Required, "reads Chinese dialogue"),
        "zh-ocr" => (Need::Unused, "other source language"),
        "translate" if local && !zh => (Need::Required, "offline Japanese to English translator"),
        "zh-translate" if local && zh => (Need::Required, "offline Chinese to English translator"),
        "translate" | "zh-translate" if local => (Need::Unused, "other source language"),
        "translate" | "zh-translate" => (Need::Unused, "API translator in use"),
        _ => (Need::Unused, "stage is off"),
    }
}

/// Every model with its need under opts and whether it is installed.
pub fn status(opts: &PipelineOptions) -> Vec<ModelStatus> {
    let models = crate::config::models_dir();
    specs()
        .iter()
        .map(|&spec| {
            let (need, why) = need_for(spec.key, opts);
            ModelStatus {
                spec,
                info: spec.info,
                need,
                why,
                present: installed(spec, &models),
                dir: models.join(spec.local),
            }
        })
        .collect()
}

/// Keys of required models that are not installed.
pub fn missing_required(opts: &PipelineOptions) -> Vec<&'static str> {
    let st = status(opts);
    let small_ocr = st
        .iter()
        .any(|m| m.spec.key == "ocr-charspot-small" && m.present);
    st.into_iter()
        .filter(|m| m.need == Need::Required && !m.present)
        .filter(|m| !(m.spec.key == "ocr-charspot-base" && small_ocr))
        .map(|m| m.spec.key)
        .collect()
}

/// CLI: fetch only (by key), or everything the current settings use.
pub fn download_models(only: &[String], opts: &PipelineOptions) -> Result<()> {
    if let Some(k) = only
        .iter()
        .find(|k| !specs().iter().any(|s| s.key == k.as_str()))
    {
        let keys: Vec<&str> = specs().iter().map(|s| s.key).collect();
        bail!("unknown model key {k:?}; valid keys: {}", keys.join(", "));
    }
    let models = crate::config::models_dir();
    println!("models -> {}", models.display());
    let cancel = AtomicBool::new(false);
    for s in status(opts) {
        let pick = if only.is_empty() {
            s.need != Need::Unused
        } else {
            only.iter().any(|k| k == s.spec.key)
        };
        if !pick {
            continue;
        }
        println!(
            "[download] {}: {} -> {}",
            s.spec.key,
            s.spec.repo,
            s.dir.display()
        );
        let mut last = Instant::now() - Duration::from_secs(1);
        fetch(
            s.spec,
            &models,
            hf_token().as_deref(),
            &cancel,
            &mut |ev| match ev {
                DlEvent::File { path, size, .. } => println!("  {path} ({})", human(size)),
                DlEvent::Bytes { done, total, .. }
                    if done >= total || last.elapsed() >= Duration::from_millis(250) =>
                {
                    last = Instant::now();
                    print!("\r    {} / {}        ", human(done), human(total));
                    let _ = std::io::stdout().flush();
                    if done >= total {
                        println!();
                    }
                }
                _ => {}
            },
        )?;
        println!("[download] {}: done", s.spec.key);
    }
    if only.is_empty() {
        println!(
            "models unused by the current settings were skipped; fetch them by name, e.g. sumi download-models zh-ocr zh-translate"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_are_the_engine_set_plus_the_cli_extras() {
        let keys: Vec<&str> = specs().iter().map(|s| s.key).collect();
        for k in eng::SPECS.iter().map(|s| s.key) {
            assert!(keys.contains(&k), "engine model {k} missing");
        }
        for k in ["translate", "zh-ocr", "zh-translate"] {
            assert!(keys.contains(&k), "cli model {k} missing");
        }
        let mut uniq = keys.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), keys.len(), "duplicate model keys");
        for s in specs() {
            for r in s.info.required {
                let allowed = s.allow.iter().any(|p| match p.strip_suffix('*') {
                    Some(pre) => r.starts_with(pre),
                    None => p == r,
                });
                assert!(allowed, "{} requires {r} but does not download it", s.key);
            }
        }
    }

    #[test]
    fn zh_route_needs_paddle_and_opus_not_charspot_or_fume() {
        let mut opts = PipelineOptions {
            lang: "zh".into(),
            ..Default::default()
        };
        let req: Vec<&str> = status(&opts)
            .into_iter()
            .filter(|m| m.need == Need::Required)
            .map(|m| m.spec.key)
            .collect();
        assert!(req.contains(&"zh-ocr") && req.contains(&"zh-translate"));
        assert!(!req.contains(&"ocr-charspot-base") && !req.contains(&"translate"));
        opts.backend = "openai".into();
        let req: Vec<&str> = status(&opts)
            .into_iter()
            .filter(|m| m.need == Need::Required)
            .map(|m| m.spec.key)
            .collect();
        assert!(!req.contains(&"zh-translate"));
    }
}
