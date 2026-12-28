//! `download-models`: fetch the free ONNX model stack from Hugging Face into `<root>/models/`.
//!
//! Sources (all public, ONNX-exported, small):
//!   detector      ogkalu/comic-text-and-bubble-detector            RT-DETR-v2 r50vd, 3 classes
//!   ocr           ogkalu/manga-ocr-onnx                            manga-ocr int8 encoder/decoder
//!   inpaint       ogkalu/lama-manga-onnx-dynamic                   LaMa fine-tuned for manga
//!   translate     fumetodev/fumetotranslate-manga-ja-translator    JP->EN page-context translator (int8)
//!   moji-detect   adambarbato/moji-detect-rfdetr                   RF-DETR-Large, 5 classes incl. `sfx`
//!   baberu-ocr    genshiai-daichi/baberu-ocr                       char-level OCR trained on SFX (ja/zh/en)
//!   koharu-layout erdeneetemp/koharu-layout-highres-onnx           glyph/layout segmentation masks
//!
//! Files already present with the expected size are skipped, so re-running is cheap.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
pub use sumi_runtime::models::{DlEvent, ModelInfo, ModelSpec, fetch, human, installed};

use crate::pipeline::PipelineOptions;

pub const SPECS: &[ModelSpec] = &[
    ModelSpec {
        key: "detector",
        repo: "ogkalu/comic-text-and-bubble-detector",
        local: "detector",
        info: ModelInfo {
            mb: 11,
            about: "bubble + text detector (RT-DETR)",
            required: &["detector-v4-s_int8.onnx"],
        },
        allow: &["detector-v4-s_int8.onnx"],
    },
    ModelSpec {
        key: "ocr",
        repo: "ogkalu/manga-ocr-onnx",
        local: "ocr-manga",
        info: ModelInfo {
            mb: 112,
            about: "Japanese OCR (manga-ocr)",
            required: &[
                "encoder_model_int8.onnx",
                "decoder_model_int8.onnx",
                "vocab.txt",
            ],
        },
        allow: &[
            "encoder_model_int8.onnx",
            "decoder_model_int8.onnx",
            "vocab.txt",
        ],
    },
    ModelSpec {
        key: "inpaint",
        repo: "ogkalu/lama-manga-onnx-dynamic",
        local: "inpaint-lama",
        info: ModelInfo {
            mb: 197,
            about: "text removal (LaMa manga)",
            required: &["lama-manga-dynamic.onnx"],
        },
        allow: &["lama-manga-dynamic.onnx"],
    },
    ModelSpec {
        key: "translate",
        repo: "fumetodev/fumetotranslate-manga-ja-translator",
        local: "fume-translate",
        info: ModelInfo {
            mb: 439,
            about: "offline JP to EN translator (Fume)",
            required: &[
                "int8/encoder.int8.onnx",
                "int8/decoder.int8.onnx",
                "int8/meta.json",
            ],
        },
        allow: &["int8/*", "run.py", "config.json"],
    },
    ModelSpec {
        key: "moji-detect",
        repo: "adambarbato/moji-detect-rfdetr",
        local: "moji-detect",
        info: ModelInfo {
            mb: 116,
            about: "SFX detector (Moji RF-DETR)",
            required: &["model.onnx"],
        },
        allow: &["model.onnx", "config.json", "LICENSE"],
    },
    ModelSpec {
        key: "baberu-ocr",
        repo: "genshiai-daichi/baberu-ocr",
        local: "baberu-ocr",
        info: ModelInfo {
            mb: 117,
            about: "SFX OCR (Baberu)",
            required: &[
                "onnx/vision_int4.onnx",
                "onnx/decoder_prefill_int8.onnx",
                "onnx/decoder_step_int8.onnx",
                "tokenizer/vocab.json",
            ],
        },
        allow: &[
            "onnx/vision_int4.onnx",
            "onnx/decoder_prefill_int8.onnx",
            "onnx/decoder_step_int8.onnx",
            "tokenizer/vocab.json",
            "config.json",
            "LICENSE",
        ],
    },
    ModelSpec {
        key: "koharu-layout",
        repo: "erdeneetemp/koharu-layout-highres-onnx",
        local: "koharu-layout",
        info: ModelInfo {
            mb: 167,
            about: "glyph masks (Koharu layout)",
            required: &["model.onnx"],
        },
        allow: &["model.onnx", "LICENSE", "NOTICE"],
    },
    ModelSpec {
        key: "zh-ocr",
        repo: "SWHL/RapidOCR",
        local: "ocr-paddle-zh",
        info: ModelInfo {
            mb: 11,
            about: "Chinese OCR (PaddleOCR v4)",
            required: &["PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"],
        },
        allow: &["PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"],
    },
    ModelSpec {
        key: "zh-translate",
        repo: "Xenova/opus-mt-zh-en",
        local: "opus-zh-en",
        info: ModelInfo {
            mb: 113,
            about: "offline ZH to EN translator (Opus-MT)",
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
    },
];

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
        "detector" => (Need::Required, "finds bubbles and text"),
        "inpaint" => (Need::Required, "erases the original text"),
        "ocr" if !zh => (Need::Required, "reads Japanese dialogue"),
        "zh-ocr" if zh => (Need::Required, "reads Chinese dialogue"),
        "translate" if local && !zh => (Need::Required, "offline Japanese to English translator"),
        "zh-translate" if local && zh => (Need::Required, "offline Chinese to English translator"),
        "moji-detect" | "baberu-ocr" if opts.sfx => {
            (Need::Required, "SFX lettering is on (turn SFX off to skip)")
        }
        "koharu-layout" if opts.layout_mask || opts.sfx => (
            Need::Optional,
            "glyph-accurate text removal; boxes are used without it",
        ),
        "ocr" | "zh-ocr" => (Need::Unused, "other source language"),
        "translate" | "zh-translate" if local => (Need::Unused, "other source language"),
        "translate" | "zh-translate" => (Need::Unused, "API translator in use"),
        _ => (Need::Unused, "stage is off"),
    }
}

/// Every model with its need under opts and whether it is installed.
pub fn status(opts: &PipelineOptions) -> Vec<ModelStatus> {
    let models = crate::config::models_dir();
    SPECS
        .iter()
        .map(|spec| {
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
    status(opts)
        .into_iter()
        .filter(|m| m.need == Need::Required && !m.present)
        .map(|m| m.spec.key)
        .collect()
}

/// CLI: fetch only (by key), or everything the current settings use.
pub fn download_models(only: &[String], opts: &PipelineOptions) -> Result<()> {
    for k in only {
        if !SPECS.iter().any(|s| s.key == k) {
            let keys: Vec<&str> = SPECS.iter().map(|s| s.key).collect();
            bail!("unknown model key {k:?}; valid keys: {}", keys.join(", "));
        }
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
    fn specs_cover_every_model_dir() {
        let keys: Vec<&str> = SPECS.iter().map(|s| s.key).collect();
        assert_eq!(keys.len(), 9);
        assert!(keys.contains(&"koharu-layout"));
        assert!(keys.contains(&"baberu-ocr"));
    }
}
