//! Model download specs for every model the engine can load: the D20 vision set, the D24
//! Chinese OCR and the offline translators (sumi-translate). Fetched with
//! `sumi_runtime::models::fetch`. Repos/files were used in P1d/P1f/R2.

use std::path::{Path, PathBuf};

use sumi_runtime::models::{ModelInfo, ModelSpec, installed};

use crate::OcrRoute;

pub const LAYOUT: ModelSpec = ModelSpec {
    key: "layout-highres",
    repo: "perennialtech/koharu-layout-highres-onnx",
    local: "layout-highres",
    allow: &[
        "koharu-layout-highres.onnx",
        "koharu-layout-highres-mask-head-fp16.onnx",
        "config.json",
        "LICENSE",
        "NOTICE",
    ],
    info: ModelInfo {
        mb: 176,
        about: "layout: text/SFX/bubble/panel + glyph masks (Koharu highres, split export)",
        required: &[
            "koharu-layout-highres.onnx",
            "koharu-layout-highres-mask-head-fp16.onnx",
        ],
    },
};

pub const OCR_BASE: ModelSpec = ModelSpec {
    key: "ocr-charspot-base",
    repo: "muscgab/manga-ocr-charspot-v2-base",
    local: "ocr-charspot-base",
    allow: &["model.onnx", "config.json", "vocab.json", "LICENSE"],
    info: ModelInfo {
        mb: 193,
        about: "OCR (charspot-v2-base, default)",
        required: &["model.onnx", "config.json", "vocab.json"],
    },
};

pub const OCR_SMALL: ModelSpec = ModelSpec {
    key: "ocr-charspot-small",
    repo: "muscgab/manga-ocr-charspot-v2-small",
    local: "ocr-charspot-small",
    allow: &["model.onnx", "config.json", "vocab.json", "LICENSE"],
    info: ModelInfo {
        mb: 42,
        about: "OCR (charspot-v2-small, light/CPU tier)",
        required: &["model.onnx", "config.json", "vocab.json"],
    },
};

pub const INPAINT: ModelSpec = ModelSpec {
    key: "inpaint-lama",
    repo: "ogkalu/lama-manga-onnx-dynamic",
    local: "inpaint-lama",
    allow: &["lama-manga-dynamic.onnx"],
    info: ModelInfo {
        mb: 206,
        about: "text removal (LaMa manga, default)",
        required: &["lama-manga-dynamic.onnx"],
    },
};

pub const INPAINT_INT8: ModelSpec = ModelSpec {
    key: "inpaint-lama-int8",
    repo: "Liiesl/lama-manga-onnx-quant",
    local: "inpaint-lama-int8",
    allow: &["lama-manga_int8.onnx", "README.md"],
    info: ModelInfo {
        mb: 60,
        about: "text removal fallback when VRAM is tight (LaMa int8, 512)",
        required: &["lama-manga_int8.onnx"],
    },
};

/// Chinese dialogue OCR (PaddleOCR PP-OCRv4 recogniser, D24).
pub const ZH_OCR: ModelSpec = ModelSpec {
    key: "zh-ocr",
    repo: "SWHL/RapidOCR",
    local: "ocr-paddle-zh",
    allow: &["PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"],
    info: ModelInfo {
        mb: 11,
        about: "Chinese OCR (PaddleOCR v4)",
        required: &["PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"],
    },
};

/// Offline JP->EN translator (Fume, sumi-translate).
pub const TRANSLATE: ModelSpec = ModelSpec {
    key: "translate",
    repo: "fumetodev/fumetotranslate-manga-ja-translator",
    local: "fume-translate",
    allow: &["int8/*", "run.py", "config.json"],
    info: ModelInfo {
        mb: 439,
        about: "offline JP->EN translator (Fume, int8)",
        required: &[
            "int8/encoder.int8.onnx",
            "int8/decoder.int8.onnx",
            "int8/meta.json",
        ],
    },
};

/// Offline ZH->EN translator (Opus-MT, sumi-translate; D24 fallback).
pub const ZH_TRANSLATE: ModelSpec = ModelSpec {
    key: "zh-translate",
    repo: "Xenova/opus-mt-zh-en",
    local: "opus-zh-en",
    allow: &[
        "config.json",
        "tokenizer.json",
        "onnx/encoder_model_quantized.onnx",
        "onnx/decoder_model_merged_quantized.onnx",
    ],
    info: ModelInfo {
        mb: 113,
        about: "offline ZH->EN translator (Opus-MT)",
        required: &[
            "tokenizer.json",
            "onnx/encoder_model_quantized.onnx",
            "onnx/decoder_model_merged_quantized.onnx",
        ],
    },
};

/// Every model the engine can load: the D20 vision set first, then zh OCR and translators.
pub const SPECS: &[&ModelSpec] = &[
    &LAYOUT,
    &OCR_BASE,
    &OCR_SMALL,
    &INPAINT,
    &INPAINT_INT8,
    &TRANSLATE,
    &ZH_OCR,
    &ZH_TRANSLATE,
];

/// OCR model folder for source language `lang` (D24): Paddle for zh; charspot for ja, using
/// the small tier when only it is installed.
pub fn ocr_dir(models: &Path, lang: &str) -> PathBuf {
    match OcrRoute::for_lang(lang) {
        OcrRoute::Paddle => models.join(ZH_OCR.local),
        OcrRoute::Charspot if !installed(&OCR_BASE, models) && installed(&OCR_SMALL, models) => {
            models.join(OCR_SMALL.local)
        }
        OcrRoute::Charspot => models.join(OCR_BASE.local),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_unique_and_required_are_allowed() {
        let mut keys: Vec<&str> = SPECS.iter().map(|s| s.key).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), SPECS.len());
        for s in SPECS {
            for r in s.info.required {
                // same rule as sumi_runtime::models: exact path, or `dir/*` prefix
                let allowed = s.allow.iter().any(|p| match p.strip_suffix('*') {
                    Some(prefix) => r.starts_with(prefix),
                    None => p == r,
                });
                assert!(allowed, "{} requires {r} but does not download it", s.key);
            }
        }
    }
}
