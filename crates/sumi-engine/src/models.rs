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

/// D34 lite-4g tier: text boxes (ogkalu v4-s int8).
pub const DETECT_TEXT: ModelSpec = ModelSpec {
    key: "detect-ogkalu",
    repo: "ogkalu/comic-text-and-bubble-detector",
    local: "detector",
    allow: &["detector-v4-s_int8.onnx"],
    info: ModelInfo {
        mb: 11,
        about: "lite-4g tier: text boxes (ogkalu v4-s int8)",
        required: &["detector-v4-s_int8.onnx"],
    },
};

/// D34 lite-4g tier: bubbles (with masks) + panels.
pub const LGLAYOUT: ModelSpec = ModelSpec {
    key: "lglayout",
    repo: "neavo/LGLayout-20261229",
    local: "lglayout",
    allow: &["onnx/model.onnx", "config.json"],
    info: ModelInfo {
        mb: 42,
        about: "lite-4g tier: bubbles + panels (LGLayout)",
        required: &["onnx/model.onnx"],
    },
};

/// D34 lite-4g tier: per-box glyph masks.
pub const LGTEXTMASK: ModelSpec = ModelSpec {
    key: "lgtextmask",
    repo: "neavo/LGTextMask-20261229",
    local: "lgtextmask",
    allow: &["onnx/model.onnx", "config.json"],
    info: ModelInfo {
        mb: 30,
        about: "lite-4g tier: per-box text masks (LGTextMask)",
        required: &["onnx/model.onnx"],
    },
};

/// A model Sumi exports itself: never downloaded, produced by `script` from the pinned source
/// weights; `side` = square input side; `files` = (name, sha256) of the export, main graph first,
/// then the fp16 mask head.
pub struct LocalExport {
    pub key: &'static str,
    pub local: &'static str,
    pub script: &'static str,
    pub side: usize,
    pub files: &'static [(&'static str, &'static str)],
}

impl LocalExport {
    /// (main graph, mask head) paths under `models`.
    pub fn paths(&self, models: &Path) -> (PathBuf, PathBuf) {
        let dir = models.join(self.local);
        (dir.join(self.files[0].0), dir.join(self.files[1].0))
    }
}

/// Source: perennialtech koharu-layout-highres safetensors
/// (sha256 03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255).
pub const LAYOUT_H1272: LocalExport = LocalExport {
    key: "layout-h1272",
    local: "layout-h1272",
    script: "scripts/export-tier.py 1272",
    side: 1272,
    files: &[
        (
            "layout-h1272.onnx",
            "6114a75a739fa9d1d80ec4fd17837d956cd5016f3951f0b441ae417a96446c31",
        ),
        (
            "layout-h1272-mask-head-fp16.onnx",
            "865c88174725f5464be05b0b606973b394c669344929edfb87fe93d975e22ad4",
        ),
    ],
};

/// Alternate for mobile-8g: higher recall than h792, ~1.8x slower and ~0.9 GB more RAM on the M52.
pub const LAYOUT_H1032: LocalExport = LocalExport {
    key: "layout-h1032",
    local: "layout-h1032",
    script: "scripts/export-tier.py 1032",
    side: 1032,
    files: &[
        (
            "layout-h1032.onnx",
            "b82b062b49e3bdc3e2baa55cb204894bb0e154f80dfc028fb5ae3013bf22c09b",
        ),
        (
            "layout-h1032-mask-head-fp16.onnx",
            "5ffcd5186821101dcbd4dcd0515904bd7247c1816b9393f11e09a5bd7e8caa4c",
        ),
    ],
};

/// mobile-8g detection. Main graph exported with scripts/requirements-export.txt (byte-reproducible).
pub const LAYOUT_H792: LocalExport = LocalExport {
    key: "layout-h792",
    local: "layout-h792",
    script: "scripts/export-tier.py 792",
    side: 792,
    files: &[
        (
            "layout-h792.onnx",
            "c54b13ee59b141936501377d46edec27ca9dcf5b5d81fd0c00f4fe4d15f87691",
        ),
        (
            "layout-h792-mask-head-fp16.onnx",
            "ea57abdee8b6945bafd9b771d855b54da587afa7226c7e2b8f6eae89a847f894",
        ),
    ],
};

/// Every model Sumi exports itself.
pub const LOCAL_EXPORTS: &[&LocalExport] = &[&LAYOUT_H1272, &LAYOUT_H1032, &LAYOUT_H792];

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

/// E5 low tiers (mobile-8g / lite-4g): fixed-512 inpaint, ~9 MB.
pub const INPAINT_NANO: ModelSpec = ModelSpec {
    key: "inpaint-nano",
    repo: "JustANormalTinkerer/hayai-inpaint-nano",
    local: "inpaint-nano",
    allow: &["hayai_inpaint_nano_512.onnx", "config.json"],
    info: ModelInfo {
        mb: 9,
        about: "text removal for low tiers (hayai-inpaint-nano, 512)",
        required: &["hayai_inpaint_nano_512.onnx"],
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
    &DETECT_TEXT,
    &LGLAYOUT,
    &LGTEXTMASK,
    &OCR_BASE,
    &OCR_SMALL,
    &INPAINT,
    &INPAINT_INT8,
    &INPAINT_NANO,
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

    #[test]
    fn local_exports_are_consistent() {
        let mut keys: Vec<&str> = LOCAL_EXPORTS.iter().map(|e| e.key).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), LOCAL_EXPORTS.len());
        for e in LOCAL_EXPORTS {
            let h = format!("layout-h{}", e.side);
            assert_eq!(e.local, h);
            assert_eq!(e.script, format!("scripts/export-tier.py {}", e.side));
            assert_eq!(e.files[0].0, format!("{h}.onnx"));
            assert_eq!(e.files[1].0, format!("{h}-mask-head-fp16.onnx"));
            assert!(e.side % 24 == 0, "{} side must be a multiple of 24", e.key);
            for (_, sha) in e.files {
                assert!(sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
    }
}
