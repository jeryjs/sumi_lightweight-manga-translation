//! Model download specs for the engine's default set (D20), in cli/src/models.rs style;
//! fetched with the CLI's Hugging Face downloader (`sumi_runtime::models::fetch`).
//! Repos/files were used in P1d/P1f; download through these specs is not yet verified.

use sumi_runtime::models::{ModelInfo, ModelSpec};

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

/// The engine's default quality set.
pub const SPECS: &[&ModelSpec] = &[&LAYOUT, &OCR_BASE, &OCR_SMALL, &INPAINT, &INPAINT_INT8];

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
                assert!(
                    s.allow.contains(r),
                    "{} requires {r} but does not download it",
                    s.key
                );
            }
        }
    }
}
