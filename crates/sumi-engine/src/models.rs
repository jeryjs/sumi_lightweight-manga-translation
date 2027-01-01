//! Model folders the engine routes to by source language. Every model, its files, hashes and
//! download URLs live in the model catalogue ([`crate::catalog`]); nothing is duplicated here.

use std::path::{Path, PathBuf};

use crate::OcrRoute;
use crate::catalog::Catalog;

/// Folder of catalogue model `id` under `models` (embedded catalogue: ids are stable).
pub fn dir(models: &Path, id: &str) -> PathBuf {
    let cat = Catalog::load(models).0;
    let d = cat
        .get(id)
        .map(|m| m.dir.clone())
        .unwrap_or_else(|| id.to_string());
    models.join(d)
}

/// OCR model folder for source language `lang`: Paddle for zh; charspot for ja, using the
/// small model when only it is installed.
pub fn ocr_dir(models: &Path, lang: &str) -> PathBuf {
    let cat = Catalog::load(models).0;
    let path = |id: &str| models.join(cat.get(id).map_or(id, |m| m.dir.as_str()));
    let installed = |id: &str| cat.get(id).is_some_and(|m| m.installed(models));
    match OcrRoute::for_lang(lang) {
        OcrRoute::Paddle => path("zh-ocr"),
        OcrRoute::Korean | OcrRoute::Latin | OcrRoute::Cyrillic => {
            path(OcrRoute::for_lang(lang).model_id())
        }
        OcrRoute::Charspot
            if !installed("ocr-charspot-base") && installed("ocr-charspot-small") =>
        {
            path("ocr-charspot-small")
        }
        OcrRoute::Charspot => path("ocr-charspot-base"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_by_language() {
        let m = std::env::temp_dir().join(format!("sumi-ocrdir-{}", std::process::id()));
        assert!(ocr_dir(&m, "zh").ends_with("ocr-paddle-zh"));
        assert!(ocr_dir(&m, "ja").ends_with("ocr-charspot-base"));
        assert!(ocr_dir(&m, "ko").ends_with("ocr-ppocr-korean"));
        for l in ["es", "fr", "pt-BR"] {
            assert!(ocr_dir(&m, l).ends_with("ocr-ppocr-latin"), "{l}");
        }
        assert!(ocr_dir(&m, "ru").ends_with("ocr-ppocr-eslav"));
        assert!(dir(&m, "layout-h792").ends_with("layout-h792"));
        assert!(dir(&m, "detect-ogkalu").ends_with("detector"));
    }
}
