//! Model catalogue (`model-catalog.toml`): every model the engine can load, with its files,
//! hashes, download URLs, measured resources and the presets it is recommended for. Presets
//! (tiers) pick a recommended model per stage; `[models]` overrides replace single stages.
//! The catalogue shipped with this build is embedded; a refreshed copy in the models folder
//! wins when it parses and validates.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::tier::Tier;

/// The catalogue this build ships with.
pub const EMBEDDED: &str = include_str!("../../../model-catalog.toml");
/// File name of the local copy (in the models folder) and of the release asset.
pub const FILE_NAME: &str = "model-catalog.toml";
pub const SCHEMA: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    Detect,
    Mask,
    Ocr,
    Inpaint,
    Translate,
    Font,
}

impl Stage {
    pub const ALL: [Stage; 6] = [
        Stage::Detect,
        Stage::Mask,
        Stage::Ocr,
        Stage::Inpaint,
        Stage::Translate,
        Stage::Font,
    ];
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Detect => "detect",
            Stage::Mask => "mask",
            Stage::Ocr => "ocr",
            Stage::Inpaint => "inpaint",
            Stage::Translate => "translate",
            Stage::Font => "font",
        }
    }
    pub fn parse(s: &str) -> Option<Stage> {
        Stage::ALL.into_iter().find(|t| t.as_str() == s)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Export {
    pub script: String,
    pub side: usize,
    pub source_sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub device: String,
    pub page_ms: u64,
    pub peak_mib: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub stage: Stage,
    /// folder under the models directory
    pub dir: String,
    pub description: String,
    pub notes: String,
    pub size_mb: u32,
    pub ram_mib: u64,
    pub vram_mib: u64,
    pub quality: u8,
    pub speed: u8,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub tiers: Vec<String>,
    pub min_tier: String,
    /// source language this model serves (ocr/translate); None = language independent / ja
    #[serde(default)]
    pub lang: Option<String>,
    #[serde(default)]
    pub urls: Vec<String>,
    pub files: Vec<ModelFile>,
    #[serde(default)]
    pub export: Option<Export>,
    #[serde(default)]
    pub budget: Vec<Budget>,
}

impl Model {
    pub fn path(&self, models: &Path) -> PathBuf {
        models.join(&self.dir)
    }
    /// Absolute path of the `i`-th file.
    pub fn file(&self, models: &Path, i: usize) -> PathBuf {
        self.path(models).join(&self.files[i].path)
    }
    /// Every file is present with the catalogued size (hashes are checked on download).
    pub fn installed(&self, models: &Path) -> bool {
        self.files.iter().all(|f| {
            std::fs::metadata(self.path(models).join(&f.path))
                .is_ok_and(|m| m.is_file() && m.len() == f.bytes)
        })
    }
    pub fn min_tier(&self) -> Tier {
        Tier::parse(&self.min_tier)
            .ok()
            .flatten()
            .unwrap_or(Tier::Gpu8)
    }
    /// Safe to run on `preset` (its own class or a weaker one is the model's floor).
    pub fn safe_on(&self, preset: Tier) -> bool {
        rank(self.min_tier()) <= rank(preset)
    }
    pub fn serves_lang(&self, lang: &str) -> bool {
        // "auto" = the language is picked per page from the OCR text: every model can serve it
        match self.lang.as_deref() {
            None => true,
            Some(_) if lang == "auto" => true,
            Some(l) => l == lang,
        }
    }
    /// Sumi re-export: never downloaded, produced by `export.script`.
    pub fn local_export(&self) -> bool {
        self.export.is_some()
    }
    pub fn has_tag(&self, t: &str) -> bool {
        self.tags.iter().any(|x| x == t)
    }
    /// Loaded by the engine (not an alternate that only lives in the catalogue yet).
    pub fn wired(&self) -> bool {
        !self.has_tag("not-wired")
    }
    /// Loaded only together with another model (LGLayout with the lite detector), never chosen alone.
    pub fn companion(&self) -> bool {
        self.has_tag("companion")
    }
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.bytes).sum()
    }
}

/// Weakest = 0 (lite-4g) .. strongest = 4 (gpu-8g).
pub fn rank(t: Tier) -> u8 {
    match t {
        Tier::Lite4 => 0,
        Tier::Mobile8 => 1,
        Tier::Cpu16 => 2,
        Tier::Gpu4 => 3,
        Tier::Gpu8 => 4,
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    pub schema: u32,
    pub presets: Vec<String>,
    #[serde(rename = "model")]
    pub models: Vec<Model>,
}

/// Stages a preset must fill. Mask is filled only by the lite detector's companion.
const PRESET_STAGES: [Stage; 3] = [Stage::Detect, Stage::Ocr, Stage::Inpaint];

impl Catalog {
    pub fn parse(text: &str) -> Result<Self> {
        let c: Catalog = toml::from_str(text).context("parsing model catalogue")?;
        c.validate()?;
        Ok(c)
    }

    pub fn embedded() -> Self {
        Self::parse(EMBEDDED).expect("embedded model catalogue is valid (tested)")
    }

    /// The local copy in `models` when present and valid, else the embedded one; the second
    /// value says where it came from (and why the local one was ignored).
    pub fn load(models: &Path) -> (Self, String) {
        let p = models.join(FILE_NAME);
        match std::fs::read_to_string(&p) {
            Ok(t) => match Self::parse(&t) {
                Ok(c) => (c, p.display().to_string()),
                Err(e) => (
                    Self::embedded(),
                    format!("built-in (ignored {}: {e:#})", p.display()),
                ),
            },
            Err(_) => (Self::embedded(), "built-in".into()),
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema == SCHEMA,
            "unsupported catalogue schema {}",
            self.schema
        );
        let mut ids = std::collections::BTreeSet::new();
        for m in &self.models {
            ensure!(ids.insert(m.id.as_str()), "duplicate model id {}", m.id);
            ensure!(!m.files.is_empty(), "{}: no files", m.id);
            ensure!(
                !m.dir.is_empty() && !m.dir.contains(".."),
                "{}: bad dir",
                m.id
            );
            ensure!(
                (1..=10).contains(&m.quality) && (1..=10).contains(&m.speed),
                "{}: quality/speed must be 1-10",
                m.id
            );
            Tier::parse(&m.min_tier)
                .ok()
                .flatten()
                .with_context(|| format!("{}: bad min_tier {:?}", m.id, m.min_tier))?;
            for t in &m.tiers {
                let tier = Tier::parse(t)
                    .ok()
                    .flatten()
                    .with_context(|| format!("{}: bad tier {t:?}", m.id))?;
                ensure!(
                    m.safe_on(tier),
                    "{}: recommended for {t} but min_tier is {}",
                    m.id,
                    m.min_tier
                );
            }
            for f in &m.files {
                ensure!(
                    f.sha256.len() == 64 && f.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                    "{}: bad sha256 for {}",
                    m.id,
                    f.path
                );
                ensure!(!f.path.contains(".."), "{}: bad path {}", m.id, f.path);
            }
            match &m.export {
                Some(e) => ensure!(
                    e.side % 24 == 0,
                    "{}: export side must be a multiple of 24",
                    m.id
                ),
                None => ensure!(!m.urls.is_empty(), "{}: no download urls", m.id),
            }
            for u in &m.urls {
                ensure!(
                    u.starts_with("https://") && u.ends_with('/'),
                    "{}: url must be https and end with /",
                    m.id
                );
            }
        }
        for p in &self.presets {
            let tier = Tier::parse(p)
                .ok()
                .flatten()
                .with_context(|| format!("bad preset {p:?}"))?;
            for st in PRESET_STAGES {
                ensure!(
                    self.recommended(tier, st, "ja").is_some(),
                    "preset {p} has no {} model",
                    st.as_str()
                );
            }
        }
        // every model the engine needs by id must be present
        for id in REQUIRED_IDS {
            ensure!(
                self.get(id).is_some(),
                "catalogue lacks required model {id}"
            );
        }
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|m| m.id == id)
    }

    /// First model of `stage` recommended for `preset` that serves `lang`.
    pub fn recommended(&self, preset: Tier, stage: Stage, lang: &str) -> Option<&Model> {
        self.models.iter().find(|m| {
            m.stage == stage && m.serves_lang(lang) && m.tiers.iter().any(|t| t == preset.as_str())
        })
    }

    /// Selection list for a stage: models safe on `preset` (or all when `manual`), serving `lang`.
    pub fn choices(&self, stage: Stage, preset: Option<Tier>, lang: &str) -> Vec<&Model> {
        self.models
            .iter()
            .filter(|m| m.stage == stage && m.serves_lang(lang) && !m.companion())
            .filter(|m| preset.is_none_or(|p| m.safe_on(p)))
            .collect()
    }
}

/// Ids the engine refers to directly (detector kinds, inpaint fallback).
pub const REQUIRED_IDS: [&str; 7] = [
    "layout-highres",
    "detect-ogkalu",
    "lglayout",
    "lgtextmask",
    "inpaint-lama",
    "inpaint-lama-int8",
    "inpaint-nano",
];

/// Per-stage overrides by model id (`[models]` in sumi.toml); absent = preset recommendation.
pub type Overrides = BTreeMap<Stage, String>;

/// An override replaced because it does not serve the source language (S4): the set stays
/// usable and the caller shows one warning per entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fallback {
    pub stage: Stage,
    /// the `[models]` override
    pub wanted: String,
    /// the preset recommendation used instead (None = the stage runs without a catalogue pick)
    pub used: Option<String>,
    /// the language it was resolved for (ja/zh; auto resolves as ja)
    pub lang: String,
}

impl std::fmt::Display for Fallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[models] {}: {} does not serve {}; using {}",
            self.stage.as_str(),
            self.wanted,
            self.lang,
            self.used.as_deref().unwrap_or("the preset default")
        )
    }
}

/// The model chosen for every stage of one preset.
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub preset: Tier,
    /// stage -> model id
    pub models: BTreeMap<Stage, String>,
    /// overrides set aside for this language (kept in sumi.toml; used again for their language)
    pub fallbacks: Vec<Fallback>,
}

/// The language the engine loads its OCR and local translator for: zh, else ja (auto = ja, D24;
/// per-page votes never switch the loaded models).
pub fn engine_lang(lang: &str) -> &'static str {
    if lang == "zh" { "zh" } else { "ja" }
}

impl Resolved {
    pub fn id(&self, s: Stage) -> Option<&str> {
        self.models.get(&s).map(String::as_str)
    }
}

/// Preset recommendation with `overrides` applied. Overrides must name a wired model of that
/// stage (errors otherwise); one that does not serve `lang` is replaced by the recommendation
/// for that language and reported in [`Resolved::fallbacks`]. The lite detector brings its mask
/// companion.
pub fn resolve(cat: &Catalog, preset: Tier, overrides: &Overrides, lang: &str) -> Result<Resolved> {
    let lang = engine_lang(lang);
    let mut fallbacks = Vec::new();
    let mut models = BTreeMap::new();
    for st in Stage::ALL {
        if let Some(m) = cat.recommended(preset, st, lang) {
            models.insert(st, m.id.clone());
        }
    }
    for (st, id) in overrides {
        let m = cat
            .get(id)
            .with_context(|| format!("[models] {}: unknown model {id:?}", st.as_str()))?;
        ensure!(
            m.stage == *st,
            "[models] {}: {id} is a {} model",
            st.as_str(),
            m.stage.as_str()
        );
        ensure!(
            m.wired(),
            "[models] {}: {id} is catalogued but not supported by this engine yet",
            st.as_str()
        );
        ensure!(
            !m.companion(),
            "[models] {}: {id} only runs together with another model",
            st.as_str()
        );
        if !m.serves_lang(lang) {
            fallbacks.push(Fallback {
                stage: *st,
                wanted: id.clone(),
                used: models.get(st).cloned(),
                lang: lang.to_string(),
            });
            continue;
        }
        models.insert(*st, id.clone());
    }
    // the lite detector needs its mask companion; layout detectors make their own masks
    if models.get(&Stage::Detect).map(String::as_str) == Some("detect-ogkalu") {
        models.insert(Stage::Mask, "lgtextmask".into());
    } else {
        models.remove(&Stage::Mask);
    }
    if !models.contains_key(&Stage::Detect) {
        bail!("no detect model for {}", preset.as_str());
    }
    Ok(Resolved {
        preset,
        models,
        fallbacks,
    })
}

/// Estimated totals of a combination: (download MB, peak RAM MiB, peak VRAM MiB). Stages run one
/// after another but stay loaded, so peaks add up; translate counts only when local.
pub fn estimate(cat: &Catalog, r: &Resolved, local_translate: bool) -> (u32, u64, u64) {
    let mut t = (0u32, 0u64, 0u64);
    for (st, id) in &r.models {
        if *st == Stage::Translate && !local_translate {
            continue;
        }
        if let Some(m) = cat.get(id) {
            t.0 += m.size_mb;
            t.1 += m.ram_mib;
            t.2 += m.vram_mib;
        }
        // the lite detector also loads LGLayout
        if id == "detect-ogkalu"
            && let Some(m) = cat.get("lglayout")
        {
            t.0 += m.size_mb;
            t.1 += m.ram_mib;
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_parses_and_validates() {
        let c = Catalog::embedded();
        assert!(c.models.len() >= 18);
        for id in [
            "layout-h1272",
            "layout-h1032",
            "layout-h792",
            "ocr-hayai",
            "inpaint-lama-fp16",
            "inpaint-lama-int8",
            "inpaint-nano",
            "font-detect",
        ] {
            assert!(c.get(id).is_some(), "{id}");
        }
    }

    /// Resolution must reproduce the models each tier loaded before the catalogue.
    #[test]
    fn presets_resolve_to_the_tier_model_sets() {
        let c = Catalog::embedded();
        let none = Overrides::new();
        let want = [
            (Tier::Gpu8, "layout-highres", "inpaint-lama"),
            (Tier::Gpu4, "layout-highres", "inpaint-lama"),
            (Tier::Cpu16, "layout-h1272", "inpaint-lama"),
            (Tier::Mobile8, "layout-h792", "inpaint-nano"),
            (Tier::Lite4, "detect-ogkalu", "inpaint-nano"),
        ];
        for (t, det, inp) in want {
            let r = resolve(&c, t, &none, "ja").unwrap();
            assert_eq!(r.id(Stage::Detect), Some(det), "{t:?}");
            assert_eq!(r.id(Stage::Inpaint), Some(inp), "{t:?}");
            assert_eq!(r.id(Stage::Ocr), Some("ocr-charspot-base"), "{t:?}");
            assert_eq!(r.id(Stage::Translate), Some("translate"), "{t:?}");
            assert_eq!(
                r.id(Stage::Mask),
                (t == Tier::Lite4).then_some("lgtextmask")
            );
        }
        let a = resolve(&c, Tier::Gpu8, &none, "auto").unwrap();
        assert_eq!(a.id(Stage::Ocr), Some("ocr-charspot-base"));
        assert_eq!(a.id(Stage::Translate), Some("translate"));
        let z = resolve(&c, Tier::Gpu8, &none, "zh").unwrap();
        assert_eq!(z.id(Stage::Ocr), Some("zh-ocr"));
        assert_eq!(z.id(Stage::Translate), Some("zh-translate"));
    }

    #[test]
    fn overrides_apply_and_are_checked() {
        let c = Catalog::embedded();
        let mut o = Overrides::new();
        o.insert(Stage::Detect, "layout-h1032".into());
        let r = resolve(&c, Tier::Mobile8, &o, "ja").unwrap();
        assert_eq!(r.id(Stage::Detect), Some("layout-h1032"));
        assert_eq!(r.id(Stage::Inpaint), Some("inpaint-nano"));
        // lite detector on a gpu preset pulls in its mask companion
        o.insert(Stage::Detect, "detect-ogkalu".into());
        assert_eq!(
            resolve(&c, Tier::Gpu8, &o, "ja").unwrap().id(Stage::Mask),
            Some("lgtextmask")
        );
        for (st, id) in [
            (Stage::Detect, "nope"),
            (Stage::Detect, "inpaint-lama"),
            (Stage::Ocr, "ocr-hayai"),
            (Stage::Detect, "lglayout"),
        ] {
            let mut o = Overrides::new();
            o.insert(st, id.into());
            assert!(resolve(&c, Tier::Gpu8, &o, "ja").is_err(), "{id}");
        }
    }

    #[test]
    fn choices_filter_by_preset_and_lower() {
        let c = Catalog::embedded();
        let ids = |p: Option<Tier>| -> Vec<String> {
            c.choices(Stage::Detect, p, "ja")
                .iter()
                .map(|m| m.id.clone())
                .collect()
        };
        let lite = ids(Some(Tier::Lite4));
        assert!(lite.contains(&"detect-ogkalu".into()) && !lite.contains(&"layout-h792".into()));
        assert!(
            !ids(None).contains(&"lglayout".into()),
            "companions are not offered"
        );
        let mob = ids(Some(Tier::Mobile8));
        assert!(mob.contains(&"layout-h792".into()) && mob.contains(&"layout-h1032".into()));
        assert!(!mob.contains(&"layout-h1272".into()) && !mob.contains(&"layout-highres".into()));
        let gpu = ids(Some(Tier::Gpu8));
        assert_eq!(gpu.len(), ids(None).len(), "gpu-8g allows every detector");
        // every recommendation is in its own preset's list
        for t in Tier::ALL {
            for st in PRESET_STAGES {
                let r = c.recommended(t, st, "ja").unwrap();
                assert!(c.choices(st, Some(t), "ja").iter().any(|m| m.id == r.id));
            }
        }
    }

    #[test]
    fn invalid_catalogues_are_rejected() {
        let ok = EMBEDDED;
        assert!(Catalog::parse("schema = 2\npresets = []\nmodel = []").is_err());
        assert!(Catalog::parse(&ok.replacen("sha256 = \"21cc", "sha256 = \"zzcc", 1)).is_err());
        assert!(
            Catalog::parse(&ok.replacen("id = \"layout-h792\"", "id = \"layout-h1032\"", 1))
                .is_err()
        );
        assert!(Catalog::parse(&ok.replacen("stage = \"ocr\"", "stage = \"vibes\"", 1)).is_err());
        assert!(Catalog::parse(&format!("{ok}\nunknown = 1\n")).is_err());
        assert!(Catalog::parse("not toml [").is_err());
    }

    #[test]
    fn load_falls_back_to_embedded_on_a_bad_local_copy() {
        let d = std::env::temp_dir().join(format!("sumi-cat-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        assert_eq!(Catalog::load(&d).1, "built-in");
        std::fs::write(d.join(FILE_NAME), "garbage").unwrap();
        let (c, src) = Catalog::load(&d);
        assert!(src.starts_with("built-in (ignored") && c.get("layout-h792").is_some());
        std::fs::write(d.join(FILE_NAME), EMBEDDED).unwrap();
        assert!(Catalog::load(&d).1.ends_with(FILE_NAME));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The owner's sumi.toml (S4): manual preset, ja OCR + zh translator overrides. Every language
    /// keeps a full set; an override that does not serve it falls back with a warning.
    #[test]
    fn language_overrides_fall_back_per_language() {
        let c = Catalog::embedded();
        let mut o = Overrides::new();
        o.insert(Stage::Detect, "detect-ogkalu".into());
        o.insert(Stage::Ocr, "ocr-charspot-small".into());
        o.insert(Stage::Inpaint, "inpaint-lama-int8".into());
        o.insert(Stage::Translate, "zh-translate".into());
        let ja = resolve(&c, Tier::Gpu8, &o, "ja").unwrap();
        assert_eq!(ja.id(Stage::Ocr), Some("ocr-charspot-small"));
        assert_eq!(ja.id(Stage::Translate), Some("translate"));
        assert_eq!(ja.id(Stage::Detect), Some("detect-ogkalu"));
        assert_eq!(ja.id(Stage::Inpaint), Some("inpaint-lama-int8"));
        assert_eq!(ja.fallbacks.len(), 1);
        assert_eq!(
            ja.fallbacks[0].to_string(),
            "[models] translate: zh-translate does not serve ja; using translate"
        );
        // auto loads the ja OCR and Fume (D24): same as ja
        let auto = resolve(&c, Tier::Gpu8, &o, "auto").unwrap();
        assert_eq!(auto.models, ja.models);
        assert_eq!(auto.fallbacks, ja.fallbacks);
        let zh = resolve(&c, Tier::Gpu8, &o, "zh").unwrap();
        assert_eq!(zh.id(Stage::Ocr), Some("zh-ocr"));
        assert_eq!(zh.id(Stage::Translate), Some("zh-translate"));
        assert_eq!(zh.id(Stage::Detect), Some("detect-ogkalu"));
        assert_eq!(zh.fallbacks.len(), 1);
        assert_eq!(zh.fallbacks[0].stage, Stage::Ocr);
        assert_eq!(zh.fallbacks[0].used.as_deref(), Some("zh-ocr"));
        // no overrides: no warnings for any language
        for l in ["ja", "zh", "auto"] {
            assert!(
                resolve(&c, Tier::Gpu8, &Overrides::new(), l)
                    .unwrap()
                    .fallbacks
                    .is_empty()
            );
        }
        // a non-language problem still errors
        o.insert(Stage::Ocr, "nope".into());
        assert!(resolve(&c, Tier::Gpu8, &o, "zh").is_err());
    }

    #[test]
    fn estimate_sums_the_combination() {
        let c = Catalog::embedded();
        let r = resolve(&c, Tier::Lite4, &Overrides::new(), "ja").unwrap();
        let (mb, ram, _) = estimate(&c, &r, true);
        let (mb_api, _, _) = estimate(&c, &r, false);
        assert!(mb > mb_api && ram > 0);
        assert_eq!(mb - mb_api, c.get("translate").unwrap().size_mb);
    }
}
