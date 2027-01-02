//! Model status, downloads and catalogue refresh for the CLI (`sumi doctor`, the TUI,
//! `sumi download-models`). Everything comes from the model catalogue: which model each stage
//! uses under the current preset and `[models]` overrides, what is installed, and where to get it.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};
use sumi_engine::Tier;
use sumi_engine::catalog::{self, Catalog, Model, Overrides, Resolved, Stage};
pub use sumi_engine::models::ocr_dir;
pub use sumi_runtime::models::{DlEvent, FileSpec, fetch, human};

use crate::engine::PipelineOptions;

/// Latest release of the Sumi CLI; its `model-catalog.toml` asset is the published catalogue.
pub const RELEASE_API: &str =
    "https://api.github.com/repos/jeryjs/sumi_lightweight-manga-translation/releases/latest";

/// Presets offered for selection (`auto` = picked from free VRAM/RAM, `manual` = auto + every
/// model listed regardless of preset).
pub const PRESETS: &[&str] = &[
    "auto",
    "gpu-8g",
    "gpu-4g",
    "cpu-16g",
    "mobile-8g",
    "lite-4g",
    "manual",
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

/// The catalogue in effect (refreshed copy in the models folder, else built in) and its origin.
pub fn catalog() -> (Catalog, String) {
    Catalog::load(&crate::config::models_dir())
}

/// `auto`/`manual` -> None, else the fixed preset.
pub fn preset_tier(preset: &str) -> Result<Option<Tier>> {
    match preset {
        "auto" | "manual" => Ok(None),
        p => Tier::parse(p).map_err(anyhow::Error::msg),
    }
}

/// The automatic pick for this machine (computed once: it probes nvidia-smi and free RAM).
pub fn auto_pick() -> (Tier, String) {
    static PICK: OnceLock<(Tier, String)> = OnceLock::new();
    PICK.get_or_init(|| {
        let gpu = crate::config::get().runtime.device != "cpu"
            && sumi_runtime::runtime::cuda_runtime_present();
        sumi_engine::tier::pick(
            gpu,
            if gpu {
                sumi_engine::stages::free_vram_mib()
            } else {
                None
            },
            if gpu {
                sumi_engine::stages::total_vram_mib()
            } else {
                None
            },
            sumi_engine::tier::free_ram_mib(),
            sumi_engine::tier::total_ram_mib(),
        )
    })
    .clone()
}

/// The preset the settings resolve to, and why.
pub fn preset(opts: &PipelineOptions) -> (Tier, String) {
    match preset_tier(&opts.tier) {
        Ok(Some(t)) => (t, "configured".into()),
        _ => auto_pick(),
    }
}

/// `[models]` per-stage overrides from sumi.toml.
pub fn overrides() -> Overrides {
    crate::config::models_settings().overrides()
}

/// The model per stage under the current settings.
pub fn resolved(cat: &Catalog, opts: &PipelineOptions) -> Result<Resolved> {
    catalog::resolve(cat, preset(opts).0, &overrides(), &opts.lang)
}

/// One line per `[models]` override set aside for the chosen language (S4); empty when the
/// overrides all serve it.
pub fn warnings(opts: &PipelineOptions) -> Vec<String> {
    let (cat, _) = catalog();
    resolved(&cat, opts)
        .map(|r| r.fallbacks.iter().map(ToString::to_string).collect())
        .unwrap_or_default()
}

/// Why the model selection cannot be used (an unknown, wrong-stage, unsupported or companion id
/// in `[models]`); None = usable. Language mismatches are [warnings], never errors.
pub fn selection_error(opts: &PipelineOptions) -> Option<String> {
    let (cat, _) = catalog();
    resolved(&cat, opts).err().map(|e| format!("{e:#}"))
}

/// Folder of catalogue model `id` (catalogue in effect).
pub fn dir_of(cat: &Catalog, id: &str) -> PathBuf {
    let models = crate::config::models_dir();
    cat.get(id)
        .map_or_else(|| models.join(id), |m| m.path(&models))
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
    pub model: Model,
    pub need: Need,
    pub why: String,
    pub present: bool,
    pub dir: PathBuf,
}

impl ModelStatus {
    /// Can be fetched (Sumi re-exports are produced by scripts/export-tier.py instead).
    pub fn downloadable(&self) -> bool {
        !self.model.urls.is_empty()
    }
}

/// How the translate stage is served: an endpoint, the local model required, or (lite-4g /
/// mobile-8g without an explicit "local" route, D50) the local model optional.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalTr {
    Endpoint,
    Required,
    OptIn,
}

impl LocalTr {
    pub fn of(local: bool, low: bool, opt_in: bool) -> Self {
        match (local, low && !opt_in) {
            (false, _) => LocalTr::Endpoint,
            (true, true) => LocalTr::OptIn,
            (true, false) => LocalTr::Required,
        }
    }
}

fn need_for(
    m: &Model,
    r: Option<&Resolved>,
    opts: &PipelineOptions,
    local: LocalTr,
) -> (Need, String) {
    let Some(r) = r else {
        return (Need::Unused, "model selection invalid".into());
    };
    let active = r
        .models
        .iter()
        .find(|(_, id)| **id == m.id)
        .map(|(s, _)| *s);
    match active {
        Some(Stage::Translate) if local == LocalTr::Endpoint => {
            (Need::Unused, "API translator in use".into())
        }
        Some(Stage::Translate) if local == LocalTr::OptIn => (
            Need::Optional,
            format!(
                "offline translator, opt-in on {}: the default is an endpoint profile",
                r.preset.as_str()
            ),
        ),
        Some(st) => (
            Need::Required,
            format!("{} for {}", st.as_str(), r.preset.as_str()),
        ),
        None if m.id == "lglayout" && r.id(Stage::Detect) == Some("detect-ogkalu") => (
            Need::Required,
            "bubbles + panels for the lite detector".into(),
        ),
        None if m.id == "inpaint-lama-int8"
            && r.id(Stage::Inpaint) != Some("inpaint-lama-int8") =>
        {
            (
                Need::Optional,
                "inpaint fallback when VRAM is tight or nano is missing".into(),
            )
        }
        None if m.id == "ocr-charspot-small" && r.id(Stage::Ocr) == Some("ocr-charspot-base") => (
            Need::Optional,
            "used when ocr-charspot-base is missing".into(),
        ),
        None if m.has_tag("routed") && m.has_tag(opts.lang.split('-').next().unwrap_or("")) => {
            (Need::Required, format!("OCR for {} pages", opts.lang))
        }
        None if m.has_tag("routed") => (
            Need::Optional,
            format!(
                "OCR for pages in {}",
                m.lang.as_deref().unwrap_or("its language")
            ),
        ),
        None if !m.wired() => (
            Need::Unused,
            "catalogued alternate, not supported yet".into(),
        ),
        None if !m.serves_lang(&opts.lang) => (Need::Unused, "other source language".into()),
        None => (Need::Unused, "not selected".into()),
    }
}

/// Every catalogue model with its need under `opts` and whether it is installed.
pub fn status(opts: &PipelineOptions) -> Vec<ModelStatus> {
    let (cat, _) = catalog();
    let local = LocalTr::of(
        crate::engine::local_translate(opts),
        crate::engine::low_tier(opts),
        crate::engine::local_opt_in(opts),
    );
    status_in(
        &cat,
        &crate::config::models_dir(),
        &overrides(),
        opts,
        local,
    )
}

/// [status] for an explicit catalogue, models folder and per-stage overrides (no config read).
pub fn status_in(
    cat: &Catalog,
    models: &std::path::Path,
    ov: &Overrides,
    opts: &PipelineOptions,
    local_translate: LocalTr,
) -> Vec<ModelStatus> {
    let r = catalog::resolve(cat, preset(opts).0, ov, &opts.lang).ok();
    cat.models
        .iter()
        .map(|m| {
            let (need, why) = need_for(m, r.as_ref(), opts, local_translate);
            ModelStatus {
                present: m.installed(models),
                dir: m.path(models),
                model: m.clone(),
                need,
                why,
            }
        })
        .collect()
}

/// Ids of required models that are not installed.
pub fn missing_required(opts: &PipelineOptions) -> Vec<String> {
    missing_required_in(&status(opts))
}

fn missing_required_in(st: &[ModelStatus]) -> Vec<String> {
    let small_ocr = st
        .iter()
        .any(|m| m.model.id == "ocr-charspot-small" && m.present);
    st.iter()
        .filter(|m| m.need == Need::Required && !m.present)
        .filter(|m| !(m.model.id == "ocr-charspot-base" && small_ocr))
        .map(|m| m.model.id.clone())
        .collect()
}

/// Delete a catalogue model's files under `models` (only the catalogued files, then the
/// folder if it is left empty). Returns the bytes freed.
pub fn delete_model(m: &Model, models: &Path) -> Result<u64> {
    let dir = m.path(models);
    let mut freed = 0;
    for f in &m.files {
        let p = dir.join(&f.path);
        if let Ok(md) = std::fs::metadata(&p) {
            std::fs::remove_file(&p).with_context(|| format!("deleting {}", p.display()))?;
            freed += md.len();
        }
    }
    // a file's own sub-folders, then the model folder, only when empty
    let mut subdirs: Vec<PathBuf> = m
        .files
        .iter()
        .filter_map(|f| dir.join(&f.path).parent().map(Path::to_path_buf))
        .filter(|p| p != &dir && p.starts_with(&dir))
        .collect();
    subdirs.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    subdirs.dedup();
    for d in subdirs.iter().chain(std::iter::once(&dir)) {
        let _ = std::fs::remove_dir(d);
    }
    Ok(freed)
}

/// Why nothing can translate (lite-4g / mobile-8g with no endpoint profile and the opt-in local
/// model not installed, D50); None when a translator is available.
pub fn translator_gap(opts: &PipelineOptions) -> Option<String> {
    let st = status(opts);
    gap_in(&st, &opts.tier)
}

fn gap_in(st: &[ModelStatus], tier: &str) -> Option<String> {
    let m = st.iter().find(|m| {
        m.model.stage == Stage::Translate && m.need == Need::Optional && m.why.contains("opt-in")
    })?;
    (!m.present).then(|| {
        format!(
            "no translator: on {} the default is an endpoint (add one in the TUI Translator, t), \
             or install the offline one: sumi download-models {}",
            if tier.is_empty() { "this tier" } else { tier },
            m.model.id
        )
    })
}

/// How to get a model that has no download URL.
pub fn export_hint(m: &Model) -> String {
    match &m.export {
        Some(e) => format!(
            "produce it with `python {} {} <koharu-highres.safetensors> <models dir>` (source sha256 {}…)",
            e.script,
            e.side,
            &e.source_sha256[..12]
        ),
        None => "no download URL in the catalogue".into(),
    }
}

/// Download one model into its folder (sizes + sha256 checked).
pub fn fetch_model(
    m: &Model,
    models: &Path,
    cancel: &AtomicBool,
    on: &mut dyn FnMut(DlEvent),
) -> Result<()> {
    if m.urls.is_empty() {
        bail!("{}: {}", m.id, export_hint(m));
    }
    let files: Vec<FileSpec<'_>> = m
        .files
        .iter()
        .map(|f| FileSpec {
            path: &f.path,
            bytes: f.bytes,
            sha256: &f.sha256,
        })
        .collect();
    fetch(
        &m.id,
        &m.urls,
        &files,
        &m.path(models),
        hf_token().as_deref(),
        cancel,
        on,
    )
}

/// Download the catalogue of the latest release and replace the local copy. The new file must
/// parse and validate first; on any failure the current catalogue stays. Returns a summary.
pub fn refresh_catalog() -> Result<String> {
    let rel: serde_json::Value = serde_json::from_str(
        &sumi_runtime::models::get_text(RELEASE_API).context("fetching the latest release")?,
    )
    .context("parsing release metadata")?;
    let tag = rel["tag_name"].as_str().unwrap_or("?").to_string();
    let url = rel["assets"]
        .as_array()
        .and_then(|a| {
            a.iter()
                .find(|x| x["name"].as_str() == Some(catalog::FILE_NAME))
        })
        .and_then(|x| x["browser_download_url"].as_str())
        .with_context(|| format!("release {tag} has no {} asset", catalog::FILE_NAME))?
        .to_string();
    let text = sumi_runtime::models::get_text(&url)?;
    let n = install_catalog(&text, &crate::config::models_dir())
        .with_context(|| format!("catalogue of {tag} rejected"))?;
    Ok(format!("model list updated from {tag}: {n} models"))
}

/// Validate `text` and atomically replace `<models>/model-catalog.toml`; returns the model count.
pub fn install_catalog(text: &str, models: &Path) -> Result<usize> {
    let cat = Catalog::parse(text)?;
    std::fs::create_dir_all(models)?;
    let dest = models.join(catalog::FILE_NAME);
    let tmp = models.join(format!("{}.part", catalog::FILE_NAME));
    std::fs::write(&tmp, text).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, &dest).with_context(|| format!("replacing {}", dest.display()))?;
    Ok(cat.models.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The built-in catalogue, no overrides, nothing installed: independent of the machine's
    /// sumi.toml and models folder.
    fn st(opts: &PipelineOptions) -> Vec<ModelStatus> {
        st_with(opts, true)
    }

    fn st_with(opts: &PipelineOptions, local: bool) -> Vec<ModelStatus> {
        let none = std::env::temp_dir().join("sumi-no-models");
        let l = if local {
            LocalTr::Required
        } else {
            LocalTr::Endpoint
        };
        status_in(&Catalog::embedded(), &none, &Overrides::new(), opts, l)
    }

    #[test]
    fn low_tiers_make_the_local_translator_opt_in() {
        let none = std::env::temp_dir().join("sumi-no-models");
        for tier in ["lite-4g", "mobile-8g", "gpu-8g", "cpu-16g"] {
            let opts = PipelineOptions {
                tier: tier.into(),
                ..Default::default()
            };
            let low = crate::models::preset(&opts).0.low_mem();
            let l = LocalTr::of(true, low, false);
            let st = status_in(&Catalog::embedded(), &none, &Overrides::new(), &opts, l);
            let tr = st.iter().find(|m| m.model.id == "translate").unwrap();
            if low {
                assert_eq!(tr.need, Need::Optional, "{tier}: {}", tr.why);
                assert!(
                    gap_in(&st, tier)
                        .unwrap()
                        .contains("download-models translate")
                );
                assert!(!missing_required_in(&st).contains(&"translate".to_string()));
            } else {
                assert_eq!(tr.need, Need::Required, "{tier}");
                assert_eq!(gap_in(&st, tier), None);
            }
            // an explicit local route (opt-in) makes it required again
            let st = status_in(
                &Catalog::embedded(),
                &none,
                &Overrides::new(),
                &opts,
                LocalTr::of(true, low, true),
            );
            let tr = st.iter().find(|m| m.model.id == "translate").unwrap();
            assert_eq!(tr.need, Need::Required, "{tier} opt-in");
        }
    }

    fn need_of(opts: &PipelineOptions, id: &str) -> Need {
        st(opts)
            .into_iter()
            .find(|m| m.model.id == id)
            .unwrap()
            .need
    }

    #[test]
    fn presets_mark_their_models_required() {
        let mut opts = PipelineOptions {
            lang: "ja".into(),
            tier: "mobile-8g".into(),
            ..Default::default()
        };
        assert_eq!(need_of(&opts, "layout-h792"), Need::Required);
        assert_eq!(need_of(&opts, "inpaint-nano"), Need::Required);
        assert_eq!(need_of(&opts, "layout-highres"), Need::Unused);
        assert_eq!(need_of(&opts, "inpaint-lama-int8"), Need::Optional);
        opts.tier = "lite-4g".into();
        assert_eq!(need_of(&opts, "lglayout"), Need::Required);
        assert_eq!(need_of(&opts, "lgtextmask"), Need::Required);
        opts.tier = "gpu-8g".into();
        assert_eq!(need_of(&opts, "layout-highres"), Need::Required);
        assert_eq!(need_of(&opts, "ocr-hayai"), Need::Unused);
    }

    #[test]
    fn zh_route_needs_paddle_and_opus_not_charspot_or_fume() {
        let opts = PipelineOptions {
            lang: "zh".into(),
            tier: "gpu-8g".into(),
            ..Default::default()
        };
        let req = |o: &PipelineOptions| -> Vec<String> {
            st(o)
                .into_iter()
                .filter(|m| m.need == Need::Required)
                .map(|m| m.model.id)
                .collect()
        };
        let r = req(&opts);
        assert!(r.contains(&"zh-ocr".into()) && r.contains(&"zh-translate".into()));
        assert!(!r.contains(&"ocr-charspot-base".into()) && !r.contains(&"translate".into()));
        let remote: Vec<String> = st_with(&opts, false)
            .into_iter()
            .filter(|m| m.need == Need::Required)
            .map(|m| m.model.id)
            .collect();
        assert!(!remote.contains(&"zh-translate".into()));
    }

    #[test]
    fn install_catalog_validates_before_replacing() {
        let d = std::env::temp_dir().join(format!("sumi-cli-cat-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let n = install_catalog(catalog::EMBEDDED, &d).unwrap();
        assert!(n >= 18);
        let before = std::fs::read_to_string(d.join(catalog::FILE_NAME)).unwrap();
        assert!(install_catalog("schema = 1\npresets = []\nmodel = []", &d).is_err());
        assert!(install_catalog("<html>rate limited</html>", &d).is_err());
        assert_eq!(
            std::fs::read_to_string(d.join(catalog::FILE_NAME)).unwrap(),
            before,
            "old copy kept"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn presets_parse() {
        for p in PRESETS {
            assert!(preset_tier(p).is_ok(), "{p}");
        }
        assert!(preset_tier("phone").is_err());
    }
}
