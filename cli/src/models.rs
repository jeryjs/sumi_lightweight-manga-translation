//! Model status, downloads and catalogue refresh for the CLI (`sumi doctor`, the TUI,
//! `sumi download-models`). Everything comes from the model catalogue: which model each stage
//! uses under the current preset and `[models]` overrides, what is installed, and where to get it.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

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

fn need_for(
    m: &Model,
    r: Option<&Resolved>,
    opts: &PipelineOptions,
    local: bool,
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
        Some(Stage::Translate) if !local => (Need::Unused, "API translator in use".into()),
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
    let local = crate::engine::local_translate(opts);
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
    local_translate: bool,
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
    let st = status(opts);
    let small_ocr = st
        .iter()
        .any(|m| m.model.id == "ocr-charspot-small" && m.present);
    st.into_iter()
        .filter(|m| m.need == Need::Required && !m.present)
        .filter(|m| !(m.model.id == "ocr-charspot-base" && small_ocr))
        .map(|m| m.model.id)
        .collect()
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

/// CLI: fetch only these ids, or everything the current settings need.
pub fn download_models(only: &[String], opts: &PipelineOptions) -> Result<()> {
    let (cat, src) = catalog();
    if let Some(k) = only.iter().find(|k| cat.get(k).is_none()) {
        let ids: Vec<&str> = cat.models.iter().map(|m| m.id.as_str()).collect();
        bail!("unknown model {k:?}; catalogue models: {}", ids.join(", "));
    }
    let models = crate::config::models_dir();
    println!("models -> {} (catalogue: {src})", models.display());
    let cancel = AtomicBool::new(false);
    let mut skipped = Vec::new();
    for s in status(opts) {
        let pick = if only.is_empty() {
            s.need != Need::Unused && !s.present
        } else {
            only.contains(&s.model.id)
        };
        if !pick {
            continue;
        }
        if !s.downloadable() {
            skipped.push(format!("{}: {}", s.model.id, export_hint(&s.model)));
            continue;
        }
        println!("[download] {} -> {}", s.model.id, s.dir.display());
        let mut last = Instant::now() - Duration::from_secs(1);
        fetch_model(&s.model, &models, &cancel, &mut |ev| match ev {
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
        })?;
        println!("[download] {}: done (sha256 verified)", s.model.id);
    }
    for s in &skipped {
        println!("[skip] {s}");
    }
    if only.is_empty() {
        println!(
            "models the current settings do not use were skipped; fetch them by id, e.g. sumi download-models zh-ocr zh-translate"
        );
    }
    Ok(())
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
        status_in(&Catalog::embedded(), &none, &Overrides::new(), opts, local)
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
