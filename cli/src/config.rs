//! Configuration: an optional `sumi.toml` at the project root (or any file passed with
//! `--config`). Every field is optional; a missing file or field falls back to the default.
//! CLI flags override the corresponding config values. The only environment variables read are
//! the standard `HF_TOKEN` (fallback for `[paths].hf_token`), NVIDIA's `CUDA_PATH`, and
//! `SUMI_LOG` / `RUST_LOG` (log level, above `[log] level`).
//!
//! ```toml
//! [paths]
//! root = "Y:/manga"            # project root holding models/, assets/, runtime/
//! models = "D:/sumi-models"   # default: <root>/models
//! ort_dylib = "..."            # default: <root>/runtime/ort/onnxruntime.dll
//! cudnn_bin = "..."            # default: <root>/runtime/nvidia/cudnn/bin
//! hf_token = "hf_..."          # optional (gated/private repos); falls back to $HF_TOKEN
//!
//! [runtime]
//! device = "auto"              # auto | cuda | cpu (default picked from detected hardware)
//! gpu_mem_mb = 0               # CUDA arena cap in MiB; 0 = no cap
//!
//! [translate]
//! backend = "local"            # local (Fume ONNX) | openai (OpenAI-compatible endpoint)
//! source = "auto"             # auto (page majority script) | ja (manga) | zh (manhua)
//! base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
//! api_key = ""
//! model = "gemini-3.5-flash-lite"
//!
//! [log]
//! level = "info"              # error|warn|info|debug|trace or per target; -q/-v/-vv, SUMI_LOG, RUST_LOG override
//!
//! [output]
//! debug = false              # also write the clean plate image
//! meta = false               # also write <stem>.json page metadata
//! ```

use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub paths: Paths,
    pub runtime: Runtime,
    pub translate: Translate,
    pub output: Output,
    pub ui: Ui,
    pub serve: Serve,
    pub models: Models,
    pub log: Log,
}

/// Model selection: a preset recommends one model per stage (model-catalog.toml); a stage set
/// here overrides it with a catalogue model id. `--tier` overrides the preset.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Models {
    /// auto | gpu-8g | gpu-4g | cpu-16g | mobile-8g | lite-4g | manual (manual = auto pick, every
    /// model offered in the selection screen)
    pub preset: String,
    pub detect: Option<String>,
    pub ocr: Option<String>,
    pub inpaint: Option<String>,
    /// local translator id; the OpenAI-compatible endpoint is `[translate] backend = "openai"`
    pub translate: Option<String>,
}

impl Default for Models {
    fn default() -> Self {
        Self {
            preset: "auto".to_string(),
            detect: None,
            ocr: None,
            inpaint: None,
            translate: None,
        }
    }
}

impl Models {
    /// Per-stage overrides for the engine.
    pub fn overrides(&self) -> sumi_engine::catalog::Overrides {
        use sumi_engine::catalog::Stage;
        [
            (Stage::Detect, &self.detect),
            (Stage::Ocr, &self.ocr),
            (Stage::Inpaint, &self.inpaint),
            (Stage::Translate, &self.translate),
        ]
        .into_iter()
        .filter_map(|(s, v)| v.clone().filter(|v| !v.is_empty()).map(|v| (s, v)))
        .collect()
    }
}

/// TUI appearance.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ui {
    /// system (terminal colours) | ai | matcha | sakura | sumi  (`--theme` overrides); the TUI and
    /// sumi serve's console share it
    pub theme: String,
}

impl Default for Ui {
    fn default() -> Self {
        Self {
            theme: "system".to_string(),
        }
    }
}

/// Logging. -q / -v / -vv, then SUMI_LOG / RUST_LOG, override level.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Log {
    /// error | warn | info | debug | trace, or per target ("warn,sumi_engine=debug,ort=error").
    /// Unset: info in the log file and the TUI, warn on stderr.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// sumi serve's console on stderr: human (themed, default) | json (one object per line).
    /// `sumi serve --log-format` overrides.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

pub const THEMES: &[&str] = &["system", "ai", "matcha", "sakura", "sumi"];

/// `sumi serve` listen address; `--host` / `--port` and env `HOST` / `PORT` override.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Serve {
    pub host: Option<String>,
    pub port: Option<u16>,
    /// show the bearer token in sumi serve's banner (default true); `sumi serve --token-hidden`
    /// overrides. Hidden, no log line carries it.
    pub show_token: Option<bool>,
}

impl Serve {
    pub fn layer(&self) -> sumi_runtime::bind::Layer {
        sumi_runtime::bind::Layer {
            host: self.host.clone(),
            port: self.port,
        }
    }
}

/// Extra files written next to each `<stem>-translated.png` (both off by default).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Output {
    /// also write the clean plate (`--debug` overrides)
    pub debug: bool,
    /// per-page JSON metadata (`--meta` overrides)
    pub meta: bool,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Paths {
    /// Project root holding `models/`, `assets/`, `runtime/`.
    /// Relative paths are resolved against the bootstrap root (exe dir with `models/`, else
    /// the crate directory).
    pub root: Option<PathBuf>,
    /// Models folder (default <root>/models; relative paths resolve against the root).
    pub models: Option<PathBuf>,
    /// ONNX Runtime DLL override (default `<root>/runtime/ort/onnxruntime.dll`).
    pub ort_dylib: Option<PathBuf>,
    /// cuDNN bin directory override (default `<root>/runtime/nvidia/cudnn/bin`).
    pub cudnn_bin: Option<PathBuf>,
    /// Optional Hugging Face token for `download-models` (falls back to the `HF_TOKEN` env var).
    pub hf_token: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Runtime {
    /// Default device: `auto` | `cuda` | `cpu` (`--device` overrides).
    pub device: String,
    /// CUDA arena memory cap in MiB (0 = no cap).
    pub gpu_mem_mb: f64,
    /// CPU threads per model session; 0 = built-in per-stage defaults (4-8)
    pub threads: usize,
    /// Replaced by [log] level: read from old files (true acts as level "info" when [log] level
    /// is unset), never written back, so saving the config migrates it.
    #[serde(skip_serializing)]
    pub verbose: Option<bool>,
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            device: "auto".to_string(),
            gpu_mem_mb: 0.0,
            threads: 0,
            verbose: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Translate {
    /// `local` (Fume ONNX) | `openai` (any OpenAI-compatible endpoint); `--backend` overrides.
    pub backend: String,
    /// source language of the pages: auto | ja (manga) | zh (manhua)  (--lang overrides)
    pub source: String,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

impl Default for Translate {
    fn default() -> Self {
        Self {
            backend: "local".to_string(),
            source: "auto".to_string(),
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".to_string(),
            api_key: String::new(),
            model: "gemini-3.5-flash-lite".to_string(),
        }
    }
}

impl Config {
    /// Parse and validate TOML text.
    pub fn parse(text: &str) -> Result<Self> {
        let cfg: Config = toml::from_str(text).context("parsing sumi.toml")?;
        if let Some(l) = &cfg.log.level {
            sumi_log::level::validate(l).context("log.level")?;
        }
        if let Some(f) = &cfg.log.format
            && !matches!(f.as_str(), "human" | "json")
        {
            bail!("log.format must be \"human\" or \"json\" (got {f:?})");
        }
        if !matches!(cfg.runtime.device.as_str(), "auto" | "cuda" | "cpu") {
            bail!(
                "runtime.device must be \"auto\", \"cuda\" or \"cpu\" (got {:?})",
                cfg.runtime.device
            );
        }
        if crate::models::preset_tier(&cfg.models.preset).is_err() {
            bail!(
                "models.preset must be one of {} (got {:?})",
                crate::models::PRESETS.join(", "),
                cfg.models.preset
            );
        }
        if !matches!(cfg.translate.backend.as_str(), "local" | "openai") {
            bail!(
                "translate.backend must be \"local\" or \"openai\" (got {:?})",
                cfg.translate.backend
            );
        }
        if !matches!(cfg.translate.source.as_str(), "auto" | "ja" | "zh") {
            bail!(
                "translate.source must be \"auto\", \"ja\" or \"zh\" (got {:?})",
                cfg.translate.source
            );
        }
        if !THEMES.contains(&cfg.ui.theme.as_str()) {
            bail!(
                "ui.theme must be one of {} (got {:?})",
                THEMES.join(", "),
                cfg.ui.theme
            );
        }
        if let Some(h) = &cfg.serve.host
            && let Err(e) = sumi_runtime::bind::check_host(h)
        {
            bail!("serve.host {h:?}: {e}");
        }
        if cfg.runtime.gpu_mem_mb < 0.0 || !cfg.runtime.gpu_mem_mb.is_finite() {
            bail!("runtime.gpu_mem_mb must be a non-negative number");
        }
        Ok(cfg)
    }

    /// Read and parse a config file (must exist).
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("in {}", path.display()))
    }
}

static CONFIG: OnceLock<Config> = OnceLock::new();
static CONFIG_FILE: OnceLock<PathBuf> = OnceLock::new();
/// models folder changed at runtime (Models dialog); outer None = use the config value
static MODELS_OVERRIDE: RwLock<Option<Option<PathBuf>>> = RwLock::new(None);

/// Root used before the config file is applied: the executable's directory when it contains
/// `models/` (relocated release layout), otherwise the crate directory at build time.
fn bootstrap_root() -> PathBuf {
    // portable install: everything lives next to the executable. Only a dev build running
    // from `<crate>/target/<profile>/` falls back to the crate directory it was built from.
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf));
    if let Some(dir) = &exe_dir {
        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let in_target = dir
            .ancestors()
            .any(|a| a.file_name().is_some_and(|n| n == "target"));
        // dev build: target/ sits in the crate or (workspace layout) in its parent
        let built_here = dir.starts_with(crate_dir)
            || crate_dir
                .parent()
                .is_some_and(|ws| dir.starts_with(ws.join("target")));
        if in_target && crate_dir.join("Cargo.toml").is_file() && built_here {
            return crate_dir.to_path_buf();
        }
        return dir.clone();
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn default_config_path() -> PathBuf {
    bootstrap_root().join("sumi.toml")
}

/// The config file in effect: `explicit` if given, else `<root>/sumi.toml` (may not exist yet).
pub fn config_path(explicit: Option<&Path>) -> PathBuf {
    explicit.map_or_else(default_config_path, Path::to_path_buf)
}

/// Load the config: `explicit` path (must exist) or `<root>/sumi.toml` when present, else
/// defaults. Idempotent; call once at startup (the CLI does).
pub fn init(explicit: Option<&Path>) -> Result<&'static Config> {
    let _ = CONFIG_FILE.set(config_path(explicit));
    if let Some(c) = CONFIG.get() {
        return Ok(c);
    }
    let cfg = match explicit {
        Some(p) => Config::load(p)?,
        None => {
            let p = default_config_path();
            if p.is_file() {
                Config::load(&p)?
            } else {
                Config::default()
            }
        }
    };
    let _ = CONFIG.set(cfg);
    Ok(CONFIG.get().expect("config was just set"))
}

/// The active configuration; lazily loads `<root>/sumi.toml` if `init` was not called.
pub fn get() -> &'static Config {
    CONFIG.get_or_init(|| {
        let p = default_config_path();
        if p.is_file() {
            match Config::load(&p) {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!(error = %format!("{e:#}"), "ignoring invalid config");
                    Config::default()
                }
            }
        } else {
            Config::default()
        }
    })
}

impl Config {
    /// [log] level, or "info" for a legacy runtime.verbose = true.
    pub fn log_level(&self) -> Option<&str> {
        self.log
            .level
            .as_deref()
            .or((self.runtime.verbose == Some(true)).then_some("info"))
    }
}

/// Folder of the log file (sumi.log): <root>/data/logs.
pub fn log_dir() -> PathBuf {
    project_root().join("data").join("logs")
}

/// Resolved project root (`[paths].root`, relative paths resolved against the bootstrap root).
pub fn project_root() -> PathBuf {
    match &get().paths.root {
        Some(r) if r.is_absolute() => r.clone(),
        Some(r) => bootstrap_root().join(r),
        None => bootstrap_root(),
    }
}

/// Folder holding the model sub-folders: [paths].models (relative to the root), else <root>/models.
pub fn models_dir() -> PathBuf {
    let over = MODELS_OVERRIDE.read().ok().and_then(|g| g.clone());
    let p = match over {
        Some(o) => o,
        None => get().paths.models.clone(),
    };
    match p {
        Some(r) if r.is_absolute() => r,
        Some(r) => project_root().join(r),
        None => project_root().join("models"),
    }
}

/// Selection saved in this session (TUI); None = the config file values.
static SELECTION: RwLock<Option<(Models, Translate)>> = RwLock::new(None);

/// [models] in effect (the saved TUI selection, else the config file).
pub fn models_settings() -> Models {
    SELECTION
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|s| s.0.clone()))
        .unwrap_or_else(|| get().models.clone())
}

/// [translate] in effect (the saved TUI selection, else the config file).
pub fn translate_cfg() -> Translate {
    SELECTION
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|s| s.1.clone()))
        .unwrap_or_else(|| get().translate.clone())
}

/// Persist [models] and [translate] to the active config file and apply them now.
pub fn save_selection(models: Models, translate: Translate) -> Result<PathBuf> {
    let path = CONFIG_FILE
        .get()
        .cloned()
        .unwrap_or_else(default_config_path);
    let mut cfg = if path.is_file() {
        Config::load(&path)?
    } else {
        get().clone()
    };
    cfg.models = models.clone();
    cfg.translate = translate.clone();
    let body = toml::to_string_pretty(&cfg).context("serialising config")?;
    Config::parse(&body)?;
    std::fs::write(
        &path,
        format!(
            "# sumi configuration

{body}"
        ),
    )
    .with_context(|| format!("writing {}", path.display()))?;
    if let Ok(mut g) = SELECTION.write() {
        *g = Some((models, translate));
    }
    Ok(path)
}

/// Persist [paths].models (None = default) to the active config file and apply it now.
pub fn save_models_dir(dir: Option<&Path>) -> Result<PathBuf> {
    let path = CONFIG_FILE
        .get()
        .cloned()
        .unwrap_or_else(default_config_path);
    let mut cfg = if path.is_file() {
        Config::load(&path)?
    } else {
        get().clone()
    };
    cfg.paths.models = dir.map(Path::to_path_buf);
    let body = toml::to_string_pretty(&cfg).context("serialising config")?;
    Config::parse(&body)?;
    std::fs::write(&path, format!("# sumi configuration\n\n{body}"))
        .with_context(|| format!("writing {}", path.display()))?;
    if let Ok(mut g) = MODELS_OVERRIDE.write() {
        *g = Some(cfg.paths.models.clone());
    }
    Ok(path)
}

/// Runtime settings from this config, read on each use (so `--verbose` and `--config` apply).
pub fn runtime_settings() -> sumi_runtime::runtime::RuntimeSettings {
    let c = get();
    sumi_runtime::runtime::RuntimeSettings {
        root: project_root(),
        ort_dylib: c.paths.ort_dylib.clone(),
        cudnn_bin: c.paths.cudnn_bin.clone(),
        gpu_mem_mb: c.runtime.gpu_mem_mb,
        threads: c.runtime.threads,
    }
}

/// Translator settings from `[translate]` + the models folder. An empty `api_key` falls back to
/// `$GEMINI_API_KEY` / `$GOOGLE_API_KEY`.
pub fn translate_settings() -> sumi_translate::TranslateSettings {
    let t = &translate_cfg();
    let env = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
    sumi_translate::TranslateSettings {
        models_dir: models_dir(),
        openai: sumi_translate::OpenAiSettings {
            base_url: t.base_url.clone(),
            api_key: Some(t.api_key.clone())
                .filter(|s| !s.is_empty())
                .or_else(|| env("GEMINI_API_KEY"))
                .or_else(|| env("GOOGLE_API_KEY")),
            model: Some(t.model.clone()).filter(|s| !s.is_empty()),
            timeout: std::time::Duration::from_secs(120),
        },
    }
}

/// Point sumi-runtime at this config. Called first thing in `main`.
pub fn install_runtime_settings() {
    sumi_runtime::runtime::set_settings_source(runtime_settings);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_offline_auto() {
        let c = Config::parse("").unwrap();
        assert_eq!(c.runtime.device, "auto");
        assert_eq!(c.translate.backend, "local");
        assert_eq!(c.translate.model, "gemini-3.5-flash-lite");
        assert_eq!(
            c.translate.base_url,
            "https://generativelanguage.googleapis.com/v1beta/openai"
        );
        assert!(c.log.level.is_none());
        assert_eq!(c.runtime.gpu_mem_mb, 0.0);
        assert!(c.paths.root.is_none());
        assert!(!c.output.debug && !c.output.meta);
    }

    #[test]
    fn parses_all_sections() {
        let c = Config::parse(
            r#"
            [paths]
            root = "D:/manga"
            cudnn_bin = "D:/cudnn"
            hf_token = "hf_x"

            [runtime]
            device = "cuda"
            gpu_mem_mb = 8192

            [log]
            level = "warn,sumi_engine=debug"

            [translate]
            backend = "openai"
            base_url = "http://localhost:11434/v1"
            api_key = "k"
            model = "qwen3"
            "#,
        )
        .unwrap();
        assert_eq!(c.paths.root.as_deref(), Some(Path::new("D:/manga")));
        assert_eq!(c.paths.cudnn_bin.as_deref(), Some(Path::new("D:/cudnn")));
        assert_eq!(c.paths.hf_token.as_deref(), Some("hf_x"));
        assert_eq!(c.runtime.device, "cuda");
        assert_eq!(c.runtime.gpu_mem_mb, 8192.0);
        assert_eq!(c.log.level.as_deref(), Some("warn,sumi_engine=debug"));
        assert_eq!(c.translate.backend, "openai");
        assert_eq!(c.translate.model, "qwen3");
    }

    #[test]
    fn rejects_unknown_keys_and_bad_values() {
        assert!(Config::parse("[runtime]\ndevice = \"tpu\"").is_err());
        assert!(Config::parse("[translate]\nbackend = \"deepl\"").is_err());
        assert!(Config::parse("[runtime]\ngpu_mem_mb = -1").is_err());
        assert!(Config::parse("unknown_key = 1").is_err());
        assert!(Config::parse("[ui]\ntheme = \"neon\"").is_err());
        assert!(Config::parse("[log]\nformat = \"xml\"").is_err());
        assert_eq!(
            Config::parse("[log]\nformat = \"json\"")
                .unwrap()
                .log
                .format
                .as_deref(),
            Some("json")
        );
        assert_eq!(
            Config::parse("[ui]\ntheme = \"matcha\"").unwrap().ui.theme,
            "matcha"
        );
        assert!(Config::parse("[runtime]\nnot_a_field = true").is_err());
        // legacy key: read, mapped to a level, dropped on save
        let c = Config::parse("[runtime]\nverbose = true").unwrap();
        assert_eq!(c.log_level(), Some("info"));
        assert!(!toml::to_string(&c).unwrap().contains("verbose"));
        let c = Config::parse("[runtime]\nverbose = true\n[log]\nlevel = \"warn\"").unwrap();
        assert_eq!(c.log_level(), Some("warn"));
        assert_eq!(
            Config::parse("[runtime]\nverbose = false")
                .unwrap()
                .log_level(),
            None
        );
        assert!(Config::parse("[log]\nlevel = \"loud\"").is_err());
        assert!(Config::parse("[log]\nlevel = \"warn,ort=error\"").is_ok());
        let s = Config::parse("[serve]\nhost = \"0.0.0.0\"\nport = 5031")
            .unwrap()
            .serve;
        assert_eq!((s.host.as_deref(), s.port), (Some("0.0.0.0"), Some(5031)));
        assert!(Config::parse("[serve]\nhost = \"0.0.0.0:80\"").is_err());
        assert!(Config::parse("[serve]\nport = 70000").is_err());
        assert!(Config::parse("[serve]\nbind = \"x\"").is_err());
        assert_eq!(
            Config::parse("[serve]\nshow_token = false")
                .unwrap()
                .serve
                .show_token,
            Some(false)
        );
        assert_eq!(
            Config::parse("").unwrap().serve.layer(),
            sumi_runtime::bind::Layer::default()
        );
    }
}
