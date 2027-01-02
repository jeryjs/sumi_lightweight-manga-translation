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
//! source = "auto"             # auto (page majority script) | ja | zh | ko | es | fr | pt | ru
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

use std::collections::BTreeMap;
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
            theme: "sumi".to_string(),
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

/// `[translate]`: source language, per-language routing and named endpoint profiles (D40/U6).
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Translate {
    /// source language of the pages: auto | ja | zh | ko | es | fr | pt | ru  (--lang overrides)
    pub source: String,
    /// page language -> "local" or a profile name
    pub route: Route,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub profiles: BTreeMap<String, Profile>,
    /// custom instructions for endpoint translators, max 2000 chars (D43); the server default for
    /// options.instructions
    #[serde(skip_serializing_if = "String::is_empty")]
    pub instructions: String,
    /// send the current page image to endpoint translators that accept images (D44; not
    /// recommended); the server default for options.vision
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub vision: bool,
    // pre-U6 flat endpoint keys: read from old files, never written back (see [`Config::parse`])
    #[serde(skip_serializing)]
    backend: Option<String>,
    #[serde(skip_serializing)]
    base_url: Option<String>,
    #[serde(skip_serializing)]
    api_key: Option<String>,
    #[serde(skip_serializing)]
    model: Option<String>,
}

impl Default for Translate {
    fn default() -> Self {
        Self {
            source: "auto".to_string(),
            route: Route::default(),
            profiles: BTreeMap::new(),
            instructions: String::new(),
            vision: false,
            backend: None,
            base_url: None,
            api_key: None,
            model: None,
        }
    }
}

/// `[translate.route]`: "local" or a profile name per page language; unset = `default`, else local.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Route {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ja: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zh: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ko: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub es: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fr: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ru: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
}

impl Route {
    /// Page languages with their own route key (`default` serves the rest).
    pub const LANGS: [&'static str; 7] = ["ja", "zh", "ko", "es", "fr", "pt", "ru"];

    /// The route of a key ("ja" … "ru" or "default") as written.
    pub fn get(&self, key: &str) -> Option<&str> {
        match key {
            "ja" => self.ja.as_deref(),
            "zh" => self.zh.as_deref(),
            "ko" => self.ko.as_deref(),
            "es" => self.es.as_deref(),
            "fr" => self.fr.as_deref(),
            "pt" => self.pt.as_deref(),
            "ru" => self.ru.as_deref(),
            "default" => self.default.as_deref(),
            _ => None,
        }
    }

    /// Every (key, value) that is set.
    pub fn entries(&self) -> Vec<(&'static str, &str)> {
        Self::LANGS
            .iter()
            .copied()
            .chain(["default"])
            .filter_map(|k| self.get(k).map(|v| (k, v)))
            .collect()
    }
}

/// `[translate.profiles.<name>]`: one OpenAI-compatible endpoint. The key comes from exactly
/// one source: `api_key_ref` (OS keyring, the default), `api_key_env`, or plaintext `api_key`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Profile {
    /// gemini | openai | openrouter | local | custom (sumi_translate::profile::PRESETS)
    pub preset: String,
    pub base_url: String,
    pub model: String,
    /// "keyring:sumi/<profile>"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_ref: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// plaintext key: only by explicit choice (the TUI warns)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// lowest (default) | off | provider (D43)
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reasoning: String,
    /// auto (default) | yes | no: does the model accept page images (D43)
    #[serde(skip_serializing_if = "String::is_empty")]
    pub vision: String,
    /// call shapes the endpoint rejected (written by sumi, D43); reset when base_url/model change
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negotiated: Option<sumi_translate::Negotiated>,
}

/// Where a profile's key lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeySource {
    Keyring(String),
    Env(String),
    Plain(String),
    None,
}

impl Profile {
    pub fn key_source(&self) -> KeySource {
        if let Some(r) = self.api_key_ref.as_deref().filter(|s| !s.is_empty()) {
            KeySource::Keyring(r.to_string())
        } else if let Some(e) = self.api_key_env.as_deref().filter(|s| !s.is_empty()) {
            KeySource::Env(e.to_string())
        } else if let Some(k) = self.api_key.as_deref().filter(|s| !s.is_empty()) {
            KeySource::Plain(k.to_string())
        } else {
            KeySource::None
        }
    }
}

impl Translate {
    /// Target per routed language ("ja", "zh", "default"); unset ones are omitted.
    pub fn routes(&self) -> sumi_translate::Routes {
        use sumi_translate::Target;
        let mut r = sumi_translate::Routes::default();
        for l in Route::LANGS {
            if let Some(v) = self.route.get(l) {
                r.by_lang.insert(l.to_string(), Target::parse(v));
            }
        }
        r.default = self.route.default.as_deref().map(Target::parse);
        r
    }

    /// Routes on a tier: on lite-4g / mobile-8g (`low`) a language without an explicit route
    /// goes to the first endpoint profile (D50: the external translator is the default there,
    /// local Fume is opt-in by routing to "local"). Other tiers: [Self::routes].
    pub fn routes_for(&self, low: bool) -> sumi_translate::Routes {
        let mut r = self.routes();
        if low
            && r.default.is_none()
            && let Some(name) = self.profiles.keys().next()
        {
            r.default = Some(sumi_translate::Target::Profile(name.clone()));
        }
        r
    }

    /// Some route names "local" explicitly (the opt-in to the offline translator on low tiers).
    pub fn local_opt_in(&self) -> bool {
        self.route.entries().into_iter().any(|(_, v)| {
            matches!(
                sumi_translate::Target::parse(v),
                sumi_translate::Target::Local
            )
        })
    }

    /// The target a language is routed to, as written ("local" or a profile name).
    pub fn target(&self, lang: &str) -> String {
        self.routes().target(lang).as_str().to_string()
    }

    /// Move pre-U6 flat keys into a profile named `endpoint` (plaintext key stays plaintext);
    /// `backend = "openai"` routes every language to it.
    fn migrate(&mut self) {
        let (b, u, k, m) = (
            self.backend.take(),
            self.base_url.take(),
            self.api_key.take(),
            self.model.take(),
        );
        if u.is_none() && k.is_none() && m.is_none() && b.as_deref() != Some("openai") {
            return;
        }
        let url = u.unwrap_or_else(|| sumi_translate::profile::preset("gemini").unwrap().1.into());
        let preset = sumi_translate::profile::PRESETS
            .iter()
            .find(|p| !p.2.is_empty() && url.trim_end_matches('/') == p.2)
            .map_or("custom", |p| p.0);
        self.profiles.entry("endpoint".into()).or_insert(Profile {
            preset: preset.into(),
            base_url: url,
            model: m.unwrap_or_else(|| "gemini-3.5-flash-lite".into()),
            api_key: k.filter(|k| !k.is_empty()),
            ..Profile::default()
        });
        if b.as_deref() == Some("openai") && self.route == Route::default() {
            self.route.default = Some("endpoint".into());
        }
    }
}

impl Config {
    /// Parse and validate TOML text.
    pub fn parse(text: &str) -> Result<Self> {
        let mut cfg: Config = toml::from_str(text).context("parsing sumi.toml")?;
        if let Some(b) = &cfg.translate.backend
            && !matches!(b.as_str(), "local" | "openai")
        {
            bail!("translate.backend must be \"local\" or \"openai\" (got {b:?})");
        }
        cfg.translate.migrate();
        check_translate(&cfg.translate)?;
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
        if !matches!(
            cfg.translate.source.as_str(),
            "auto" | "ja" | "zh" | "ko" | "es" | "fr" | "pt" | "ru"
        ) {
            bail!(
                "translate.source must be auto, ja, zh, ko, es, fr, pt or ru (got {:?})",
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

/// Validate `[translate]`: routes name existing profiles, profile names, presets and one key
/// source per profile.
pub fn check_translate(t: &Translate) -> Result<()> {
    for (name, target) in t.route.entries() {
        if target != "local" && !t.profiles.contains_key(target) {
            bail!("translate.route.{name} = {target:?}: no [translate.profiles.{target}]");
        }
    }
    for (n, p) in &t.profiles {
        if n.is_empty()
            || n == "local"
            || !n
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            bail!("translate profile name {n:?}: use letters, digits, - or _ (not \"local\")");
        }
        if sumi_translate::profile::preset(&p.preset).is_none() && !p.preset.is_empty() {
            bail!("translate.profiles.{n}.preset {:?} is unknown", p.preset);
        }
        let n_src = [
            p.api_key_ref.is_some(),
            p.api_key_env.is_some(),
            p.api_key.is_some(),
        ]
        .iter()
        .filter(|b| **b)
        .count();
        if n_src > 1 {
            bail!("translate.profiles.{n}: set only one of api_key_ref, api_key_env, api_key");
        }
        if sumi_translate::ReasoningPref::parse(&p.reasoning).is_none() {
            bail!(
                "translate.profiles.{n}.reasoning must be lowest, off or provider (got {:?})",
                p.reasoning
            );
        }
        if let Some(l) = p
            .negotiated
            .as_ref()
            .and_then(|n| n.reasoning_level.as_deref())
            .filter(|l| !sumi_translate::caps::valid_reasoning_level(l))
        {
            bail!(
                "translate.profiles.{n}.negotiated.reasoning_level must be minimal, low or omitted (got {l:?})"
            );
        }
        if sumi_translate::VisionPref::parse(&p.vision).is_none() {
            bail!(
                "translate.profiles.{n}.vision must be auto, yes or no (got {:?})",
                p.vision
            );
        }
    }
    let n = t.instructions.trim().chars().count();
    if n > sumi_translate::MAX_INSTRUCTIONS {
        bail!(
            "translate.instructions has {n} characters, at most {} are allowed",
            sumi_translate::MAX_INSTRUCTIONS
        );
    }
    Ok(())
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
        // CARGO_TARGET_DIR at build time (relative = against the workspace root)
        let custom_target = option_env!("CARGO_TARGET_DIR").map(|t| {
            let t = Path::new(t);
            match crate_dir.parent() {
                Some(ws) if t.is_relative() => ws.join(t),
                _ => t.to_path_buf(),
            }
        });
        let in_custom = custom_target.as_ref().is_some_and(|t| dir.starts_with(t));
        let in_target = in_custom
            || dir
                .ancestors()
                .any(|a| a.file_name().is_some_and(|n| n == "target"));
        // dev build: target/ sits in the crate, (workspace layout) in its parent, or CARGO_TARGET_DIR
        let built_here = in_custom
            || dir.starts_with(crate_dir)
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

/// Load the active config file (or the running config), change it, validate and write it back.
fn rewrite(change: impl FnOnce(&mut Config)) -> Result<PathBuf> {
    let path = CONFIG_FILE
        .get()
        .cloned()
        .unwrap_or_else(default_config_path);
    let mut cfg = if path.is_file() {
        Config::load(&path)?
    } else {
        get().clone()
    };
    change(&mut cfg);
    let body = toml::to_string_pretty(&cfg).context("serialising config")?;
    Config::parse(&body)?;
    std::fs::write(&path, format!("# sumi configuration\n\n{body}"))
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

fn select(change: impl FnOnce(&mut (Models, Translate))) {
    if let Ok(mut g) = SELECTION.write() {
        let mut cur = g
            .clone()
            .unwrap_or_else(|| (get().models.clone(), get().translate.clone()));
        change(&mut cur);
        *g = Some(cur);
    }
}

/// Persist [models] to the active config file and apply it now.
pub fn save_models(models: Models) -> Result<PathBuf> {
    let m = models.clone();
    let path = rewrite(|c| c.models = m)?;
    select(|s| s.0 = models);
    Ok(path)
}

/// Set (`Some`) or clear (`None` = follow `default`) `[translate.route].<key>` for each key in
/// the active config through [edit_file] (comments kept, schema and routes validated), then apply
/// the file's `[translate]` now (TUI Choose models, one row per language).
pub fn save_route(keys: &[&str], target: Option<&str>) -> Result<PathBuf> {
    let path = active_path();
    save_route_in(&path, keys, target)?;
    let t = Config::load(&path)?.translate;
    select(|s| s.1 = t);
    Ok(path)
}

pub fn save_route_in(path: &Path, keys: &[&str], target: Option<&str>) -> Result<bool> {
    edit_file(path, |doc| {
        let mut changed = false;
        for k in keys {
            match target {
                Some(v) => {
                    let route = &mut doc["translate"]["route"];
                    if route.get(k).and_then(|i| i.as_str()) != Some(v) {
                        route[k] = toml_edit::value(v);
                        changed = true;
                    }
                }
                None => {
                    let gone = doc
                        .get_mut("translate")
                        .and_then(|t| t.get_mut("route"))
                        .and_then(|r| r.as_table_like_mut())
                        .and_then(|r| r.remove(k))
                        .is_some();
                    changed |= gone;
                }
            }
        }
        Ok(changed)
    })
}

/// Persist [translate] (routes, profiles; no keyring secrets) and apply it now.
pub fn save_translate(translate: Translate) -> Result<PathBuf> {
    check_translate(&translate)?;
    let t = translate.clone();
    let path = rewrite(|c| c.translate = t)?;
    select(|s| s.1 = translate);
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
        // same rule as the engine's sessions (RuntimeConfig::from_root)
        no_intra_spin: sumi_runtime::hardware::cpu().small(),
    }
}

/// A profile's key from its source (keyring / env var / plaintext). A profile without a key
/// source on the Gemini preset falls back to `$GEMINI_API_KEY` / `$GOOGLE_API_KEY`.
pub fn resolve_key(p: &Profile) -> Result<Option<String>> {
    let env = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
    Ok(match p.key_source() {
        KeySource::Keyring(r) => Some(
            crate::secrets::get(&r)?
                .with_context(|| format!("no key stored in the OS keyring for {r}"))?,
        ),
        KeySource::Env(v) => Some(env(&v).with_context(|| format!("env var {v} is not set"))?),
        KeySource::Plain(k) => Some(k),
        KeySource::None if p.preset == "gemini" => {
            env("GEMINI_API_KEY").or_else(|| env("GOOGLE_API_KEY"))
        }
        KeySource::None => None,
    })
}

/// Endpoint settings of profile `name` with its key resolved. Negotiated call shapes come from
/// the config and every new step-down is written back ([`save_negotiated`]).
pub fn profile_settings(name: &str, p: &Profile) -> Result<sumi_translate::OpenAiSettings> {
    let owned = name.to_string();
    Ok(sumi_translate::OpenAiSettings {
        base_url: p.base_url.clone(),
        api_key: resolve_key(p)?,
        model: Some(p.model.clone()).filter(|s| !s.is_empty()),
        timeout: std::time::Duration::from_secs(120),
        caps: Default::default(),
        reasoning: sumi_translate::ReasoningPref::parse(&p.reasoning).unwrap_or_default(),
        vision: sumi_translate::VisionPref::parse(&p.vision).unwrap_or_default(),
        negotiated: p.negotiated.clone().unwrap_or_default(),
        sink: Some(sumi_translate::NegotiationSink(std::sync::Arc::new(
            move |n| {
                if let Err(e) = save_negotiated(&owned, n) {
                    tracing::warn!(profile = %owned, error = %format!("{e:#}"), "negotiated call shape not saved");
                }
            },
        ))),
    })
}

/// In-process writers of the config file (TUI, `sumi run`, `sumi serve` threads).
static WRITE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The config file writes go to: `--config`, else `<root>/sumi.toml`.
pub fn active_path() -> PathBuf {
    CONFIG_FILE
        .get()
        .cloned()
        .unwrap_or_else(default_config_path)
}

/// The one editor of sumi.toml's text (negotiated call shapes, `sumi config set/unset`):
/// `change` edits the parsed document (toml_edit keeps comments and formatting) and returns
/// whether it changed anything. Serialised in-process by a mutex and across processes by an
/// exclusive lock on `<config>.lock`; the file is re-read under the lock, the result must pass
/// [`Config::parse`], and it replaces the file atomically. A missing file starts empty.
/// Ok(true) = written.
pub fn edit_file(
    path: &Path,
    change: impl FnOnce(&mut toml_edit::DocumentMut) -> Result<bool>,
) -> Result<bool> {
    let _g = WRITE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let lock_path = path.with_extension("toml.lock");
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .with_context(|| format!("opening {}", lock_path.display()))?;
    lock.lock().context("locking the config")?;
    let r = edit_unlocked(path, change);
    let _ = lock.unlock();
    r
}

/// [`edit_file`] without the locks (callers hold them, or tests own the file).
fn edit_unlocked(
    path: &Path,
    change: impl FnOnce(&mut toml_edit::DocumentMut) -> Result<bool>,
) -> Result<bool> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut doc: toml_edit::DocumentMut = text
        .parse()
        .with_context(|| format!("parsing {}", path.display()))?;
    if !change(&mut doc)? {
        return Ok(false);
    }
    let out = doc.to_string();
    if out == text {
        return Ok(false);
    }
    Config::parse(&out)?;
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, &out).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))?;
    Ok(true)
}

/// Persist `[translate.profiles.<name>.negotiated]` through [`edit_file`]: only that sub-table
/// changes. A profile missing from the file (or no file) is skipped.
pub fn save_negotiated(name: &str, n: &sumi_translate::Negotiated) -> Result<()> {
    let path = active_path();
    if !path.is_file() {
        return Ok(());
    }
    let r = edit_file(&path, |doc| negotiated_doc(doc, name, n))
        .context("negotiated state would make the config invalid");
    if r.as_ref().is_ok_and(|w| *w) {
        select(|s| {
            if let Some(p) = s.1.profiles.get_mut(name) {
                p.negotiated = Some(n.clone());
            }
        });
    }
    r.map(|_| ())
}

/// Ok(true) = written (tests; no locks).
#[cfg(test)]
fn write_negotiated(path: &Path, name: &str, n: &sumi_translate::Negotiated) -> Result<bool> {
    if !path.is_file() {
        return Ok(false);
    }
    edit_unlocked(path, |doc| negotiated_doc(doc, name, n))
}

/// Set (or drop) the negotiated sub-table of profile `name` in `doc`; false = nothing to do.
fn negotiated_doc(
    doc: &mut toml_edit::DocumentMut,
    name: &str,
    n: &sumi_translate::Negotiated,
) -> Result<bool> {
    let Some(prof) = doc
        .get_mut("translate")
        .and_then(|t| t.get_mut("profiles"))
        .and_then(|p| p.get_mut(name))
        .and_then(|p| p.as_table_like_mut())
    else {
        return Ok(false);
    };
    // nothing negotiated down and nothing probed: no table at all (and a stale one goes)
    if n.is_fresh() && n.probed_vision.is_none() {
        return Ok(prof.remove("negotiated").is_some());
    }
    let mut t = toml_edit::Table::new();
    t.insert("base_url", toml_edit::value(n.base_url.as_str()));
    t.insert("model", toml_edit::value(n.model.as_str()));
    if n.format != 0 {
        t.insert("format", toml_edit::value(n.format as i64));
    }
    for (k, v) in [
        ("no_max_tokens", n.no_max_tokens),
        ("no_reasoning", n.no_reasoning),
        ("no_vision", n.no_vision),
    ] {
        if v {
            t.insert(k, toml_edit::value(true));
        }
    }
    if let Some(l) = &n.reasoning_level {
        t.insert("reasoning_level", toml_edit::value(l.as_str()));
    }
    if let Some(v) = n.probed_vision {
        t.insert("probed_vision", toml_edit::value(v));
    }
    prof.insert("negotiated", toml_edit::Item::Table(t));
    Ok(true)
}

/// Translator settings from `[translate]` + the models folder: every routed profile with its
/// key resolved. Shared by batch runs, the TUI and `sumi serve` (one source of truth).
pub fn translate_settings() -> Result<sumi_translate::TranslateSettings> {
    translate_settings_of(&translate_cfg())
}

/// [translate_settings] on a tier (see [Translate::routes_for]).
pub fn translate_settings_for(low: bool) -> Result<sumi_translate::TranslateSettings> {
    translate_settings_with(&translate_cfg(), low)
}

pub fn translate_settings_of(t: &Translate) -> Result<sumi_translate::TranslateSettings> {
    translate_settings_with(t, false)
}

fn translate_settings_with(t: &Translate, low: bool) -> Result<sumi_translate::TranslateSettings> {
    let routes = t.routes_for(low);
    let mut profiles = BTreeMap::new();
    for target in routes.targets() {
        if let sumi_translate::Target::Profile(name) = target {
            let p = t
                .profiles
                .get(name)
                .with_context(|| format!("translate route to unknown profile {name:?}"))?;
            profiles.insert(
                name.clone(),
                profile_settings(name, p)
                    .with_context(|| format!("translator profile {name:?}"))?,
            );
        }
    }
    Ok(sumi_translate::TranslateSettings {
        models_dir: models_dir(),
        profiles,
        routes,
    })
}

/// Point sumi-runtime at this config. Called first thing in `main`.
pub fn install_runtime_settings() {
    sumi_runtime::runtime::set_settings_source(runtime_settings);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_rows_write_the_file_and_keep_comments() {
        let dir = std::env::temp_dir().join(format!("sumi-route-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("sumi.toml");
        std::fs::write(
            &p,
            "# mine\n[translate.route]\nja = \"local\" # keep\n\n[translate.profiles.gem]\npreset = \"gemini\"\nbase_url = \"http://h/v1\"\nmodel = \"m\"\n",
        )
        .unwrap();
        assert!(save_route_in(&p, &["es", "fr", "pt"], Some("gem")).unwrap());
        assert!(save_route_in(&p, &["ko"], Some("gem")).unwrap());
        assert!(
            !save_route_in(&p, &["ko"], Some("gem")).unwrap(),
            "no change"
        );
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(text.contains("# mine") && text.contains("# keep"), "{text}");
        let c = Config::load(&p).unwrap();
        for l in ["es", "fr", "pt", "ko"] {
            assert_eq!(c.translate.target(l), "gem", "{l}");
        }
        assert_eq!(c.translate.target("ru"), "local");
        assert!(save_route_in(&p, &["es", "fr", "pt"], None).unwrap());
        assert_eq!(Config::load(&p).unwrap().translate.target("es"), "local");
        // a route to a profile that does not exist is refused, the file untouched
        let before = std::fs::read_to_string(&p).unwrap();
        assert!(save_route_in(&p, &["ru"], Some("nope")).is_err());
        assert_eq!(std::fs::read_to_string(&p).unwrap(), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn low_tiers_default_to_the_endpoint() {
        let c = Config::parse(
            "[translate.profiles.gem]\npreset = \"gemini\"\nbase_url = \"http://h/v1\"\nmodel = \"m\"\n",
        )
        .unwrap();
        let t = &c.translate;
        assert_eq!(t.routes_for(false).target("ja").as_str(), "local");
        assert_eq!(t.routes_for(true).target("ja").as_str(), "gem");
        assert!(!t.local_opt_in());
        // an explicit local route is the opt-in and wins on every tier
        let c = Config::parse(
            "[translate.route]\nja = \"local\"\n[translate.profiles.gem]\npreset = \"gemini\"\nbase_url = \"http://h/v1\"\nmodel = \"m\"\n",
        )
        .unwrap();
        assert_eq!(c.translate.routes_for(true).target("ja").as_str(), "local");
        assert_eq!(c.translate.routes_for(true).target("ko").as_str(), "gem");
        assert!(c.translate.local_opt_in());
        // no profile: nothing to default to
        let c = Config::parse("").unwrap();
        assert_eq!(c.translate.routes_for(true).target("ja").as_str(), "local");
        assert!(translate_settings_with(&c.translate, true).is_ok());
    }

    #[test]
    fn defaults_are_offline_auto() {
        let c = Config::parse("").unwrap();
        assert_eq!(c.runtime.device, "auto");
        assert_eq!(c.translate.target("ja"), "local");
        assert!(c.translate.profiles.is_empty());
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
        // pre-U6 flat keys become profile "endpoint" with a plaintext key, routed for all
        let p = &c.translate.profiles["endpoint"];
        assert_eq!(p.model, "qwen3");
        assert_eq!(p.preset, "local");
        assert_eq!(p.key_source(), KeySource::Plain("k".into()));
        assert_eq!(c.translate.target("ja"), "endpoint");
        assert_eq!(c.translate.target("zh"), "endpoint");
        // and are never written back
        let out = toml::to_string(&c).unwrap();
        assert!(!out.contains("backend") && out.contains("[translate.profiles.endpoint]"));
        assert_eq!(Config::parse(&out).unwrap().translate, c.translate);
    }

    #[test]
    fn owners_flat_endpoint_keeps_working() {
        let c = Config::parse(
            "[translate]\nbackend = \"openai\"\nsource = \"ja\"\nbase_url = \"https://x.example/v1beta\"\napi_key = \"s3cret\"\nmodel = \"models/g\"",
        )
        .unwrap();
        let p = &c.translate.profiles["endpoint"];
        assert_eq!(
            (p.preset.as_str(), p.base_url.as_str()),
            ("custom", "https://x.example/v1beta")
        );
        let s = translate_settings_of(&c.translate).unwrap();
        assert_eq!(
            s.endpoint("ja").unwrap().1.api_key.as_deref(),
            Some("s3cret")
        );
        // backend = local with an old base_url keeps the local translator
        let c =
            Config::parse("[translate]\nbackend = \"local\"\nbase_url = \"http://h/v1\"").unwrap();
        assert_eq!(c.translate.target("ja"), "local");
        assert!(c.translate.profiles.contains_key("endpoint"));
    }

    #[test]
    fn profiles_and_routes_validate() {
        let ok = r#"
            [translate.route]
            ja = "gem"
            zh = "local"
            [translate.profiles.gem]
            preset = "gemini"
            base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
            model = "gemini-3.5-flash-lite"
            api_key_env = "SUMI_TEST_UNSET_KEY_VAR"
        "#;
        let c = Config::parse(ok).unwrap();
        assert_eq!(c.translate.target("ja"), "gem");
        assert_eq!(c.translate.target("ko"), "local");
        assert!(
            translate_settings_of(&c.translate).is_err(),
            "env var unset"
        );
        assert!(Config::parse("[translate.route]\nja = \"nope\"").is_err());
        assert!(
            Config::parse("[translate.profiles.a]\napi_key = \"x\"\napi_key_env = \"Y\"").is_err()
        );
        assert!(Config::parse("[translate.profiles.a]\npreset = \"deepl\"").is_err());
        assert!(Config::parse("[translate.profiles.local]\n").is_err());
    }

    #[test]
    fn negotiated_write_keeps_the_rest_of_the_file() {
        let dir = std::env::temp_dir().join(format!("sumi-neg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("sumi.toml");
        let text = "# owner comment\n[translate.route]\nja = \"ls\" # inline\n\n[translate.profiles.ls]\npreset = \"custom\"\nbase_url = \"http://h/v1\"\nmodel = \"m\"\nreasoning = \"off\"\n";
        std::fs::write(&p, text).unwrap();
        let mut n = sumi_translate::Negotiated::new("http://h/v1", "m");
        n.no_reasoning = true;
        n.format = 2;
        n.reasoning_level = Some("low".into());
        assert!(write_negotiated(&p, "ls", &n).unwrap());
        assert!(
            std::fs::read_to_string(&p)
                .unwrap()
                .contains("reasoning_level = \"low\"")
        );
        let out = std::fs::read_to_string(&p).unwrap();
        assert!(out.starts_with(text), "{out}");
        let c = Config::parse(&out).unwrap();
        assert_eq!(c.translate.profiles["ls"].negotiated.as_ref(), Some(&n));
        assert!(
            !write_negotiated(&p, "ls", &n).unwrap(),
            "unchanged = no write"
        );
        assert!(!write_negotiated(&p, "nope", &n).unwrap());
        // a fresh state removes the table and restores the original text
        let fresh = sumi_translate::Negotiated::new("http://h/v1", "m");
        assert!(write_negotiated(&p, "ls", &fresh).unwrap());
        assert_eq!(std::fs::read_to_string(&p).unwrap(), text);
        assert!(!write_negotiated(&p, "ls", &fresh).unwrap());
        assert!(Config::parse("[translate.profiles.a]\nreasoning = \"max\"").is_err());
        assert!(Config::parse("[translate.profiles.a]\nvision = \"maybe\"").is_err());
        assert!(
            Config::parse(&format!(
                "[translate]\ninstructions = \"{}\"",
                "a".repeat(2001)
            ))
            .is_err()
        );
        let _ = std::fs::remove_dir_all(&dir);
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
