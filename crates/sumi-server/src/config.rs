//! Server settings (protocol config published in /v1/info) and the engine config wrapper.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context as _;
use sumi_engine::EngineConfig;
use sumi_runtime::bind::Layer;

use crate::hooks::TestHooks;

pub const PROTOCOL: u32 = 1;

/// Default bind port (D29): 5031 = "SUMI" in leetspeak.
pub const DEFAULT_PORT: u16 = 5031;
/// Default bind host (S1): all interfaces; the bearer token guards the API.
pub const DEFAULT_HOST: &str = "0.0.0.0";

#[derive(Debug, Clone)]
pub struct ContextConfig {
    /// previous pages used (P1g default 1)
    pub default_depth: u32,
    pub max_depth: u32,
    /// what a neighbour contributes: "source", optionally "translation"
    pub kinds: Vec<String>,
    /// next pages used (0 = none)
    pub lookahead: u32,
    /// background pages translated per LLM call
    pub batch: u32,
    /// how long translate may wait for a neighbour (0 = never)
    pub wait_ms: u32,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            default_depth: 1,
            max_depth: 8,
            kinds: vec!["source".into()],
            lookahead: 0,
            batch: 1,
            wait_ms: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Defaults {
    pub source_lang: String,
    pub target_lang: String,
    pub format: String,
    pub quality: u32,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            source_lang: "auto".into(),
            target_lang: "en".into(),
            format: "webp".into(),
            quality: 95,
        }
    }
}

/// Protocol-facing server configuration.
#[derive(Debug, Clone)]
pub struct Settings {
    pub host: String,
    pub port: u16,
    pub token: String,
    pub device: String,
    pub server_name: String,
    pub languages_source: Vec<String>,
    pub languages_target: Vec<String>,
    pub formats: Vec<String>,
    pub defaults: Defaults,
    pub context: ContextConfig,
    pub server_fetch: bool,
    pub max_upload_bytes: u64,
    pub max_wait_s: u64,
    pub max_inline_bytes: u64,
    /// queued jobs before `busy` (503)
    pub queue_max: usize,
    pub retry_after_s: u64,
    /// how long `priority: "stream"` holds priority without an SSE subscriber
    pub priority_hold_secs: f64,
    /// SSE keep-alive comment interval (`: ping`)
    pub ping_secs: f64,
    pub fetch_timeout_secs: f64,
    /// LRU disk cache cap for blobs (0 = unlimited)
    pub cache_bytes: u64,
    pub data_dir: PathBuf,
    pub models: BTreeMap<String, Vec<String>>,
    pub quiet: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.into(),
            port: DEFAULT_PORT,
            // empty = `sumi-server` generates (and persists) a `sumi-<random>` token at start
            token: String::new(),
            device: "cuda".into(),
            server_name: concat!("sumi-server ", env!("CARGO_PKG_VERSION")).into(),
            languages_source: vec!["ja".into(), "zh".into(), "ko".into(), "en".into()],
            languages_target: vec![
                "en".into(),
                "es".into(),
                "fr".into(),
                "de".into(),
                "pt-BR".into(),
                "id".into(),
            ],
            formats: vec!["webp".into(), "jpeg".into(), "png".into()],
            defaults: Defaults::default(),
            context: ContextConfig::default(),
            server_fetch: true,
            max_upload_bytes: 50 * 1024 * 1024,
            max_wait_s: 60,
            max_inline_bytes: 256 * 1024,
            queue_max: 64,
            retry_after_s: 2,
            priority_hold_secs: 30.0,
            ping_secs: 15.0,
            fetch_timeout_secs: 10.0,
            cache_bytes: 4 * 1024 * 1024 * 1024,
            data_dir: PathBuf::from("sumi-server-data"),
            models: BTreeMap::from([
                (
                    "ocr".to_string(),
                    vec!["charspot-v2-base*".to_string(), "hayai-v2.7".to_string()],
                ),
                (
                    "inpaint".to_string(),
                    vec!["lama-ogkalu*".to_string(), "lama-liiesl-int8".to_string()],
                ),
            ]),
            quiet: false,
        }
    }
}

/// Everything needed to start the server: HTTP settings + the engine it runs on.
pub struct ServerConfig {
    pub settings: Settings,
    pub engine: EngineConfig,
    /// `--test-hooks` only; default = all off
    pub hooks: TestHooks,
}

/// `--config FILE` (TOML). Only the bind address so far; unknown keys are rejected. Below flags
/// and the `HOST` / `PORT` environment in precedence (S1).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConfigFile {
    pub host: Option<String>,
    pub port: Option<u16>,
}

impl ConfigFile {
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        Ok(toml::from_str(text)?)
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read config {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("in config {}", path.display()))
    }

    /// The bind layer for [`sumi_runtime::bind::resolve`].
    pub fn layer(&self) -> Layer {
        Layer {
            host: self.host.clone(),
            port: self.port,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sumi_runtime::bind::{Source, resolve};

    #[test]
    fn config_file_parses_bind_and_rejects_unknown_keys() {
        let c = ConfigFile::parse("host = \"127.0.0.1\"\nport = 6000\n").unwrap();
        assert_eq!(
            c.layer(),
            Layer {
                host: Some("127.0.0.1".into()),
                port: Some(6000)
            }
        );
        assert_eq!(ConfigFile::parse("").unwrap().layer(), Layer::default());
        assert!(ConfigFile::parse("token = \"x\"").is_err());
        assert!(ConfigFile::parse("port = 70000").is_err());
        assert!(ConfigFile::parse("port = \"5031\"").is_err());
    }

    #[test]
    fn server_bind_precedence() {
        assert_eq!(Settings::default().host, DEFAULT_HOST);
        let file = ConfigFile::parse("host = \"10.0.0.2\"\nport = 6000")
            .unwrap()
            .layer();
        let none = |_: &str| None::<String>;
        let env = |k: &str| (k == "PORT").then(|| "7000".to_string());
        let b = resolve(&Layer::default(), none, None, DEFAULT_HOST, DEFAULT_PORT).unwrap();
        assert_eq!(b.to_string(), "0.0.0.0:5031 (host: default, port: default)");
        let b = resolve(
            &Layer::default(),
            none,
            Some(("s.toml", &file)),
            DEFAULT_HOST,
            DEFAULT_PORT,
        )
        .unwrap();
        assert_eq!(b.addr(), "10.0.0.2:6000");
        assert_eq!(b.port_from, Source::Config("s.toml".into()));
        let b = resolve(
            &Layer::default(),
            env,
            Some(("s.toml", &file)),
            DEFAULT_HOST,
            DEFAULT_PORT,
        )
        .unwrap();
        assert_eq!(
            b.to_string(),
            "10.0.0.2:7000 (host: config s.toml, port: env PORT)"
        );
        let flags = Layer {
            host: Some("127.0.0.1".into()),
            port: Some(0),
        };
        let b = resolve(
            &flags,
            env,
            Some(("s.toml", &file)),
            DEFAULT_HOST,
            DEFAULT_PORT,
        )
        .unwrap();
        assert_eq!(b.to_string(), "127.0.0.1:0 (host: --host, port: --port)");
    }
}
