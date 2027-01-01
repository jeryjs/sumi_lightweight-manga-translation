//! Server settings (protocol config published in /v1/info) and the engine config wrapper.

use std::collections::BTreeMap;
use std::path::PathBuf;

use sumi_engine::EngineConfig;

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
    /// custom instructions for prompt-taking translators (`[translate] instructions`, D43)
    pub instructions: String,
    /// send the page image to a translator that accepts images (`[translate] vision`, D44)
    pub vision: bool,
}

/// Longest `options.instructions` (chars, trimmed); longer is `400 bad_request`.
pub const MAX_INSTRUCTIONS: usize = sumi_translate::MAX_INSTRUCTIONS;

/// `/v1/info` translator_features entry: what the translator a language is routed to honours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct TranslatorFeatures {
    pub instructions: bool,
    pub vision: bool,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            source_lang: "auto".into(),
            target_lang: "en".into(),
            format: "webp".into(),
            quality: 95,
            instructions: String::new(),
            vision: false,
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
    /// resolved model tier for /v1/info ("" = not reported)
    pub tier: String,
    /// translator per source language for /v1/info: "local" or the endpoint profile (and its model)
    pub translators: BTreeMap<String, String>,
    /// per source language routed to a prompt-taking translator: what it honours (D43/D44)
    pub translator_features: BTreeMap<String, TranslatorFeatures>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.into(),
            port: DEFAULT_PORT,
            // empty = `sumi serve` generates (and persists) a `sumi-<random>` token at start
            token: String::new(),
            device: "cuda".into(),
            server_name: crate::product(),
            languages_source: ["ja", "zh", "ko", "es", "fr", "pt", "ru", "en"]
                .map(String::from)
                .to_vec(),
            // D49: English only; the letterer and fonts serve no other target yet, so none is
            // advertised (a client asking for es/fr/de/pt-BR/id gets 400, not English)
            languages_target: vec!["en".into()],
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
            tier: String::new(),
            translators: BTreeMap::new(),
            translator_features: BTreeMap::new(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use sumi_runtime::bind::{Layer, Source, resolve};

    #[test]
    fn server_bind_precedence() {
        assert_eq!(Settings::default().host, DEFAULT_HOST);
        let file = Layer {
            host: Some("10.0.0.2".into()),
            port: Some(6000),
        };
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
