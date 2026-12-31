//! Endpoint profiles, presets, per-language routing (D40/U6), the model list fetch and the
//! Test probe. Keys arrive resolved: where a key is stored (OS keyring, env var, plaintext) is
//! the host application's business; this crate never reads a config file or a keyring.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::translate::{OpenAiCompat, OpenAiSettings};
use sumi_runtime::runtime::oe;

/// Endpoint presets: (id, label, base URL, default model).
pub const PRESETS: &[(&str, &str, &str, &str)] = &[
    (
        "gemini",
        "Gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-3.5-flash-lite",
    ),
    (
        "openai",
        "OpenAI",
        "https://api.openai.com/v1",
        "gpt-4.1-mini",
    ),
    (
        "openrouter",
        "OpenRouter",
        "https://openrouter.ai/api/v1",
        "",
    ),
    (
        "local",
        "Ollama / LM Studio",
        "http://localhost:11434/v1",
        "",
    ),
    ("custom", "Custom", "", ""),
];

/// Base URL and default model of a preset id (None: unknown id).
pub fn preset(id: &str) -> Option<(&'static str, &'static str, &'static str)> {
    PRESETS.iter().find(|p| p.0 == id).map(|p| (p.1, p.2, p.3))
}

/// Where a route sends a language: the local catalogue translator or a named profile.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Target {
    Local,
    Profile(String),
}

impl Target {
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "" | "local" => Target::Local,
            p => Target::Profile(p.to_string()),
        }
    }
    pub fn as_str(&self) -> &str {
        match self {
            Target::Local => "local",
            Target::Profile(p) => p,
        }
    }
}

/// Per-language routing: `ja`, `zh`, … then `default`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Routes {
    pub by_lang: BTreeMap<String, Target>,
    pub default: Option<Target>,
}

impl Routes {
    /// Everything to one target.
    pub fn all(t: Target) -> Self {
        Self {
            by_lang: BTreeMap::new(),
            default: Some(t),
        }
    }
    /// Target for a page language (`ja`, `zh`, …); unrouted languages go to `default`, else local.
    pub fn target(&self, lang: &str) -> &Target {
        self.by_lang
            .get(lang)
            .or(self.default.as_ref())
            .unwrap_or(&Target::Local)
    }
    /// Every target in use (for loading and identity).
    pub fn targets(&self) -> Vec<&Target> {
        let mut v: Vec<&Target> = self.by_lang.values().chain(self.default.iter()).collect();
        v.sort();
        v.dedup();
        v
    }
}

/// Response of [`probe`].
#[derive(Debug, Clone)]
pub struct Probe {
    pub latency: Duration,
    /// json_schema | json_object | plain
    pub mode: &'static str,
    pub reply: Vec<String>,
    /// lines the first reply answered by id (a weak model shows its misses here)
    pub first: usize,
    /// chat requests made, fallbacks included
    pub calls: u32,
    /// lines with no usable translation after every fallback
    pub missing: usize,
}

/// The Test button's sample: one realistic 8-block page (short and long bubbles, a shout, an
/// aside, ellipses), so a model that drops, merges or adds blocks shows it (T3).
pub const SAMPLE: [&str; 8] = [
    "おはよう、先輩！",
    "今日も一緒に帰ろうか？",
    "えっ…でも部活があるんじゃ…",
    "サボる！",
    "ちょっと！！それはダメでしょ！？",
    "冗談だよ、冗談。終わったら校門で待っててね",
    "…しょうがないなあ",
    "やったー！",
];
/// Source context sent with [`SAMPLE`] (the page before), as a reader page would have.
pub const SAMPLE_CONTEXT: [&str; 2] = ["先輩、また明日！", "うん、気をつけてね"];

/// Translate [`SAMPLE`] with the real client (same structured-output negotiation as pages).
pub fn probe(s: &OpenAiSettings) -> Result<Probe> {
    let c = OpenAiCompat::from_settings(s);
    let lines: Vec<String> = SAMPLE.iter().map(|s| s.to_string()).collect();
    let ctx: Vec<String> = SAMPLE_CONTEXT.iter().map(|s| s.to_string()).collect();
    let t = Instant::now();
    let o = c.translate(sumi_text::prompt::Task::Page, &lines, &ctx)?;
    Ok(Probe {
        latency: t.elapsed(),
        mode: c.mode(),
        first: o.first,
        calls: o.calls,
        missing: o.missing(),
        reply: o.lines.into_iter().map(Option::unwrap_or_default).collect(),
    })
}

/// `GET {base}/models` ids, sorted (Gemini's `models/` prefix kept as the endpoint reports it).
pub fn list_models(
    base_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<Vec<String>> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let agent = sumi_runtime::http::agent(Some(timeout), None, None);
    let mut req = agent.get(&url).config().http_status_as_error(false).build();
    if let Some(k) = api_key.filter(|k| !k.is_empty()) {
        req = req.header("Authorization", &format!("Bearer {k}"));
    }
    let mut resp = req
        .call()
        .map_err(oe)
        .with_context(|| format!("GET {url}"))?;
    let status = resp.status().as_u16();
    let body = resp.body_mut().read_to_string().map_err(oe)?;
    if !(200..300).contains(&status) {
        bail!(
            "GET {url}: HTTP {status}: {}",
            body.chars().take(160).collect::<String>()
        );
    }
    parse_models(&body)
}

fn parse_models(body: &str) -> Result<Vec<String>> {
    let v: Value = serde_json::from_str(body).context("model list is not JSON")?;
    let items = v["data"]
        .as_array()
        .or_else(|| v["models"].as_array())
        .context("model list has no data[]")?;
    let mut ids: Vec<String> = items
        .iter()
        .filter_map(|m| m["id"].as_str().or_else(|| m["name"].as_str()))
        .map(String::from)
        .collect();
    ids.sort();
    ids.dedup();
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_fall_back_to_default_then_local() {
        let mut r = Routes::default();
        assert_eq!(r.target("ja"), &Target::Local);
        r.default = Some(Target::parse("gemini"));
        r.by_lang.insert("zh".into(), Target::Local);
        assert_eq!(r.target("ja"), &Target::Profile("gemini".into()));
        assert_eq!(r.target("zh"), &Target::Local);
        assert_eq!(r.targets().len(), 2);
    }

    #[test]
    fn slots_follow_routes() {
        use crate::translate::{Slot, primary, reachable, slot};
        let mut r = Routes::default();
        assert_eq!(slot(&r, "ja", "ja"), Slot::Fume);
        assert_eq!(slot(&r, "zh", "zh"), Slot::Opus);
        assert_eq!(slot(&r, "ja", "ko"), Slot::Fume);
        // a Han-only page of a ja/auto run votes zh (D39) but keeps the engine's local Fume
        // (U6 regression: ch104_p053 went to Opus-MT)
        assert_eq!(slot(&r, "auto", "zh"), Slot::Fume);
        assert_eq!(slot(&r, "ja", "zh"), Slot::Fume);
        r.by_lang.insert("zh".into(), Target::parse("g"));
        assert_eq!(slot(&r, "auto", "zh"), Slot::Profile("g".into()));
        assert_eq!(primary("auto"), "ja");
        assert_eq!(reachable("zh"), ["zh"]);
        assert_eq!(reachable("auto").len(), 3);
    }

    #[test]
    fn presets_and_model_lists() {
        assert!(preset("gemini").unwrap().1.ends_with("/v1beta/openai"));
        assert!(preset("nope").is_none());
        let ids = parse_models(r#"{"data":[{"id":"b"},{"id":"a"},{"id":"a"}]}"#).unwrap();
        assert_eq!(ids, ["a", "b"]);
        assert!(parse_models("{}").is_err());
    }
}
