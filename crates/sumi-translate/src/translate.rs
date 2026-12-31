//! Translation backends (swappable):
//!   * `local`  — Fume manga JP->EN translator (ONNX, page context) — `crate::fume`;
//!     Opus-MT for `zh` — `crate::opus`
//!   * `openai` — any OpenAI-compatible `/chat/completions` endpoint ([`OpenAiSettings`]).
//!
//! Settings are passed in explicitly ([`TranslateSettings`]); this crate reads no config file.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::fume::FumeTranslator;
use crate::opus::OpusTranslator;
use sumi_runtime::runtime::{DevicePref, oe};
use sumi_text::prompt::{Prompt, page_prompt, page_prompt_with_context, sfx_prompt};

/// Where the local models live, the named endpoint profiles (keys resolved) and the
/// per-language routing (D40/U6).
#[derive(Debug, Clone)]
pub struct TranslateSettings {
    /// Folder holding `fume-translate/` and `opus-zh-en/`.
    pub models_dir: PathBuf,
    pub profiles: std::collections::BTreeMap<String, OpenAiSettings>,
    pub routes: crate::profile::Routes,
}

impl TranslateSettings {
    /// Local translator for every language.
    pub fn local(models_dir: PathBuf) -> Self {
        Self {
            models_dir,
            profiles: Default::default(),
            routes: crate::profile::Routes::all(crate::profile::Target::Local),
        }
    }
    /// The endpoint a language is routed to (None: local).
    pub fn endpoint(&self, lang: &str) -> Option<(&str, &OpenAiSettings)> {
        match self.routes.target(lang) {
            crate::profile::Target::Local => None,
            crate::profile::Target::Profile(p) => self.profiles.get(p).map(|s| (p.as_str(), s)),
        }
    }
    /// Profiles that routes name but that do not exist.
    pub fn missing_profiles(&self) -> Vec<String> {
        self.routes
            .targets()
            .into_iter()
            .filter_map(|t| match t {
                crate::profile::Target::Profile(p) if !self.profiles.contains_key(p) => {
                    Some(p.clone())
                }
                _ => None,
            })
            .collect()
    }
}

/// OpenAI-compatible endpoint. `None` fields fall back to the built-in defaults.
#[derive(Debug, Clone)]
pub struct OpenAiSettings {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: Option<String>,
    pub timeout: Duration,
}

impl Default for OpenAiSettings {
    /// Gemini's OpenAI-compatible endpoint, no key, default model, 120 s timeout.
    fn default() -> Self {
        Self {
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".to_string(),
            api_key: None,
            model: None,
            timeout: Duration::from_secs(120),
        }
    }
}

pub enum Translator {
    Local(Box<FumeTranslator>),
    Opus(Box<OpusTranslator>),
    OpenAi(OpenAiCompat),
}

impl Translator {
    pub fn device(&self) -> &'static str {
        match self {
            Translator::Local(f) => f.device.as_str(),
            Translator::Opus(o) => o.device.as_str(),
            Translator::OpenAi(_) => "api",
        }
    }

    pub fn translate_page(&mut self, lines: &[String]) -> Result<Vec<String>> {
        match self {
            Translator::Local(f) => f.translate_page(lines),
            Translator::Opus(o) => o.translate_page(lines),
            Translator::OpenAi(o) => o.translate_page(lines),
        }
    }

    /// Page translation with the previous page's source lines as context (D19). Opus-MT has
    /// no context input and ignores it.
    pub fn translate_page_ctx(
        &mut self,
        lines: &[String],
        context: &[String],
    ) -> Result<Vec<String>> {
        match self {
            Translator::Local(f) => f.translate_page_ctx(lines, context),
            Translator::Opus(o) => o.translate_page(lines),
            Translator::OpenAi(o) => o.translate_page_ctx(lines, context),
        }
    }

    /// LLM SFX translation is only offered by the OpenAI-compatible backend (the local
    /// path uses the curated SFX lexicon instead; Fume turns SFX into prose).
    pub fn translate_sfx(&mut self, lines: &[String]) -> Option<Result<Vec<String>>> {
        match self {
            Translator::Local(_) => None,
            Translator::Opus(o) => Some(o.translate_page(lines)),
            Translator::OpenAi(o) => Some(o.translate_sfx(lines)),
        }
    }
}

/// Page languages the router distinguishes; other scripts use `default`.
pub const ROUTED: [&str; 2] = ["ja", "zh"];

/// The language the engine loads its first translator for: a given ja/zh, else ja (auto).
pub fn primary(lang: &str) -> &str {
    if ROUTED.contains(&lang) { lang } else { "ja" }
}

/// Page languages a run can translate: the given one, or every routed language plus another
/// script (auto, D39).
pub fn reachable(lang: &str) -> Vec<&'static str> {
    match lang {
        "ja" => vec!["ja"],
        "zh" => vec!["zh"],
        _ => vec!["ja", "zh", "ko"],
    }
}

/// The translator a page language is served by.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Slot {
    /// local Fume (engine language ja or auto)
    Fume,
    /// local Opus-MT (engine language zh)
    Opus,
    Profile(String),
}

/// Endpoint routes switch per page language. A local route follows the ENGINE language `engine`
/// (the OCR it loaded, D24), never the page vote: a Han-only page of a ja run (D39 votes zh)
/// stays with Fume, as it did before routing existed.
pub fn slot(routes: &crate::profile::Routes, engine: &str, lang: &str) -> Slot {
    match routes.target(lang) {
        crate::profile::Target::Local if primary(engine) == "zh" => Slot::Opus,
        crate::profile::Target::Local => Slot::Fume,
        crate::profile::Target::Profile(p) => Slot::Profile(p.clone()),
    }
}

/// Translators per page language (D39 decides the language, `[translate.route]` the target).
/// The engine language's translator loads at once; another language's on its first page.
pub struct Router {
    settings: TranslateSettings,
    pref: DevicePref,
    /// engine language, used for pages without a decided language
    lang: String,
    loaded: std::collections::BTreeMap<Slot, Translator>,
}

impl Router {
    pub fn new(lang: &str, pref: DevicePref, settings: TranslateSettings) -> Result<Self> {
        let mut r = Self {
            settings,
            pref,
            lang: primary(lang).to_string(),
            loaded: Default::default(),
        };
        r.get("")?;
        Ok(r)
    }

    /// The translator for a page language (`ja`, `zh`, …; "" = the engine language).
    pub fn get(&mut self, lang: &str) -> Result<&mut Translator> {
        let lang = if lang.is_empty() {
            self.lang.clone()
        } else {
            lang.to_string()
        };
        let key = slot(&self.settings.routes, &self.lang, &lang);
        if !self.loaded.contains_key(&key) {
            let models = self.settings.models_dir.as_path();
            let t = match &key {
                Slot::Opus => Translator::Opus(Box::new(OpusTranslator::new(models, self.pref)?)),
                Slot::Fume => Translator::Local(Box::new(FumeTranslator::new(models, self.pref)?)),
                Slot::Profile(p) => match self.settings.profiles.get(p) {
                    Some(s) => Translator::OpenAi(OpenAiCompat::from_settings(s)),
                    None => bail!("translator profile {p:?} is routed but not defined"),
                },
            };
            tracing::info!(lang = %lang, translator = ?key, device = t.device(), "translator loaded");
            self.loaded.insert(key.clone(), t);
        }
        Ok(self.loaded.get_mut(&key).expect("just loaded"))
    }

    /// Device of the engine language's translator.
    pub fn device(&self) -> &'static str {
        self.loaded
            .get(&slot(&self.settings.routes, &self.lang, &self.lang))
            .map_or("none", Translator::device)
    }
}

pub struct OpenAiCompat {
    base_url: String,
    api_key: String,
    model: String,
    agent: ureq::Agent,
    /// strictest `response_format` the endpoint accepted so far (see [`response_format`])
    format: AtomicU8,
}

/// `response_format` by level, strictest first: a JSON-schema array of strings, JSON mode, none.
/// An endpoint that rejects one (HTTP 400/422) gets the next level from then on.
fn response_format(level: u8) -> Option<Value> {
    match level {
        0 => Some(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "lines",
                "strict": true,
                "schema": {"type": "array", "items": {"type": "string"}},
            },
        })),
        1 => Some(json!({"type": "json_object"})),
        _ => None,
    }
}

const PLAIN: u8 = 2;

/// At most 160 chars of `s`, for error messages.
fn snip(s: &str) -> String {
    let mut out: String = s.chars().take(160).collect();
    if out.len() < s.len() {
        out.push('…');
    }
    out
}

fn item_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// The array in a parsed value: the value itself, or the array field of a JSON-mode object.
fn array_of(v: &Value) -> Option<&Vec<Value>> {
    match v {
        Value::Array(a) => Some(a),
        Value::Object(o) => o.values().find_map(Value::as_array),
        _ => None,
    }
}

/// The first JSON array of `n` items in a model reply. Tolerates prose, code fences, tags such as
/// `[json]` and a JSON-mode object around the array; `null` items become empty strings.
fn parse_lines(content: &str, n: usize) -> Result<Vec<String>> {
    let mut other_len = None;
    for (i, _) in content
        .char_indices()
        .filter(|&(_, c)| c == '[' || c == '{')
    {
        let Some(Ok(v)) = serde_json::Deserializer::from_str(&content[i..])
            .into_iter::<Value>()
            .next()
        else {
            continue;
        };
        if let Some(items) = array_of(&v) {
            if items.len() == n {
                return Ok(items.iter().map(item_text).collect());
            }
            other_len = Some(items.len());
        }
    }
    match other_len {
        Some(k) => bail!("{k} items for {n} lines: {}", snip(content)),
        None => bail!("no JSON array: {}", snip(content)),
    }
}

/// Lines from a chat completions response body.
fn reply_lines(body: &str, n: usize) -> Result<Vec<String>> {
    let data: Value = serde_json::from_str(body)
        .with_context(|| format!("response is not JSON: {}", snip(body)))?;
    let content = data["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("no message content: {}", snip(body)))?;
    parse_lines(content, n)
}

impl OpenAiCompat {
    /// Build from explicit settings.
    pub fn from_settings(s: &OpenAiSettings) -> Self {
        Self::new(
            Some(s.base_url.clone()),
            s.api_key.clone(),
            s.model.clone(),
            s.timeout,
        )
    }

    pub fn new(
        base_url: Option<String>,
        api_key: Option<String>,
        model: Option<String>,
        timeout: Duration,
    ) -> Self {
        let base_url = base_url
            .unwrap_or_else(|| {
                "https://generativelanguage.googleapis.com/v1beta/openai".to_string()
            })
            .trim_end_matches('/')
            .to_string();
        let agent = sumi_runtime::http::agent(Some(timeout), None, None);
        Self {
            base_url,
            api_key: api_key.unwrap_or_default(),
            model: model.unwrap_or_else(|| "gemini-3.5-flash-lite".to_string()),
            agent,
            format: AtomicU8::new(0),
        }
    }

    /// POST one chat request at the strictest `response_format` the endpoint accepts; a 400/422
    /// rejection steps the format down for this and later requests.
    fn request(&self, prompt: &Prompt) -> Result<String> {
        let url = format!("{}/chat/completions", self.base_url);
        loop {
            let level = self.format.load(Ordering::Relaxed);
            let mut payload = json!({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ],
                "temperature": 0.2,
            });
            if let Some(f) = response_format(level) {
                payload["response_format"] = f;
            }
            let mut resp = self
                .agent
                .post(&url)
                .config()
                .http_status_as_error(false)
                .build()
                .header("Content-Type", "application/json")
                .header("Authorization", &format!("Bearer {}", self.api_key))
                .send(serde_json::to_string(&payload)?.as_bytes())
                .map_err(oe)
                .with_context(|| format!("POST {url}"))?;
            let status = resp.status().as_u16();
            let body = resp.body_mut().read_to_string().map_err(oe)?;
            match status {
                200..=299 => return Ok(body),
                400 | 422 if level < PLAIN => {
                    tracing::warn!(
                        url = %url,
                        level,
                        status,
                        "endpoint rejected response_format, trying the next"
                    );
                    self.format.fetch_max(level + 1, Ordering::Relaxed);
                }
                _ => bail!("POST {url}: HTTP {status}: {}", snip(&body)),
            }
        }
    }

    /// Translations of `lines`; a reply that does not parse is requested once more.
    fn chat(&self, prompt: &Prompt, lines: &[String]) -> Result<Vec<String>> {
        match reply_lines(&self.request(prompt)?, lines.len()) {
            Ok(v) => Ok(v),
            Err(e) => {
                tracing::warn!(error = %format!("{e:#}"), "unusable translator reply, retrying once");
                reply_lines(&self.request(prompt)?, lines.len())
            }
        }
    }

    /// The `response_format` level negotiated so far: json_schema | json_object | plain.
    pub fn mode(&self) -> &'static str {
        match self.format.load(Ordering::Relaxed) {
            0 => "json_schema",
            1 => "json_object",
            _ => "plain",
        }
    }

    pub fn translate_page(&self, lines: &[String]) -> Result<Vec<String>> {
        self.chat(&page_prompt(lines)?, lines)
    }

    pub fn translate_page_ctx(&self, lines: &[String], context: &[String]) -> Result<Vec<String>> {
        self.chat(&page_prompt_with_context(lines, context)?, lines)
    }

    pub fn translate_sfx(&self, lines: &[String]) -> Result<Vec<String>> {
        self.chat(&sfx_prompt(lines)?, lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_match_reference() {
        let c = OpenAiCompat::new(
            Some("http://x/v1/".into()),
            Some("k".into()),
            None,
            Duration::from_secs(1),
        );
        assert_eq!(c.base_url, "http://x/v1");
        assert_eq!(c.model, "gemini-3.5-flash-lite");
    }

    #[test]
    fn parser_finds_the_real_array() {
        let ab = vec!["a".to_string(), "b".to_string()];
        // T1: Gemini prefixed the array with a [json] tag
        assert_eq!(parse_lines("[json]\n[\"a\", \"b\"]", 2).unwrap(), ab);
        assert_eq!(
            parse_lines("Sure!\n```json\n[\"a\",\"b\"]\n```", 2).unwrap(),
            ab
        );
        assert_eq!(parse_lines("{\"lines\": [\"a\", \"b\"]}", 2).unwrap(), ab);
        assert_eq!(
            parse_lines("[\"a\", null]", 2).unwrap(),
            vec!["a".to_string(), String::new()]
        );
        // an array of the wrong length is skipped for a later one of the right length
        assert_eq!(parse_lines("[1] then [\"a\",\"b\"]", 2).unwrap(), ab);
    }

    #[test]
    fn parser_rejects_broken_replies() {
        // T1: corrupted opening bracket, no valid array
        let e = parse_lines("[すす\n\"Can I look?\", \"x\"]", 2).unwrap_err();
        assert!(e.to_string().contains("no JSON array"), "{e}");
        let e = parse_lines("[\"a\"]", 2).unwrap_err();
        assert!(e.to_string().contains("1 items for 2 lines"), "{e}");
        assert!(reply_lines("<html>", 1).is_err());
        assert_eq!(
            reply_lines(
                &json!({"choices": [{"message": {"content": "[\"x\"]"}}]}).to_string(),
                1
            )
            .unwrap(),
            vec!["x".to_string()]
        );
    }

    #[test]
    fn response_format_steps_down_to_plain() {
        assert_eq!(response_format(0).unwrap()["type"], "json_schema");
        assert_eq!(response_format(1).unwrap()["type"], "json_object");
        assert!(response_format(PLAIN).is_none());
    }
}
