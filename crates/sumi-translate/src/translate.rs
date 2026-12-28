//! Translation backends (swappable):
//!   * `local`  — Fume manga JP->EN translator (ONNX, page context) — `crate::fume`;
//!     Opus-MT for `zh` — `crate::opus`
//!   * `openai` — any OpenAI-compatible `/chat/completions` endpoint ([`OpenAiSettings`]).
//!
//! Settings are passed in explicitly ([`TranslateSettings`]); this crate reads no config file.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::fume::FumeTranslator;
use crate::opus::OpusTranslator;
use sumi_runtime::runtime::{DevicePref, oe};
use sumi_text::prompt::{Prompt, page_prompt, page_prompt_with_context, sfx_prompt};

/// Where the local models live and how to reach the OpenAI-compatible endpoint.
#[derive(Debug, Clone)]
pub struct TranslateSettings {
    /// Folder holding `fume-translate/` and `opus-zh-en/`.
    pub models_dir: PathBuf,
    pub openai: OpenAiSettings,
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

pub fn make_translator(
    backend: &str,
    lang: &str,
    pref: DevicePref,
    settings: &TranslateSettings,
) -> Result<Translator> {
    let models = settings.models_dir.as_path();
    match backend {
        "local" if lang == "zh" => Ok(Translator::Opus(Box::new(OpusTranslator::new(
            models, pref,
        )?))),
        "local" => Ok(Translator::Local(Box::new(FumeTranslator::new(
            models, pref,
        )?))),
        "openai" | "api" => Ok(Translator::OpenAi(OpenAiCompat::from_settings(
            &settings.openai,
        ))),
        other => bail!("unknown translator backend: {other:?}"),
    }
}

pub struct OpenAiCompat {
    base_url: String,
    api_key: String,
    model: String,
    agent: ureq::Agent,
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
        }
    }

    fn chat(&self, prompt: &Prompt, lines: &[String]) -> Result<Vec<String>> {
        let payload = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
            "temperature": 0.2,
        });
        let body = serde_json::to_string(&payload)?;
        let url = format!("{}/chat/completions", self.base_url);
        let mut resp = self
            .agent
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Authorization", &format!("Bearer {}", self.api_key))
            .send(body.as_bytes())
            .map_err(oe)
            .with_context(|| format!("POST {url}"))?;
        let text = resp.body_mut().read_to_string().map_err(oe)?;
        let data: Value = serde_json::from_str(&text).context("parsing chat completions JSON")?;
        let content = data["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("unexpected chat completions response: {text}"))?;

        // first '[' .. last ']' (greedy, like re.search(r"\[.*\]", text, re.S))
        let start = content.find('[').ok_or_else(|| {
            anyhow::anyhow!("translator did not return a JSON array: {content:?}")
        })?;
        let end = content.rfind(']').ok_or_else(|| {
            anyhow::anyhow!("translator did not return a JSON array: {content:?}")
        })?;
        if end < start {
            bail!("translator did not return a JSON array: {content:?}");
        }
        let arr: Value = serde_json::from_str(&content[start..=end])
            .with_context(|| format!("parsing translator JSON array: {content:?}"))?;
        let items = arr
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("translator JSON is not an array"))?;
        if items.len() != lines.len() {
            bail!(
                "translator returned {} items for {} lines",
                items.len(),
                lines.len()
            );
        }
        Ok(items
            .iter()
            .map(|x| match x {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .collect())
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
    fn parse_helpers_are_sound() {
        // sanity check the JSON array extraction used by `chat`
        let content = "Sure!\n[\"a\", \"b\"]\n";
        let start = content.find('[').unwrap();
        let end = content.rfind(']').unwrap();
        let arr: Value = serde_json::from_str(&content[start..=end]).unwrap();
        assert_eq!(arr, json!(["a", "b"]));
    }
}
