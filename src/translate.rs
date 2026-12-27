//! Translation backends (swappable):
//!   * `local`  — Fume manga JP->EN translator (ONNX, page context) — `crate::fume`
//!   * `openai` — any OpenAI-compatible `/chat/completions` endpoint configured in
//!     `sumi.toml` under `[translate]` (`base_url`, `api_key`, `model`).

use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::fume::FumeTranslator;
use crate::opus::OpusTranslator;
use crate::runtime::{DevicePref, oe};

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

pub fn make_translator(backend: &str, lang: &str, pref: DevicePref) -> Result<Translator> {
    match backend {
        "local" if lang == "zh" => Ok(Translator::Opus(Box::new(OpusTranslator::new(pref)?))),
        "local" => Ok(Translator::Local(Box::new(FumeTranslator::new(pref)?))),
        "openai" | "api" => Ok(Translator::OpenAi(OpenAiCompat::from_config())),
        other => bail!("unknown translator backend: {other:?}"),
    }
}

const SYSTEM_PROMPT: &str = "\
You are a professional manga translator (Japanese or Chinese to English). \
You get every dialogue block of ONE manga page in reading order, as a JSON array of strings. \
Translate each block into natural, idiomatic English that keeps the speaker's voice, register and humor. \
Keep the same array length and order. Reply with ONLY a JSON array of strings, no commentary.";

const SFX_SYSTEM_PROMPT: &str = "\
You are a professional manga letterer. Input: a JSON array of Japanese or Chinese manga sound \
effects / onomatopoeia (possibly slightly garbled OCR). Translate each into the short, \
punchy English sound effect a scanlation would letter, in ALL CAPS \
(e.g. ドキッ -> THUMP!, ビクッ -> FLINCH!, はぁ -> SIGH..., ザワザワ -> MURMUR, \
ぴゅーん -> WHOOSH, スクラップ -> SCRAP). Keep the same array length and order. \
If an item is not readable as a sound effect, return an empty string for it. \
Reply with ONLY a JSON array of strings, no commentary.";

pub struct OpenAiCompat {
    base_url: String,
    api_key: String,
    model: String,
    agent: ureq::Agent,
}

impl OpenAiCompat {
    /// Build from `[translate]` in `sumi.toml` (defaults: Gemini OpenAI-compatible endpoint, gemini-3.5-flash-lite;
    /// empty api_key falls back to $GEMINI_API_KEY / $GOOGLE_API_KEY).
    pub fn from_config() -> Self {
        let t = &crate::config::get().translate;
        Self::new(
            Some(t.base_url.clone()),
            Some(t.api_key.clone())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    std::env::var("GEMINI_API_KEY")
                        .ok()
                        .filter(|s| !s.is_empty())
                })
                .or_else(|| {
                    std::env::var("GOOGLE_API_KEY")
                        .ok()
                        .filter(|s| !s.is_empty())
                }),
            Some(t.model.clone()).filter(|s| !s.is_empty()),
            Duration::from_secs(120),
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
        let agent = crate::http::agent(Some(timeout), None, None);
        Self {
            base_url,
            api_key: api_key.unwrap_or_default(),
            model: model.unwrap_or_else(|| "gemini-3.5-flash-lite".to_string()),
            agent,
        }
    }

    fn chat(&self, system: &str, lines: &[String]) -> Result<Vec<String>> {
        let payload = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": serde_json::to_string(lines)?},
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
        self.chat(SYSTEM_PROMPT, lines)
    }

    pub fn translate_sfx(&self, lines: &[String]) -> Result<Vec<String>> {
        self.chat(SFX_SYSTEM_PROMPT, lines)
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
