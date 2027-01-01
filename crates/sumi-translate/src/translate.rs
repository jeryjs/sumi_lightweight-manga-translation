//! Translation backends (swappable):
//!   * `local`  — Fume manga JP->EN translator (ONNX, page context) — `crate::fume`;
//!     Opus-MT for `zh` — `crate::opus`
//!   * `openai` — any OpenAI-compatible `/chat/completions` endpoint ([`OpenAiSettings`]).
//!
//! Settings are passed in explicitly ([`TranslateSettings`]); this crate reads no config file.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

use crate::caps::{self, Negotiated, ReasoningPref, TranslatorCaps, VisionPref};
use crate::fume::FumeTranslator;
use crate::opus::OpusTranslator;
use sumi_runtime::runtime::{DevicePref, oe};
use sumi_text::prompt::{self, PromptOptions, Shape, Task};

/// Receives every change of a profile's negotiated call shape; the host persists it so a
/// rejected shape is never sent again (D43).
#[derive(Clone)]
pub struct NegotiationSink(pub Arc<dyn Fn(&Negotiated) + Send + Sync>);

impl std::fmt::Debug for NegotiationSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NegotiationSink")
    }
}

/// `data:` URI of encoded image bytes (the page image part).
pub fn data_uri(mime: &str, bytes: &[u8]) -> String {
    use base64::Engine as _;
    format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

/// Per-page extras for prompt-taking translators (Fume/Opus ignore them).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageExtras {
    /// custom instructions (trimmed by the prompt; empty = none)
    pub instructions: String,
    /// the current page as a `data:` URI, when the job asked for it and the translator accepts it
    pub image: Option<String>,
    /// the page's source language code (`ko`, `pt`); empty = not decided (D49: named in the prompt)
    pub source_lang: String,
}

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
    /// resolved capabilities (profile override already applied)
    pub caps: TranslatorCaps,
    pub reasoning: ReasoningPref,
    /// the profile's vision setting (for display; `caps.vision` carries its effect)
    pub vision: VisionPref,
    /// call shapes negotiated earlier (persisted); ignored when base_url or model differ
    pub negotiated: Negotiated,
    pub sink: Option<NegotiationSink>,
}

impl OpenAiSettings {
    /// The model actually requested (the built-in default when unset).
    pub fn model_name(&self) -> &str {
        self.model
            .as_deref()
            .filter(|m| !m.is_empty())
            .unwrap_or(DEFAULT_MODEL)
    }
    /// Effective reasoning mode, part of the engine identity (D43).
    pub fn reasoning_mode(&self) -> String {
        let n = self
            .negotiated
            .for_endpoint(&self.base_url, self.model_name());
        caps::effort_desc(self.reasoning, &self.caps.reasoning, &n)
    }
    /// Page images are sent (accepted and not rejected before).
    pub fn accepts_image(&self) -> bool {
        self.caps.vision.is_yes()
            && !self
                .negotiated
                .for_endpoint(&self.base_url, self.model_name())
                .no_vision
    }
}

const DEFAULT_MODEL: &str = "gemini-3.5-flash-lite";

impl Default for OpenAiSettings {
    /// Gemini's OpenAI-compatible endpoint, no key, default model, 120 s timeout.
    fn default() -> Self {
        Self {
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".to_string(),
            api_key: None,
            model: None,
            timeout: Duration::from_secs(120),
            caps: TranslatorCaps::default(),
            reasoning: ReasoningPref::default(),
            vision: VisionPref::default(),
            negotiated: Negotiated::default(),
            sink: None,
        }
    }
}

pub enum Translator {
    Local(Box<FumeTranslator>),
    Opus(Box<OpusTranslator>),
    OpenAi(Box<OpenAiCompat>),
}

impl Translator {
    pub fn device(&self) -> &'static str {
        match self {
            Translator::Local(f) => f.device.as_str(),
            Translator::Opus(o) => o.device.as_str(),
            Translator::OpenAi(_) => "api",
        }
    }

    /// Page translation with the previous page's source lines as context (D19). Opus-MT has
    /// no context input and ignores it; local translators ignore `extras`. `None` = that line
    /// got no usable translation.
    pub fn translate_page_ctx(
        &mut self,
        lines: &[String],
        context: &[String],
        extras: &PageExtras,
    ) -> Result<Vec<Option<String>>> {
        match self {
            Translator::Local(f) => Ok(some(f.translate_page_ctx(lines, context)?)),
            Translator::Opus(o) => Ok(some(o.translate_page(lines)?)),
            Translator::OpenAi(o) => o.translate_page_ctx(lines, context, extras),
        }
    }

    /// This translator would use a page image (so the engine encodes one only then).
    pub fn accepts_image(&self) -> bool {
        matches!(self, Translator::OpenAi(o) if o.accepts_image())
    }

    /// LLM SFX translation is only offered by the OpenAI-compatible backend (the local
    /// path uses the curated SFX lexicon instead; Fume turns SFX into prose).
    pub fn translate_sfx(
        &mut self,
        lines: &[String],
        source_lang: &str,
    ) -> Option<Result<Vec<Option<String>>>> {
        match self {
            Translator::Local(_) => None,
            Translator::Opus(o) => Some(o.translate_page(lines).map(some)),
            Translator::OpenAi(o) => Some(o.translate_sfx(lines, source_lang)),
        }
    }
}

/// Local translators answer every line.
fn some(v: Vec<String>) -> Vec<Option<String>> {
    v.into_iter().map(Some).collect()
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
                    Some(s) => Translator::OpenAi(Box::new(OpenAiCompat::from_settings(s))),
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
    caps: TranslatorCaps,
    reasoning: ReasoningPref,
    /// call shapes the endpoint rejected so far (format level, max_tokens, reasoning, image)
    neg: Mutex<Negotiated>,
    sink: Option<NegotiationSink>,
}

/// Lines of one request, in order; `None` = no usable reply for that line after every fallback.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Outcome {
    pub lines: Vec<Option<String>>,
    /// lines the first reply answered (== lines.len() when the model got it right at once)
    pub first: usize,
    /// chat requests made (1 when the first reply was complete)
    pub calls: u32,
}

impl Outcome {
    pub fn missing(&self) -> usize {
        self.lines.iter().filter(|l| l.is_none()).count()
    }
}

/// `response_format` by level, strictest first. An endpoint that rejects one (HTTP 400/422)
/// gets the next level from then on:
/// 0. a JSON schema of exactly the request's ids, each value length-capped. On llama.cpp the
///    schema becomes a grammar, so a missing, extra or merged id and a runaway string cannot
///    be produced at all (T3, Assistant-Pepe-8B: 39/39 pages aligned vs 33/39 for a bare array);
/// 1. the same schema without length caps (endpoints that reject `maxLength`);
/// 2. JSON mode; 3 ([`PLAIN`]): no `response_format`, numbered lines.
fn response_format(level: u8, ids: &[String], lines: &[String]) -> Option<Value> {
    match level {
        0 | 1 => {
            let props: Map<String, Value> = ids
                .iter()
                .zip(lines)
                .map(|(i, l)| {
                    let mut p = json!({"type": "string"});
                    if level == 0 {
                        p["maxLength"] = json!(cap(l));
                    }
                    (i.clone(), p)
                })
                .collect();
            Some(json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "blocks",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": props,
                        "required": ids,
                        "additionalProperties": false,
                    },
                },
            }))
        }
        2 => Some(json!({"type": "json_object"})),
        _ => None,
    }
}

const PLAIN: u8 = 3;

/// Longest translation accepted for a source line (chars): generous for English, short of a loop.
fn cap(source: &str) -> usize {
    4 * source.chars().count() + 40
}

/// At most 160 chars of `s`, for error messages.
fn snip(s: &str) -> String {
    let mut out: String = s.chars().take(160).collect();
    if out.len() < s.len() {
        out.push('…');
    }
    out
}

fn item_text(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.trim().to_string()),
        Value::Null => Some(String::new()),
        Value::Object(o) => ["text", "translation", "en", "value"]
            .iter()
            .find_map(|k| o.get(*k))
            .and_then(item_text),
        Value::Number(_) | Value::Bool(_) => Some(v.to_string()),
        Value::Array(_) => None,
    }
}

/// Position of a reply key among the request ids, by number: "3", "03", "#3" and 3 all match "03".
fn slot_of(key: &str, nums: &[usize]) -> Option<usize> {
    let n: usize = key
        .trim()
        .trim_start_matches(['#', 'i', 'd', ' '])
        .parse()
        .ok()?;
    nums.iter().position(|&x| x == n)
}

/// Answers keyed by request position, from one parsed JSON value.
fn from_value(v: &Value, nums: &[usize], out: &mut BTreeMap<usize, String>) {
    match v {
        Value::Object(o) => {
            for k in ["blocks", "translations", "lines", "result"] {
                if let Some(inner) = o.get(k).filter(|x| x.is_object() || x.is_array()) {
                    from_value(inner, nums, out);
                    return;
                }
            }
            for (k, x) in o {
                if let (Some(i), Some(t)) = (slot_of(k, nums), item_text(x)) {
                    out.entry(i).or_insert(t);
                }
            }
        }
        Value::Array(a) => {
            // [{id, text}] items map by id; a bare array of strings only when its length is exact
            let keyed = a.iter().filter_map(|x| {
                let id = x.get("id")?;
                let id = id
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| id.to_string());
                Some((slot_of(&id, nums)?, item_text(x)?))
            });
            let before = out.len();
            for (i, t) in keyed {
                out.entry(i).or_insert(t);
            }
            if out.len() == before && a.len() == nums.len() {
                for (i, x) in a.iter().enumerate() {
                    if let Some(t) = item_text(x) {
                        out.entry(i).or_insert(t);
                    }
                }
            }
        }
        _ => {}
    }
}

/// `"key": "value"` pairs anywhere in `s`: recovers a reply cut off mid-object (a looping model
/// that hit `max_tokens`), keeping every complete pair before the cut.
fn from_pairs(s: &str, nums: &[usize], out: &mut BTreeMap<usize, String>) {
    for (p, _) in s.match_indices('"') {
        let mut it = serde_json::Deserializer::from_str(&s[p..]).into_iter::<String>();
        let Some(Ok(key)) = it.next() else { continue };
        let rest = s[p + it.byte_offset()..].trim_start();
        let Some(rest) = rest.strip_prefix(':') else {
            continue;
        };
        let rest = rest.trim_start();
        if !rest.starts_with('"') {
            continue;
        }
        if let (Some(i), Some(Ok(val))) = (
            slot_of(&key, nums),
            serde_json::Deserializer::from_str(rest)
                .into_iter::<String>()
                .next(),
        ) {
            out.entry(i).or_insert_with(|| val.trim().to_string());
        }
    }
}

/// `N. text` / `N) text` / `N: text` lines.
fn from_numbered(s: &str, nums: &[usize], out: &mut BTreeMap<usize, String>) {
    for line in s.lines() {
        let l = line.trim().trim_start_matches(['-', '*', ' ']);
        let d = l.len() - l.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        if d == 0 {
            continue;
        }
        let rest = &l[d..];
        let Some(text) = rest.strip_prefix(['.', ')', ':']) else {
            continue;
        };
        if let Some(i) = slot_of(&l[..d], nums) {
            out.entry(i)
                .or_insert_with(|| text.trim().trim_matches('"').to_string());
        }
    }
}

/// Every answer in a model reply, keyed by request position. Tolerates prose, code fences,
/// `[json]` tags, a wrapping object, `[{id, text}]`, zero-padding differences, a truncated
/// object and numbered lines; ids the reply lacks are simply absent.
fn parse_reply(content: &str, ids: &[String]) -> BTreeMap<usize, String> {
    let nums: Vec<usize> = ids
        .iter()
        .map(|i| i.parse().unwrap_or(usize::MAX))
        .collect();
    // the JSON value with the most answers wins
    let mut best = BTreeMap::new();
    for (p, _) in content.match_indices(['{', '[']) {
        let Some(Ok(v)) = serde_json::Deserializer::from_str(&content[p..])
            .into_iter::<Value>()
            .next()
        else {
            continue;
        };
        let mut got = BTreeMap::new();
        from_value(&v, &nums, &mut got);
        if got.len() > best.len() {
            best = got;
        }
        if best.len() == ids.len() {
            return best;
        }
    }
    from_pairs(content, &nums, &mut best);
    from_numbered(content, &nums, &mut best);
    best
}

impl OpenAiCompat {
    /// Build from explicit settings.
    pub fn from_settings(s: &OpenAiSettings) -> Self {
        let mut c = Self::new(
            Some(s.base_url.clone()),
            s.api_key.clone(),
            s.model.clone().filter(|m| !m.is_empty()),
            s.timeout,
        );
        c.caps = s.caps.clone();
        c.reasoning = s.reasoning;
        c.neg = Mutex::new(s.negotiated.for_endpoint(&c.base_url, &c.model));
        c.sink = s.sink.clone();
        c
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
        let model = model.unwrap_or_else(|| DEFAULT_MODEL.to_string());
        Self {
            neg: Mutex::new(Negotiated::new(&base_url, &model)),
            base_url,
            api_key: api_key.unwrap_or_default(),
            model,
            agent,
            caps: TranslatorCaps::default(),
            reasoning: ReasoningPref::default(),
            sink: None,
        }
    }

    /// The negotiated state so far.
    pub fn negotiated(&self) -> Negotiated {
        self.neg.lock().map(|n| n.clone()).unwrap_or_default()
    }

    /// Record a step-down; the host persists it.
    fn step_down(&self, change: impl FnOnce(&mut Negotiated)) {
        let snapshot = match self.neg.lock() {
            Ok(mut n) => {
                let before = n.clone();
                change(&mut n);
                (*n != before).then(|| n.clone())
            }
            Err(_) => None,
        };
        if let (Some(n), Some(s)) = (snapshot, &self.sink) {
            (s.0)(&n);
        }
    }

    pub fn accepts_image(&self) -> bool {
        self.caps.vision.is_yes() && !self.negotiated().no_vision
    }

    /// Effective reasoning mode right now.
    pub fn reasoning_mode(&self) -> String {
        caps::effort_desc(self.reasoning, &self.caps.reasoning, &self.negotiated())
    }

    /// POST one chat request for the blocks `ids` -> `lines` at the strictest format the endpoint
    /// accepts; a 400/422 rejection steps the format down for this and later requests. Returns
    /// the message content.
    #[allow(clippy::too_many_arguments)]
    fn request(
        &self,
        task: Task,
        ids: &[String],
        lines: &[String],
        context: &[String],
        strict: bool,
        extras: &PageExtras,
    ) -> Result<String> {
        let url = format!("{}/chat/completions", self.base_url);
        // the one extra-max_tokens retry once no reasoning step is left (D43 amended)
        let mut boosted = false;
        loop {
            let neg = self.negotiated();
            let level = neg.format;
            let shape = if level >= PLAIN {
                Shape::Numbered
            } else {
                Shape::Json
            };
            let image = extras
                .image
                .as_deref()
                .filter(|_| self.caps.vision.is_yes() && !neg.no_vision);
            let plan = caps::plan(self.reasoning, &self.caps.reasoning, &neg);
            let effort = plan.value().map(str::to_string);
            let source = sumi_text::lang::Lang::parse(&extras.source_lang).map_or("", |l| l.name());
            let opts = PromptOptions {
                instructions: &extras.instructions,
                image: image.is_some(),
                source,
            };
            let prompt = prompt::build(task, shape, ids, lines, context, strict, opts)?;
            // the image part goes before the text JSON (cr.md Q2)
            let user = match image {
                Some(uri) => json!([
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": prompt.user},
                ]),
                None => json!(prompt.user),
            };
            let mut payload = json!({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.2,
            });
            if let Some(e) = &effort {
                payload["reasoning_effort"] = json!(e);
            }
            let send_max = !neg.no_max_tokens;
            if send_max {
                // ~4 chars a token: room for every capped answer plus the JSON around it
                let chars: usize = lines.iter().map(|l| cap(l) + 16).sum();
                let base = chars / 3 + 256;
                payload["max_tokens"] = json!(if boosted { base * 4 + 2048 } else { base });
            }
            if let Some(f) = response_format(level, ids, lines) {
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
                200..=299 => {
                    let data: Value = serde_json::from_str(&body)
                        .with_context(|| format!("response is not JSON: {}", snip(&body)))?;
                    let msg = &data["choices"][0]["message"];
                    if msg.is_null() {
                        bail!("no message in the response: {}", snip(&body));
                    }
                    let content = msg["content"].as_str().unwrap_or_default().to_string();
                    let cut = data["choices"][0]["finish_reason"].as_str() == Some("length");
                    if !(cut && content.trim().is_empty()) {
                        return Ok(content);
                    }
                    // every token went to hidden reasoning: a failed step (D43 amended)
                    if plan.is_ladder() && effort.is_some() {
                        tracing::warn!(url = %url, effort = ?effort, "empty reply cut off by max_tokens, stepping reasoning_effort down");
                        self.step_down(|n| {
                            n.step_reasoning();
                        });
                        continue;
                    }
                    if effort.is_none() && send_max && !boosted {
                        tracing::warn!(url = %url, "empty reply cut off by max_tokens with no reasoning control left, retrying once with more max_tokens");
                        boosted = true;
                        continue;
                    }
                    tracing::warn!(url = %url, effort = ?effort, "empty reply cut off by max_tokens");
                    return Ok(content);
                }
                400 | 422 if send_max && body.contains("max_tokens") => {
                    tracing::warn!(url = %url, status, "endpoint rejected max_tokens, not sending it");
                    self.step_down(|n| n.no_max_tokens = true);
                }
                s if effort.is_some() && caps::rejects_reasoning(s, &body) => {
                    if plan.is_ladder() {
                        tracing::warn!(url = %url, status, effort = ?effort, reply = %snip(&body), "endpoint rejected reasoning_effort, stepping down");
                        self.step_down(|n| {
                            n.step_reasoning();
                        });
                    } else {
                        tracing::warn!(url = %url, status, reply = %snip(&body), "endpoint rejected reasoning_effort, not sending it");
                        self.step_down(|n| n.no_reasoning = true);
                    }
                }
                s if image.is_some() && caps::rejects_image(s, &body) => {
                    tracing::warn!(url = %url, status, reply = %snip(&body), "endpoint rejected the page image, not sending it");
                    self.step_down(|n| n.no_vision = true);
                }
                400 | 422 if level < PLAIN => {
                    tracing::warn!(
                        url = %url,
                        level,
                        status,
                        reply = %snip(&body),
                        "endpoint rejected response_format, trying the next"
                    );
                    self.step_down(|n| n.format = n.format.max(level + 1));
                }
                _ => bail!("POST {url}: HTTP {status}: {}", snip(&body)),
            }
        }
    }

    /// One request for the page positions `group`; answers fill the empty slots of `out`. A part
    /// of the page carries the rest of the page as context.
    #[allow(clippy::too_many_arguments)]
    fn attempt(
        &self,
        task: Task,
        lines: &[String],
        ids: &[String],
        group: &[usize],
        context: &[String],
        strict: bool,
        extras: &PageExtras,
        out: &mut Outcome,
    ) -> Result<()> {
        out.calls += 1;
        let gi: Vec<String> = group.iter().map(|&i| ids[i].clone()).collect();
        let gl: Vec<String> = group.iter().map(|&i| lines[i].clone()).collect();
        let ctx: Vec<String> = if group.len() == lines.len() {
            context.to_vec()
        } else {
            context
                .iter()
                .cloned()
                .chain(
                    (0..lines.len())
                        .filter(|i| !group.contains(i))
                        .map(|i| lines[i].clone()),
                )
                .collect()
        };
        let content = self.request(task, &gi, &gl, &ctx, strict, extras)?;
        let got = parse_reply(&content, &gi);
        if got.len() < gi.len() {
            tracing::debug!(
                got = got.len(),
                want = gi.len(),
                reply = %snip(&content),
                "translator reply incomplete"
            );
        }
        for (k, t) in got {
            out.lines[group[k]].get_or_insert(t);
        }
        Ok(())
    }

    /// Translate `lines` by id. A reply missing some ids is completed by: the missing lines again
    /// with a stricter prompt, then halves of what is still missing, then single lines. Only the
    /// first request's error fails the call; a failing fallback keeps what was answered.
    pub fn translate(
        &self,
        task: Task,
        lines: &[String],
        context: &[String],
        extras: &PageExtras,
    ) -> Result<Outcome> {
        let n = lines.len();
        let mut out = Outcome {
            lines: vec![None; n],
            ..Outcome::default()
        };
        if n == 0 {
            return Ok(out);
        }
        let ids = prompt::ids(n);
        let all: Vec<usize> = (0..n).collect();
        self.attempt(task, lines, &ids, &all, context, false, extras, &mut out)?;
        out.first = n - out.missing();
        if out.first < n {
            tracing::warn!(
                answered = out.first,
                lines = n,
                "translator reply incomplete, retrying the missing lines"
            );
        }
        let missing = |o: &Outcome| (0..n).filter(|&i| o.lines[i].is_none()).collect::<Vec<_>>();
        for round in 0..3 {
            let m = missing(&out);
            if m.is_empty() {
                break;
            }
            let groups: Vec<Vec<usize>> = match round {
                0 => vec![m],
                1 if m.len() > 2 => {
                    let h = m.len().div_ceil(2);
                    vec![m[..h].to_vec(), m[h..].to_vec()]
                }
                1 => continue,
                _ => m.into_iter().map(|i| vec![i]).collect(),
            };
            for g in groups {
                if let Err(e) = self.attempt(task, lines, &ids, &g, context, true, extras, &mut out)
                {
                    tracing::warn!(error = %format!("{e:#}"), "translator fallback request failed");
                    return Ok(out);
                }
            }
        }
        Ok(out)
    }

    /// The `response_format` level negotiated so far.
    pub fn mode(&self) -> &'static str {
        self.negotiated().format_name()
    }

    pub fn translate_page_ctx(
        &self,
        lines: &[String],
        context: &[String],
        extras: &PageExtras,
    ) -> Result<Vec<Option<String>>> {
        Ok(self.translate(Task::Page, lines, context, extras)?.lines)
    }

    /// SFX get neither instructions nor the image (style rules for dialogue do not apply);
    /// `source_lang` names the page language in the prompt ("" = not decided).
    pub fn translate_sfx(
        &self,
        lines: &[String],
        source_lang: &str,
    ) -> Result<Vec<Option<String>>> {
        let extras = PageExtras {
            source_lang: source_lang.to_string(),
            ..PageExtras::default()
        };
        Ok(self.translate(Task::Sfx, lines, &[], &extras)?.lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: usize) -> Vec<String> {
        prompt::ids(n)
    }
    fn got(content: &str, n: usize) -> Vec<Option<String>> {
        let m = parse_reply(content, &ids(n));
        (0..n).map(|i| m.get(&i).cloned()).collect()
    }
    fn s(x: &str) -> Option<String> {
        Some(x.to_string())
    }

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
    fn parser_maps_by_id() {
        let ab = vec![s("a"), s("b")];
        assert_eq!(got(r#"{"1": "a", "2": "b"}"#, 2), ab);
        assert_eq!(got("Sure!\n```json\n{\"2\":\"b\",\"1\":\"a\"}\n```", 2), ab);
        assert_eq!(
            got("[json]\n{\"blocks\": {\"1\": \"a\", \"2\": \"b\"}}", 2),
            ab
        );
        assert_eq!(
            got(r#"[{"id": 1, "text": "a"}, {"id": "2", "text": "b"}]"#, 2),
            ab
        );
        // a model that drops the zero padding still maps
        let g = got(r#"{"1": "a", "10": "j"}"#, 10);
        assert_eq!((g[0].clone(), g[9].clone()), (s("a"), s("j")));
        // a bare array maps by position only when its length is exact
        assert_eq!(got(r#"["a", "b"]"#, 2), ab);
        assert_eq!(got(r#"["a", "b", "c"]"#, 2), vec![None, None]);
        // null = empty answer (an unreadable SFX), not a missing one
        assert_eq!(got(r#"{"1": null, "2": "b"}"#, 2), vec![s(""), s("b")]);
    }

    #[test]
    fn parser_keeps_partial_answers() {
        // the owner's log: an extra / missing / merged item no longer shifts the rest
        assert_eq!(
            got(r#"{"1": "a", "3": "c", "4": "x"}"#, 3),
            vec![s("a"), None, s("c")]
        );
        // a looping model cut off by max_tokens keeps the complete pairs
        assert_eq!(
            got(r#"{"1": "Hey!", "2": "WOOOOOOOOOOOOOOOO"#, 3),
            vec![s("Hey!"), None, None]
        );
        // numbered lines (endpoints without JSON mode)
        assert_eq!(
            got("Here you go:\n1. Morning!\n02) \"Walk home?\"\n3: Sure", 3),
            vec![s("Morning!"), s("Walk home?"), s("Sure")]
        );
        assert_eq!(got("[すす\n\"Can I look?\"", 2), vec![None, None]);
    }

    #[test]
    fn schema_is_exact_and_steps_down() {
        let (i, l) = (ids(2), vec!["おはよう".to_string(), "x".to_string()]);
        let f = response_format(0, &i, &l).unwrap();
        let sch = &f["json_schema"]["schema"];
        assert_eq!(sch["required"], json!(["1", "2"]));
        assert_eq!(sch["additionalProperties"], json!(false));
        assert_eq!(sch["properties"]["1"]["maxLength"], json!(56));
        let f = response_format(1, &i, &l).unwrap();
        assert!(
            f["json_schema"]["schema"]["properties"]["1"]
                .get("maxLength")
                .is_none()
        );
        assert_eq!(response_format(2, &i, &l).unwrap()["type"], "json_object");
        assert!(response_format(PLAIN, &i, &l).is_none());
    }
}

#[cfg(test)]
mod ladder_tests;
