//! Endpoint profiles, presets, per-language routing (D40/U6), the model list fetch and the
//! Test probe. Keys arrive resolved: where a key is stored (OS keyring, env var, plaintext) is
//! the host application's business; this crate never reads a config file or a keyring.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::caps::{self, CapSource, Known, Negotiated, TranslatorCaps};
use crate::translate::{OpenAiCompat, OpenAiSettings, PageExtras, TranslateSettings};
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
    /// capabilities resolved for this run, with their sources
    pub caps: TranslatorCaps,
    /// effective reasoning mode
    pub reasoning: String,
    /// the colour-check probe, when vision was not known otherwise
    pub vision_probe: Option<VisionProbe>,
    /// call shapes negotiated by this Test (persisted through the profile's sink)
    pub negotiated: Negotiated,
}

/// Outcome of the colour-check vision probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionProbe {
    /// None = could not tell (network, auth, ...)
    pub result: Option<bool>,
    pub detail: String,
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

/// Test: re-negotiate from scratch, resolve capabilities, translate [`SAMPLE`] with the real
/// client (same call-shape negotiation as pages), run the colour-check vision probe when vision
/// is not known from the override, metadata or presets, and persist the result through the sink.
pub fn probe(s: &OpenAiSettings) -> Result<Probe> {
    let mut s = s.clone();
    s.negotiated = Negotiated::new(&s.base_url, s.model_name());
    s.caps = resolve_caps(&s);
    let sink = s.sink.take();
    let c = OpenAiCompat::from_settings(&s);
    let lines: Vec<String> = SAMPLE.iter().map(|s| s.to_string()).collect();
    let ctx: Vec<String> = SAMPLE_CONTEXT.iter().map(|s| s.to_string()).collect();
    let t = Instant::now();
    let o = c.translate(
        sumi_text::prompt::Task::Page,
        &lines,
        &ctx,
        &PageExtras::default(),
    )?;
    let latency = t.elapsed();
    let mut negotiated = c.negotiated();
    let mut caps = s.caps.clone();
    let vision_probe = (caps.vision.value.is_none()).then(|| probe_vision(&s));
    if let Some(v) = &vision_probe {
        negotiated.probed_vision = v.result;
        if let Some(b) = v.result {
            caps.vision = Known::of(b, CapSource::Probe);
        }
    }
    if let Some(k) = &sink {
        // also when fresh: clears a stale record of an earlier negotiation
        (k.0)(&negotiated);
    }
    Ok(Probe {
        latency,
        mode: negotiated.format_name(),
        first: o.first,
        calls: o.calls,
        missing: o.missing(),
        reply: o.lines.into_iter().map(Option::unwrap_or_default).collect(),
        reasoning: c.reasoning_mode(),
        caps,
        vision_probe,
        negotiated,
    })
}

/// Capability metadata requests: short, so start-up is never held up for long.
pub const CAPS_TIMEOUT: Duration = Duration::from_secs(4);

/// GET/POST returning the body of a 2xx reply; Err = the host could not be reached.
fn fetch(
    agent: &ureq::Agent,
    url: &str,
    key: Option<&str>,
    post: Option<&str>,
) -> std::result::Result<Option<String>, ()> {
    let auth = key.filter(|k| !k.is_empty()).map(|k| format!("Bearer {k}"));
    let resp = match post {
        None => {
            let mut r = agent.get(url).config().http_status_as_error(false).build();
            if let Some(a) = &auth {
                r = r.header("Authorization", a);
            }
            r.call()
        }
        Some(body) => {
            let mut r = agent
                .post(url)
                .config()
                .http_status_as_error(false)
                .build()
                .header("Content-Type", "application/json");
            if let Some(a) = &auth {
                r = r.header("Authorization", a);
            }
            r.send(body.as_bytes())
        }
    };
    let mut resp = resp.map_err(|_| ())?;
    if !(200..300).contains(&resp.status().as_u16()) {
        return Ok(None);
    }
    Ok(resp.body_mut().read_to_string().ok())
}

/// Cloud endpoints publish nothing at the local-server paths; skip those requests.
fn is_cloud(base: &str) -> bool {
    ["googleapis.com", "api.openai.com", "openrouter.ai"]
        .iter()
        .any(|h| base.contains(h))
}

/// Endpoint metadata for the profile's model: OpenRouter `/models`; locally llama-swap
/// `/v1/models`, llama.cpp `/props`, Ollama `/api/show`, LM Studio `/api/v0/models`. Every
/// failure is "unknown"; an unreachable host stops after the first request.
pub fn fetch_caps(s: &OpenAiSettings) -> TranslatorCaps {
    let base = s.base_url.trim_end_matches('/');
    let model = s.model_name();
    let key = s.api_key.as_deref();
    let agent = sumi_runtime::http::agent(Some(CAPS_TIMEOUT), None, None);
    let root = base.strip_suffix("/v1").unwrap_or(base);
    let Ok(models) = fetch(&agent, &format!("{base}/models"), key, None) else {
        return TranslatorCaps::default();
    };
    if base.contains("openrouter.ai") {
        return models
            .and_then(|b| caps::parse_openrouter(&b, model))
            .unwrap_or_default();
    }
    if is_cloud(base) {
        return TranslatorCaps::default();
    }
    let get = |path: &str, post: Option<String>| {
        fetch(&agent, &format!("{root}{path}"), key, post.as_deref())
            .ok()
            .flatten()
    };
    models
        .and_then(|b| caps::parse_llamaswap(&b, model))
        .or_else(|| get("/props", None).and_then(|b| caps::parse_llamacpp_props(&b)))
        .or_else(|| {
            let body = serde_json::json!({ "model": model }).to_string();
            get("/api/show", Some(body)).and_then(|b| caps::parse_ollama_show(&b))
        })
        .or_else(|| get("/api/v0/models", None).and_then(|b| caps::parse_lmstudio(&b, model)))
        .unwrap_or_default()
}

/// Capabilities in resolution order: profile override > metadata > preset knowledge > the last
/// Test probe > unknown (D43).
pub fn resolve_caps(s: &OpenAiSettings) -> TranslatorCaps {
    let n = s.negotiated.for_endpoint(&s.base_url, s.model_name());
    let probe = TranslatorCaps {
        vision: Known {
            value: n.probed_vision,
            source: if n.probed_vision.is_some() {
                CapSource::Probe
            } else {
                CapSource::Unknown
            },
        },
        ..Default::default()
    };
    let c = fetch_caps(s)
        .merge(&caps::preset_caps(s.model_name()))
        .merge(&probe);
    caps::apply_override(c, s.vision)
}

/// Resolve every profile's capabilities in parallel (server and batch start-up) and log them.
pub fn resolve_caps_all(t: &mut TranslateSettings) {
    let found: Vec<(String, TranslatorCaps)> = std::thread::scope(|sc| {
        let hs: Vec<_> = t
            .profiles
            .iter()
            .map(|(n, s)| (n.clone(), sc.spawn(move || resolve_caps(s))))
            .collect();
        hs.into_iter()
            .filter_map(|(n, h)| h.join().ok().map(|c| (n, c)))
            .collect()
    });
    for (n, c) in found {
        if let Some(s) = t.profiles.get_mut(&n) {
            s.caps = c;
            tracing::info!(
                profile = %n,
                vision = ?s.caps.vision.value,
                vision_source = s.caps.vision.source.as_str(),
                via = %s.caps.via,
                reasoning = %s.reasoning_mode(),
                format = s.negotiated.for_endpoint(&s.base_url, s.model_name()).format_name(),
                "translator capabilities"
            );
        }
    }
}

/// Test's colour check: a solid-colour image and "name the colour". 2xx naming it = vision;
/// an image rejection (llama.cpp: HTTP 500 + mmproj) or a wrong answer = no; else unknown.
pub fn probe_vision(s: &OpenAiSettings) -> VisionProbe {
    const COLOURS: [(&str, [u8; 3]); 4] = [
        ("red", [220, 30, 30]),
        ("green", [30, 170, 60]),
        ("blue", [30, 60, 220]),
        ("yellow", [240, 220, 30]),
    ];
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let (name, rgb) = COLOURS[nanos as usize % COLOURS.len()];
    let uri = crate::translate::data_uri("image/png", &solid_png(rgb, 64));
    let mut payload = serde_json::json!({
        "model": s.model_name(),
        "messages": [
            {"role": "system", "content": "You answer with exactly one word."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": "This image is one solid colour. Answer with one word: the colour."},
            ]},
        ],
        "temperature": 0,
    });
    let neg = s.negotiated.for_endpoint(&s.base_url, s.model_name());
    if let Some(e) = caps::plan(s.reasoning, &s.caps.reasoning, &neg).value() {
        payload["reasoning_effort"] = serde_json::json!(e);
    }
    let agent = sumi_runtime::http::agent(Some(s.timeout), None, None);
    let url = format!("{}/chat/completions", s.base_url.trim_end_matches('/'));
    let mut req = agent
        .post(&url)
        .config()
        .http_status_as_error(false)
        .build()
        .header("Content-Type", "application/json");
    if let Some(k) = s.api_key.as_deref().filter(|k| !k.is_empty()) {
        req = req.header("Authorization", &format!("Bearer {k}"));
    }
    let unknown = |detail: String| VisionProbe {
        result: None,
        detail,
    };
    let mut resp = match req.send(payload.to_string().as_bytes()) {
        Ok(r) => r,
        Err(e) => return unknown(format!("request failed: {e}")),
    };
    let status = resp.status().as_u16();
    let body = resp.body_mut().read_to_string().unwrap_or_default();
    let snip: String = body.chars().take(120).collect();
    if (200..300).contains(&status) {
        let v: Value = serde_json::from_str(&body).unwrap_or_default();
        let answer = v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let ok = answer.contains(name);
        return VisionProbe {
            result: Some(ok),
            detail: format!("asked for {name}, answered {answer:?}"),
        };
    }
    if caps::rejects_image(status, &body) {
        return VisionProbe {
            result: Some(false),
            detail: format!("image rejected: HTTP {status}: {snip}"),
        };
    }
    unknown(format!("HTTP {status}: {snip}"))
}

/// A solid-colour RGB PNG (stored deflate; no image codec needed for the probe).
fn solid_png(rgb: [u8; 3], side: u32) -> Vec<u8> {
    // one scanline (filter byte 0, then the pixels), repeated
    let mut row = vec![0u8];
    row.extend(rgb.iter().copied().cycle().take(side as usize * 3));
    let raw = row.repeat(side as usize);
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        let l = b.len() as u16;
        z.extend_from_slice(&l.to_le_bytes());
        z.extend_from_slice(&(!l).to_le_bytes());
        z.extend_from_slice(b);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut ihdr = side.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&side.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    for (ty, data) in [(b"IHDR", &ihdr[..]), (b"IDAT", &z[..]), (b"IEND", &[][..])] {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut c = ty.to_vec();
        c.extend_from_slice(data);
        png.extend_from_slice(&c);
        png.extend_from_slice(&crc32(&c).to_be_bytes());
    }
    png
}

fn crc32(d: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in d {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in d {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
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

    #[test]
    fn probe_png_is_well_formed() {
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        let p = solid_png([1, 2, 3], 64);
        assert_eq!(&p[..8], b"\x89PNG\r\n\x1a\n");
        assert!(p.ends_with(&[0xAE, 0x42, 0x60, 0x82]));
    }
}
