//! Translator capabilities (vision, reasoning control) and the request policy built on them.
//! Pure: types, metadata parsers and decisions; no I/O (fetching lives in [`crate::profile`]).
//!
//! Resolution order: profile override > endpoint metadata > preset knowledge > probe > unknown.
//! Absent metadata means unknown, never "not supported"; unknown features stay off.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Where a capability value came from (shown by Test).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CapSource {
    Override,
    Metadata,
    Preset,
    Probe,
    #[default]
    Unknown,
}

impl CapSource {
    pub fn as_str(self) -> &'static str {
        match self {
            CapSource::Override => "override",
            CapSource::Metadata => "metadata",
            CapSource::Preset => "preset",
            CapSource::Probe => "probe",
            CapSource::Unknown => "unknown",
        }
    }
}

/// A capability that may be unknown, with its source.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Known {
    /// None = unknown
    pub value: Option<bool>,
    pub source: CapSource,
}

impl Known {
    pub fn yes(source: CapSource) -> Self {
        Self {
            value: Some(true),
            source,
        }
    }
    pub fn no(source: CapSource) -> Self {
        Self {
            value: Some(false),
            source,
        }
    }
    pub fn of(value: bool, source: CapSource) -> Self {
        Self {
            value: Some(value),
            source,
        }
    }
    pub fn is_yes(&self) -> bool {
        self.value == Some(true)
    }
    /// `self` if known, else `other`.
    pub fn or(self, other: Known) -> Known {
        if self.value.is_some() { self } else { other }
    }
}

/// Reasoning levels in increasing order (OpenAI `reasoning_effort` names).
pub const EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

fn effort_rank(e: &str) -> usize {
    EFFORTS.iter().position(|x| *x == e).unwrap_or(usize::MAX)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningCaps {
    /// `reasoning_effort` is accepted and acts
    pub supported: Known,
    /// accepted levels, lowest first (empty = not reported)
    pub efforts: Vec<String>,
    /// reasoning cannot be disabled (OpenRouter `reasoning.mandatory`)
    pub mandatory: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslatorCaps {
    /// accepts an image content part
    pub vision: Known,
    pub reasoning: ReasoningCaps,
    /// metadata endpoint consulted, for Test ("OpenRouter /models", "llama.cpp /props", ...)
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub via: String,
}

impl TranslatorCaps {
    /// Field-wise: known values of `self` win, unknown ones come from `other`.
    pub fn merge(mut self, other: &TranslatorCaps) -> Self {
        self.vision = self.vision.or(other.vision);
        if self.reasoning.supported.value.is_none() {
            self.reasoning.supported = other.reasoning.supported;
            self.reasoning.mandatory |= other.reasoning.mandatory;
        }
        if self.reasoning.efforts.is_empty() {
            self.reasoning.efforts = other.reasoning.efforts.clone();
        }
        if self.via.is_empty() {
            self.via = other.via.clone();
        }
        self
    }
}

/// Profile setting `vision`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VisionPref {
    #[default]
    Auto,
    Yes,
    No,
}

impl VisionPref {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "" | "auto" => Some(Self::Auto),
            "yes" => Some(Self::Yes),
            "no" => Some(Self::No),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Yes => "yes",
            Self::No => "no",
        }
    }
}

/// Profile setting `reasoning`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningPref {
    /// the lowest level that still reasons (e.g. `minimal`); default
    #[default]
    Lowest,
    /// no reasoning (`none`) where the model allows it, else the lowest level
    Off,
    /// send nothing: the provider's default
    Provider,
}

impl ReasoningPref {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "" | "lowest" => Some(Self::Lowest),
            "off" => Some(Self::Off),
            "provider" => Some(Self::Provider),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lowest => "lowest",
            Self::Off => "off",
            Self::Provider => "provider",
        }
    }
}

/// Apply the profile override to resolved caps.
pub fn apply_override(mut caps: TranslatorCaps, vision: VisionPref) -> TranslatorCaps {
    match vision {
        VisionPref::Auto => {}
        VisionPref::Yes => caps.vision = Known::yes(CapSource::Override),
        VisionPref::No => caps.vision = Known::no(CapSource::Override),
    }
    caps
}

/// Unknown reasoning capability: the `reasoning_effort` levels tried in order, then the field is
/// omitted (D43 amended). C2: llama-swap lists no efforts for Gemma4, which then spent every
/// token on hidden reasoning when nothing was sent.
pub const UNKNOWN_LADDER: [&str; 3] = ["none", "minimal", "low"];
/// Last rung of [`UNKNOWN_LADDER`]: no `reasoning_effort` field.
pub const OMITTED: &str = "omitted";

/// A valid persisted `negotiated.reasoning_level`.
pub fn valid_reasoning_level(s: &str) -> bool {
    UNKNOWN_LADDER.contains(&s) || s == OMITTED
}

/// How `reasoning_effort` is chosen for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffortPlan {
    /// capability known, or the provider default asked for: this value (None = send nothing)
    Fixed(Option<String>),
    /// capability unknown: the current ladder rung (None = omitted, the last rung)
    Ladder(Option<String>),
}

impl EffortPlan {
    pub fn value(&self) -> Option<&str> {
        match self {
            Self::Fixed(v) | Self::Ladder(v) => v.as_deref(),
        }
    }
    pub fn is_ladder(&self) -> bool {
        matches!(self, Self::Ladder(_))
    }
}

/// The effort for the next request: `provider` sends nothing; a known capability keeps the
/// lowest-listed-level policy ([`effort`]) unless the field was rejected; an unknown one walks
/// [`UNKNOWN_LADDER`] from the persisted rung.
pub fn plan(pref: ReasoningPref, caps: &ReasoningCaps, neg: &Negotiated) -> EffortPlan {
    if pref == ReasoningPref::Provider {
        return EffortPlan::Fixed(None);
    }
    match caps.supported.value {
        Some(true) if neg.no_reasoning => EffortPlan::Fixed(None),
        Some(true) => EffortPlan::Fixed(effort(pref, caps)),
        Some(false) => EffortPlan::Fixed(None),
        None => EffortPlan::Ladder(
            UNKNOWN_LADDER
                .get(neg.reasoning_rung())
                .map(|s| s.to_string()),
        ),
    }
}

/// The `reasoning_effort` value to send when reasoning support is known, or None (send nothing);
/// never provider-specific objects. Unknown support is handled by [`plan`].
pub fn effort(pref: ReasoningPref, caps: &ReasoningCaps) -> Option<String> {
    if pref == ReasoningPref::Provider || !caps.supported.is_yes() {
        return None;
    }
    let mut levels: Vec<&str> = caps.efforts.iter().map(String::as_str).collect();
    levels.retain(|e| effort_rank(e) != usize::MAX);
    levels.sort_by_key(|e| effort_rank(e));
    if levels.is_empty() {
        // supported but levels unreported: the floor of the standard field
        let e = match pref {
            ReasoningPref::Off if !caps.mandatory => "none",
            _ => "minimal",
        };
        return Some(e.to_string());
    }
    let lowest_real = levels.iter().find(|e| **e != "none").copied();
    let pick = match pref {
        ReasoningPref::Off if !caps.mandatory && levels.contains(&"none") => Some("none"),
        _ => lowest_real.or(levels.first().copied()),
    };
    pick.map(str::to_string)
}

/// Human description of the effective reasoning mode (Test, logs, engine identity).
pub fn effort_desc(pref: ReasoningPref, caps: &ReasoningCaps, neg: &Negotiated) -> String {
    match plan(pref, caps, neg) {
        EffortPlan::Fixed(Some(e)) => format!("reasoning_effort={e}"),
        EffortPlan::Fixed(None) if pref == ReasoningPref::Provider => "provider default".into(),
        EffortPlan::Fixed(None) if caps.supported.value == Some(false) => {
            "provider default (no reasoning control)".into()
        }
        EffortPlan::Fixed(None) => "provider default (reasoning_effort rejected)".into(),
        EffortPlan::Ladder(Some(e)) => format!("reasoning_effort={e} (capability unknown)"),
        EffortPlan::Ladder(None) => {
            "provider default (capability unknown, reasoning_effort rejected)".into()
        }
    }
}

fn efforts_of(v: &Value) -> Vec<String> {
    let mut out: Vec<String> = v
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_ascii_lowercase()))
                .collect()
        })
        .unwrap_or_default();
    out.sort_by_key(|e| effort_rank(e));
    out.dedup();
    out
}

fn find_model<'a>(body: &'a Value, model: &str) -> Option<&'a Value> {
    let items = body["data"]
        .as_array()
        .or_else(|| body["models"].as_array())?;
    let strip = |s: &str| s.trim_start_matches("models/").to_string();
    let want = strip(model);
    items.iter().find(|m| {
        ["id", "name", "model"]
            .iter()
            .filter_map(|k| m[*k].as_str())
            .any(|id| strip(id) == want)
    })
}

fn has_str(v: &Value, s: &str) -> bool {
    v.as_array()
        .is_some_and(|a| a.iter().any(|x| x.as_str() == Some(s)))
}

/// OpenRouter `GET /models`: `architecture.input_modalities`, `supported_parameters`,
/// `reasoning {mandatory, supported_efforts}`.
pub fn parse_openrouter(body: &str, model: &str) -> Option<TranslatorCaps> {
    let v: Value = serde_json::from_str(body).ok()?;
    let m = find_model(&v, model)?;
    let mut c = TranslatorCaps {
        via: "OpenRouter /models".into(),
        ..Default::default()
    };
    let mods = &m["architecture"]["input_modalities"];
    if mods.is_array() {
        c.vision = Known::of(has_str(mods, "image"), CapSource::Metadata);
    }
    let params = &m["supported_parameters"];
    if params.is_array() {
        c.reasoning.supported = Known::of(has_str(params, "reasoning_effort"), CapSource::Metadata);
    }
    let r = &m["reasoning"];
    if r.is_object() {
        c.reasoning.mandatory = r["mandatory"].as_bool().unwrap_or(false);
        c.reasoning.efforts = efforts_of(&r["supported_efforts"]);
    }
    Some(c)
}

/// llama-swap `GET /v1/models`: `capabilities.vision`, `architecture.input_modalities`,
/// `meta.llamaswap.reasoning_efforts` / `meta.llamaswap.reasoning {supported, efforts}`. A model
/// without these fields (never loaded, or text-only) stays unknown.
pub fn parse_llamaswap(body: &str, model: &str) -> Option<TranslatorCaps> {
    let v: Value = serde_json::from_str(body).ok()?;
    let m = find_model(&v, model)?;
    let mut c = TranslatorCaps {
        via: "llama-swap /v1/models".into(),
        ..Default::default()
    };
    if let Some(b) = m["capabilities"]["vision"].as_bool() {
        c.vision = Known::of(b, CapSource::Metadata);
    } else if m["architecture"]["input_modalities"].is_array() {
        let img = has_str(&m["architecture"]["input_modalities"], "image");
        c.vision = Known::of(img, CapSource::Metadata);
    }
    let ls = &m["meta"]["llamaswap"];
    let mut efforts = efforts_of(&ls["reasoning_efforts"]);
    if efforts.is_empty() {
        efforts = efforts_of(&ls["reasoning"]["efforts"]);
    }
    if let Some(s) = ls["reasoning"]["supported"].as_bool() {
        c.reasoning.supported = Known::of(s, CapSource::Metadata);
    } else if !efforts.is_empty() {
        c.reasoning.supported = Known::yes(CapSource::Metadata);
    }
    c.reasoning.efforts = efforts;
    if c.vision.value.is_none() && c.reasoning.supported.value.is_none() {
        return None;
    }
    Some(c)
}

/// llama.cpp `GET /props`: `modalities.vision`, `chat_template_caps.supports_reasoning_effort`
/// and `reasoning_effort_levels`.
pub fn parse_llamacpp_props(body: &str) -> Option<TranslatorCaps> {
    let v: Value = serde_json::from_str(body).ok()?;
    if !(v["modalities"].is_object() || v["chat_template_caps"].is_object()) {
        return None;
    }
    let mut c = TranslatorCaps {
        via: "llama.cpp /props".into(),
        ..Default::default()
    };
    if let Some(b) = v["modalities"]["vision"].as_bool() {
        c.vision = Known::of(b, CapSource::Metadata);
    }
    let t = &v["chat_template_caps"];
    if let Some(b) = t["supports_reasoning_effort"].as_bool() {
        c.reasoning.supported = Known::of(b, CapSource::Metadata);
        c.reasoning.efforts = efforts_of(&t["reasoning_effort_levels"]);
    }
    Some(c)
}

/// Ollama `POST /api/show`: `capabilities: ["completion", "vision", "thinking", ...]`.
pub fn parse_ollama_show(body: &str) -> Option<TranslatorCaps> {
    let v: Value = serde_json::from_str(body).ok()?;
    let caps = &v["capabilities"];
    if !caps.is_array() {
        return None;
    }
    Some(TranslatorCaps {
        vision: Known::of(has_str(caps, "vision"), CapSource::Metadata),
        reasoning: ReasoningCaps {
            supported: Known::of(has_str(caps, "thinking"), CapSource::Metadata),
            ..Default::default()
        },
        via: "Ollama /api/show".into(),
    })
}

/// LM Studio `GET /api/v0/models`: `type` "vlm" | "llm".
pub fn parse_lmstudio(body: &str, model: &str) -> Option<TranslatorCaps> {
    let v: Value = serde_json::from_str(body).ok()?;
    let m = find_model(&v, model)?;
    let t = m["type"].as_str()?;
    Some(TranslatorCaps {
        vision: Known::of(t == "vlm", CapSource::Metadata),
        via: "LM Studio /api/v0/models".into(),
        ..Default::default()
    })
}

/// Built-in knowledge for model families whose endpoints publish no capability fields.
pub fn preset_caps(model: &str) -> TranslatorCaps {
    let m = model.to_ascii_lowercase();
    let m = m.rsplit('/').next().unwrap_or(&m).to_string();
    let known = |efforts: &[&str]| TranslatorCaps {
        vision: Known::yes(CapSource::Preset),
        reasoning: ReasoningCaps {
            supported: Known::yes(CapSource::Preset),
            efforts: efforts.iter().map(|s| s.to_string()).collect(),
            mandatory: false,
        },
        via: String::new(),
    };
    if m.starts_with("gemini-3") || m.starts_with("gpt-5") {
        // Gemini 3 via OpenAI-compat: reasoning_effort -> thinking_level, no documented "none"
        known(&["minimal", "low", "medium", "high"])
    } else {
        TranslatorCaps::default()
    }
}

/// Call shapes an endpoint rejected, persisted per profile by the host so a rejected shape is
/// never sent again. Valid only for the `base_url` + `model` it was negotiated with.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Negotiated {
    pub base_url: String,
    pub model: String,
    /// strictest `response_format` level accepted (0 json_schema .. 3 plain)
    #[serde(default, skip_serializing_if = "is_zero")]
    pub format: u8,
    #[serde(default, skip_serializing_if = "is_false")]
    pub no_max_tokens: bool,
    /// `reasoning_effort` was rejected (capability known)
    #[serde(default, skip_serializing_if = "is_false")]
    pub no_reasoning: bool,
    /// working rung of [`UNKNOWN_LADDER`] when the capability is unknown: None = "none" (never
    /// stepped down), else "minimal" | "low" | "omitted"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_level: Option<String>,
    /// an image content part was rejected
    #[serde(default, skip_serializing_if = "is_false")]
    pub no_vision: bool,
    /// result of Test's colour-check probe (None = not probed)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probed_vision: Option<bool>,
}

fn is_zero(v: &u8) -> bool {
    *v == 0
}
fn is_false(v: &bool) -> bool {
    !*v
}

impl Negotiated {
    /// Fresh state for an endpoint.
    pub fn new(base_url: &str, model: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            model: model.to_string(),
            ..Default::default()
        }
    }
    /// `self` when it was negotiated for this endpoint, else a fresh state.
    pub fn for_endpoint(&self, base_url: &str, model: &str) -> Self {
        if self.base_url == base_url.trim_end_matches('/') && self.model == model {
            self.clone()
        } else {
            Self::new(base_url, model)
        }
    }
    /// Nothing negotiated down yet.
    pub fn is_fresh(&self) -> bool {
        self.format == 0
            && !self.no_max_tokens
            && !self.no_reasoning
            && self.reasoning_level.is_none()
            && !self.no_vision
    }
    /// Rung of [`UNKNOWN_LADDER`] (its length = omitted).
    pub fn reasoning_rung(&self) -> usize {
        match self.reasoning_level.as_deref() {
            None => 0,
            Some(l) => UNKNOWN_LADDER
                .iter()
                .position(|x| *x == l)
                .unwrap_or(UNKNOWN_LADDER.len()),
        }
    }
    /// One rung down the unknown-capability ladder; false = already omitted.
    pub fn step_reasoning(&mut self) -> bool {
        let r = self.reasoning_rung();
        if r >= UNKNOWN_LADDER.len() {
            return false;
        }
        let next = UNKNOWN_LADDER.get(r + 1).copied().unwrap_or(OMITTED);
        self.reasoning_level = Some(next.to_string());
        true
    }
    pub fn format_name(&self) -> &'static str {
        match self.format {
            0 => "json_schema",
            1 => "json_schema (no length caps)",
            2 => "json_object",
            _ => "numbered lines",
        }
    }
}

/// Is an HTTP error a rejection of the image part (llama.cpp: 500 + "mmproj")?
pub fn rejects_image(status: u16, body: &str) -> bool {
    if !(400..600).contains(&status) || status == 401 || status == 403 || status == 429 {
        return false;
    }
    let b = body.to_ascii_lowercase();
    ["image", "vision", "mmproj", "multimodal"]
        .iter()
        .any(|k| b.contains(k))
}

/// Is a 400/422 body a rejection of the reasoning field?
pub fn rejects_reasoning(status: u16, body: &str) -> bool {
    matches!(status, 400 | 422) && body.to_ascii_lowercase().contains("reasoning")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openrouter_metadata() {
        let body = r#"{"data":[{"id":"google/gemini-3.5-flash","architecture":{"input_modalities":["text","image"]},
            "supported_parameters":["reasoning","reasoning_effort","response_format"],
            "reasoning":{"mandatory":true,"supported_efforts":["high","low","minimal"]}},
            {"id":"x/text","architecture":{"input_modalities":["text"]},"supported_parameters":["max_tokens"]}]}"#;
        let c = parse_openrouter(body, "google/gemini-3.5-flash").unwrap();
        assert!(c.vision.is_yes() && c.reasoning.supported.is_yes() && c.reasoning.mandatory);
        assert_eq!(c.reasoning.efforts, ["minimal", "low", "high"]);
        // mandatory reasoning: "off" cannot disable it
        assert_eq!(
            effort(ReasoningPref::Off, &c.reasoning).as_deref(),
            Some("minimal")
        );
        let t = parse_openrouter(body, "x/text").unwrap();
        assert_eq!(t.vision, Known::no(CapSource::Metadata));
        assert_eq!(t.reasoning.supported, Known::no(CapSource::Metadata));
        assert!(parse_openrouter(body, "nope").is_none());
    }

    #[test]
    fn llamaswap_absent_is_unknown() {
        let body = r#"{"data":[{"id":"Assistant-Pepe-8B"},
            {"id":"Gemma4-12B-MTP","capabilities":{"vision":true}},
            {"id":"Qwen4","meta":{"llamaswap":{"reasoning_efforts":["none","low","medium","xhigh"]}}}]}"#;
        assert!(parse_llamaswap(body, "Assistant-Pepe-8B").is_none());
        assert!(
            parse_llamaswap(body, "Gemma4-12B-MTP")
                .unwrap()
                .vision
                .is_yes()
        );
        let q = parse_llamaswap(body, "Qwen4").unwrap();
        assert_eq!(q.vision.value, None);
        assert_eq!(
            effort(ReasoningPref::Off, &q.reasoning).as_deref(),
            Some("none")
        );
        assert_eq!(
            effort(ReasoningPref::Lowest, &q.reasoning).as_deref(),
            Some("low")
        );
        assert_eq!(effort(ReasoningPref::Provider, &q.reasoning), None);
    }

    #[test]
    fn llamacpp_ollama_lmstudio() {
        let p = parse_llamacpp_props(
            r#"{"modalities":{"vision":false},"chat_template_caps":{"supports_reasoning_effort":false,"reasoning_effort_levels":[]}}"#,
        )
        .unwrap();
        assert_eq!(p.vision, Known::no(CapSource::Metadata));
        assert_eq!(effort(ReasoningPref::Lowest, &p.reasoning), None);
        assert!(parse_llamacpp_props(r#"{"error":"x"}"#).is_none());
        let o = parse_ollama_show(r#"{"capabilities":["completion","vision"]}"#).unwrap();
        assert!(o.vision.is_yes() && o.reasoning.supported.value == Some(false));
        let l = parse_lmstudio(r#"{"data":[{"id":"q","type":"vlm"}]}"#, "q").unwrap();
        assert!(l.vision.is_yes());
    }

    #[test]
    fn presets_overrides_and_merge() {
        let g = preset_caps("models/gemini-3.5-flash-lite");
        assert!(g.vision.is_yes());
        assert_eq!(
            effort(ReasoningPref::Off, &g.reasoning).as_deref(),
            Some("minimal")
        );
        assert_eq!(preset_caps("llama"), TranslatorCaps::default());
        let o = apply_override(g.clone(), VisionPref::No);
        assert_eq!(o.vision, Known::no(CapSource::Override));
        let meta = TranslatorCaps {
            vision: Known::no(CapSource::Metadata),
            ..Default::default()
        };
        let m = meta.merge(&g);
        assert_eq!(m.vision.source, CapSource::Metadata);
        assert_eq!(m.reasoning.supported.source, CapSource::Preset);
        assert!(rejects_image(
            500,
            "image input is not supported - hint: provide the mmproj"
        ));
        assert!(!rejects_image(401, "bad key for image endpoint"));
        assert!(rejects_reasoning(400, "Unknown name \"reasoning_effort\""));
    }

    #[test]
    fn unknown_capability_walks_the_ladder() {
        let unknown = ReasoningCaps::default();
        let mut n = Negotiated::new("http://h/v1", "m");
        let p = |n: &Negotiated| plan(ReasoningPref::Lowest, &unknown, n);
        assert_eq!(p(&n), EffortPlan::Ladder(Some("none".into())));
        // "off" and the default behave the same when the capability is unknown
        assert_eq!(plan(ReasoningPref::Off, &unknown, &n), p(&n));
        assert_eq!(
            plan(ReasoningPref::Provider, &unknown, &n),
            EffortPlan::Fixed(None)
        );
        let mut seen = vec![];
        while n.step_reasoning() {
            seen.push(n.reasoning_level.clone().unwrap());
            assert!(!n.is_fresh());
        }
        assert_eq!(seen, ["minimal", "low", "omitted"]);
        assert_eq!(p(&n), EffortPlan::Ladder(None));
        assert!(effort_desc(ReasoningPref::Lowest, &unknown, &n).starts_with("provider default"));
        assert!(valid_reasoning_level("low") && valid_reasoning_level(OMITTED));
        assert!(!valid_reasoning_level("high"));
        // known capability: unchanged policy, ladder state ignored
        let known = ReasoningCaps {
            supported: Known::yes(CapSource::Preset),
            efforts: vec!["minimal".into(), "low".into()],
            mandatory: false,
        };
        assert_eq!(
            plan(ReasoningPref::Lowest, &known, &n),
            EffortPlan::Fixed(Some("minimal".into()))
        );
        let no = ReasoningCaps {
            supported: Known::no(CapSource::Metadata),
            ..Default::default()
        };
        assert_eq!(plan(ReasoningPref::Off, &no, &n), EffortPlan::Fixed(None));
        // reset on endpoint change
        assert!(
            n.for_endpoint("http://h/v1", "other")
                .reasoning_level
                .is_none()
        );
    }

    #[test]
    fn negotiation_resets_on_endpoint_change() {
        let mut n = Negotiated::new("http://h/v1/", "m");
        assert!(n.is_fresh());
        n.no_reasoning = true;
        n.format = 2;
        assert_eq!(n.for_endpoint("http://h/v1", "m"), n);
        assert!(n.for_endpoint("http://h/v1", "other").is_fresh());
        assert!(n.for_endpoint("http://x/v1", "m").is_fresh());
        assert_eq!(n.format_name(), "json_object");
    }
}
