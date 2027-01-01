//! Protocol v1 wire types: canonical options, job ids, request validation, errors.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::Settings;

pub const STAGES: [&str; 6] = ["detect", "ocr", "translate", "inpaint", "letter", "sfx"];

fn deps(stage: &str) -> &'static [&'static str] {
    match stage {
        "detect" => &[],
        "ocr" => &["detect"],
        "translate" => &["ocr"],
        "inpaint" => &["detect"],
        "letter" => &["translate", "inpaint"],
        "sfx" => &["translate", "inpaint"],
        _ => &[],
    }
}

/// Requested stages plus their dependencies, in run order.
pub fn stage_closure(given: &[String]) -> Vec<String> {
    let mut need: Vec<&str> = Vec::new();
    let mut todo: Vec<&str> = given.iter().map(String::as_str).collect();
    while let Some(s) = todo.pop() {
        if !need.contains(&s) {
            need.push(s);
            todo.extend_from_slice(deps(s));
        }
    }
    STAGES
        .iter()
        .filter(|s| need.contains(s))
        .map(|s| s.to_string())
        .collect()
}

/// Canonical options: every option present, stages closed + ordered, keys sorted (field order),
/// no whitespace. Must match `json.dumps(opts, sort_keys=True, separators=(",", ":"))`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CanonicalOptions {
    pub debug_boxes: bool,
    pub format: String,
    /// trimmed custom instructions ("" = none)
    pub instructions: String,
    pub quality: u32,
    pub source_lang: String,
    pub stages: Vec<String>,
    pub target_lang: String,
    /// send the current page image to a vision translator
    pub vision: bool,
}

impl CanonicalOptions {
    pub fn canon(&self) -> String {
        serde_json::to_string(self).expect("canonical options serialize")
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

/// `engine_version` is the run's identity (crate::identity): models, backend, build.
pub fn image_job_id(image_sha: &str, opts: &CanonicalOptions, engine_version: &str) -> String {
    sha256_hex(format!("{image_sha}\n{}\n{engine_version}", opts.canon()).as_bytes())
}

pub fn url_job_id(url: &str, opts: &CanonicalOptions, engine_version: &str) -> String {
    sha256_hex(format!("url\n{url}\n{}\n{engine_version}", opts.canon()).as_bytes())
}

pub fn is_sha(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn is_bcp47(s: &str) -> bool {
    let mut parts = s.split('-');
    let Some(first) = parts.next() else {
        return false;
    };
    if !(2..=3).contains(&first.len()) || !first.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    parts.all(|p| (1..=8).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_alphanumeric()))
}

#[derive(Debug, Clone)]
pub struct Position {
    pub series: String,
    pub chapter: f64,
    pub chapter_key: String,
    pub page: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ContextReq {
    pub position: Option<Position>,
    pub depth: Option<u32>,
}

#[derive(Debug, Clone)]
pub enum ImageRef {
    Upload {
        sha256: String,
    },
    Url {
        url: String,
        headers: Vec<(String, String)>,
    },
}

#[derive(Debug, Clone)]
pub struct CreateRequest {
    pub image: ImageRef,
    pub options: CanonicalOptions,
    pub context: ContextReq,
    pub priority_stream: bool,
    pub force: bool,
}

fn obj<'a>(v: &'a Value, ctx: &str) -> Result<&'a serde_json::Map<String, Value>, String> {
    v.as_object()
        .ok_or_else(|| format!("{ctx} must be an object"))
}

/// A field that is missing or JSON `null` is absent (forward-compatible clients may send nulls).
fn present<'a>(o: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a Value> {
    o.get(key).filter(|v| !v.is_null())
}

fn opt_str<'a>(
    o: &'a serde_json::Map<String, Value>,
    key: &str,
    ctx: &str,
) -> Result<Option<&'a str>, String> {
    match present(o, key) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(format!("{ctx}.{key} must be a string")),
    }
}

fn parse_position(v: &Value) -> Result<Position, String> {
    let o = obj(v, "position")?;
    let series = match o.get("series") {
        Some(Value::String(s)) if is_sha(s) => s.clone(),
        _ => return Err("position.series must be a lowercase hex sha256".into()),
    };
    let chapter = match o.get("chapter") {
        Some(Value::Number(n)) => n
            .as_f64()
            .filter(|f| f.is_finite())
            .ok_or("position.chapter must be a number")?,
        _ => return Err("position.chapter must be a number".into()),
    };
    let chapter_key = match o.get("chapter_key") {
        Some(Value::String(s)) if is_sha(s) => s.clone(),
        _ => return Err("position.chapter_key must be a lowercase hex sha256".into()),
    };
    let page = match o.get("page") {
        Some(Value::Number(n)) => n
            .as_u64()
            .ok_or("position.page must be a non-negative integer")?,
        _ => return Err("position.page must be a non-negative integer".into()),
    };
    Ok(Position {
        series,
        chapter,
        chapter_key,
        page,
    })
}

fn parse_options(v: &Value, s: &Settings) -> Result<CanonicalOptions, String> {
    let o = obj(v, "options")?;
    let source_lang = match opt_str(o, "source_lang", "options")? {
        Some(x) if x == "auto" || is_bcp47(x) => {
            // a regional tag (pt-BR) is served by its primary language
            let primary = x.split('-').next().unwrap_or(x);
            if x != "auto" && !s.languages_source.iter().any(|l| l == x || l == primary) {
                return Err(format!("unsupported source_lang {x}"));
            }
            x.to_string()
        }
        Some(x) => return Err(format!("unsupported source_lang {x}")),
        None => s.defaults.source_lang.clone(),
    };
    let target_lang = match opt_str(o, "target_lang", "options")? {
        Some(x) if is_bcp47(x) && s.languages_target.iter().any(|l| l == x) => x.to_string(),
        Some(x) => return Err(format!("unsupported target_lang {x}")),
        None => s.defaults.target_lang.clone(),
    };
    let format = match opt_str(o, "format", "options")? {
        Some(x) if s.formats.iter().any(|f| f == x) => x.to_string(),
        Some(x) => return Err(format!("unsupported format {x}")),
        None => s.defaults.format.clone(),
    };
    let quality = match present(o, "quality") {
        None => s.defaults.quality,
        Some(Value::Number(n)) => match n.as_u64() {
            Some(q @ 1..=100) => q as u32,
            _ => return Err("options.quality must be an integer in 1..=100".into()),
        },
        Some(_) => return Err("options.quality must be an integer in 1..=100".into()),
    };
    let stages = match present(o, "stages") {
        None => STAGES.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        Some(Value::Array(a)) => {
            if a.is_empty() {
                return Err("options.stages must not be empty".into());
            }
            let mut given = Vec::with_capacity(a.len());
            for item in a {
                let st = item
                    .as_str()
                    .ok_or("options.stages items must be stage names")?;
                if !STAGES.contains(&st) {
                    return Err(format!("unknown stage {st}"));
                }
                if given.iter().any(|g| g == st) {
                    return Err(format!("duplicate stage {st}"));
                }
                given.push(st.to_string());
            }
            stage_closure(&given)
        }
        Some(_) => return Err("options.stages must be an array".into()),
    };
    let debug_boxes = match present(o, "debug_boxes") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("options.debug_boxes must be a boolean".into()),
    };
    let instructions = match opt_str(o, "instructions", "options")? {
        Some(x) => x.trim().to_string(),
        None => s.defaults.instructions.trim().to_string(),
    };
    let n = instructions.chars().count();
    if n > crate::config::MAX_INSTRUCTIONS {
        return Err(format!(
            "options.instructions has {n} characters, at most {} are allowed",
            crate::config::MAX_INSTRUCTIONS
        ));
    }
    let vision = match present(o, "vision") {
        None => s.defaults.vision,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("options.vision must be a boolean".into()),
    };
    Ok(CanonicalOptions {
        debug_boxes,
        format,
        instructions,
        quality,
        source_lang,
        stages,
        target_lang,
        vision,
    })
}

/// Validate a `POST /v1/jobs` body against the (lenient, forward-compatible) protocol schema.
pub fn parse_create(body: &Value, s: &Settings) -> Result<CreateRequest, String> {
    let b = obj(body, "body")?;
    let image_v = b.get("image").ok_or("image is required")?;
    let im = obj(image_v, "image")?;
    let has_sha = im.contains_key("sha256");
    let has_url = im.contains_key("url");
    let image = match (has_sha, has_url) {
        (true, true) => return Err("image must be either sha256 or url, not both".into()),
        (false, false) => return Err("image requires sha256 or url".into()),
        (true, false) => {
            let sha = im
                .get("sha256")
                .and_then(Value::as_str)
                .filter(|s| is_sha(s));
            let sha = sha.ok_or("image.sha256 must be a lowercase hex sha256")?;
            ImageRef::Upload {
                sha256: sha.to_string(),
            }
        }
        (false, true) => {
            let url = match im.get("url") {
                Some(Value::String(u)) if u.starts_with("http://") || u.starts_with("https://") => {
                    u.clone()
                }
                _ => return Err("image.url must be an http(s) URL".into()),
            };
            let mut headers = Vec::new();
            if let Some(h) = present(im, "headers") {
                let ho = h.as_object().ok_or("image.headers must be an object")?;
                for (k, v) in ho {
                    let val = v.as_str().ok_or("image.headers values must be strings")?;
                    headers.push((k.clone(), val.to_string()));
                }
            }
            ImageRef::Url { url, headers }
        }
    };
    let options = match present(b, "options") {
        None => parse_options(&Value::Object(Default::default()), s)?,
        Some(v) => parse_options(v, s)?,
    };
    let mut context = ContextReq::default();
    if let Some(cv) = present(b, "context") {
        let co = obj(cv, "context")?;
        if let Some(p) = present(co, "position") {
            context.position = Some(parse_position(p)?);
        }
        if let Some(d) = present(co, "depth") {
            let d = d
                .as_u64()
                .ok_or("context.depth must be a non-negative integer")?;
            if d > s.context.max_depth as u64 {
                return Err(format!(
                    "context.depth {d} > max_depth {}",
                    s.context.max_depth
                ));
            }
            context.depth = Some(d as u32);
        }
        for k in ["client", "source_id", "manga"] {
            let _ = opt_str(co, k, "context")?;
        }
    }
    let priority_stream = match present(b, "priority") {
        None => false,
        Some(Value::String(p)) if p == "stream" => true,
        Some(Value::String(p)) if p == "background" => false,
        Some(_) => return Err("priority must be 'stream' or 'background'".into()),
    };
    let force = match present(b, "force") {
        None => false,
        Some(Value::Bool(v)) => *v,
        Some(_) => return Err("force must be a boolean".into()),
    };
    Ok(CreateRequest {
        image,
        options,
        context,
        priority_stream,
        force,
    })
}

// ---------------------------------------------------------------- errors

pub fn retryable(code: &str) -> bool {
    matches!(
        code,
        "blob_missing" | "hash_mismatch" | "fetch_timeout" | "busy" | "cancelled" | "internal"
    )
}

pub fn http_status(code: &str) -> u16 {
    match code {
        "unauthorized" => 401,
        "bad_request" => 400,
        "not_found" => 404,
        "blob_missing" => 409,
        "hash_mismatch" => 400,
        "too_large" => 413,
        "unsupported_image" => 415,
        "fetch_forbidden" | "fetch_bad_image" => 502,
        "fetch_timeout" => 504,
        "busy" => 503,
        "cancelled" => 409,
        _ => 500,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorObj {
    pub code: String,
    pub message: String,
    pub stage: Option<String>,
    pub retryable: bool,
    pub request_id: String,
}

impl ErrorObj {
    pub fn new(
        code: &str,
        message: impl Into<String>,
        stage: Option<String>,
        request_id: &str,
    ) -> Self {
        Self {
            code: code.to_string(),
            message: message.into(),
            stage,
            retryable: retryable(code),
            request_id: request_id.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ApiError {
    pub code: &'static str,
    pub message: String,
    pub stage: Option<String>,
    pub headers: Vec<(String, String)>,
}

impl ApiError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            stage: None,
            headers: Vec::new(),
        }
    }
    pub fn with_header(mut self, k: &str, v: impl Into<String>) -> Self {
        self.headers.push((k.to_string(), v.into()));
        self
    }
    pub fn bad_request(m: impl Into<String>) -> Self {
        Self::new("bad_request", m)
    }
    pub fn not_found(m: impl Into<String>) -> Self {
        Self::new("not_found", m)
    }
    pub fn internal(m: impl Into<String>) -> Self {
        Self::new("internal", m)
    }
    pub fn blob_missing(m: impl Into<String>) -> Self {
        Self::new("blob_missing", m)
    }
    pub fn unauthorized() -> Self {
        Self::new("unauthorized", "missing or wrong bearer token")
            .with_header("WWW-Authenticate", "Bearer realm=\"sumi\"")
    }
    pub fn busy(retry_after_s: u64) -> Self {
        Self::new("busy", "queue full").with_header("Retry-After", retry_after_s.to_string())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CreateResp {
    pub id: String,
    pub state: &'static str,
    pub result: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ContextUsed {
    pub chapter: f64,
    pub page: u64,
    pub kind: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closure_matches_protocol() {
        let v = |xs: &[&str]| stage_closure(&xs.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(
            v(&["letter"]),
            ["detect", "ocr", "translate", "inpaint", "letter"]
        );
        assert_eq!(v(&["inpaint"]), ["detect", "inpaint"]);
        assert_eq!(
            v(&["sfx", "detect"]),
            ["detect", "ocr", "translate", "inpaint", "sfx"]
        );
        assert_eq!(v(&["ocr"]), ["detect", "ocr"]);
        let rev: Vec<String> = STAGES.iter().rev().map(|s| s.to_string()).collect();
        assert_eq!(stage_closure(&rev), STAGES);
    }

    #[test]
    fn canonical_json_is_sorted_and_compact() {
        let s = Settings::default();
        let req = parse_create(
            &serde_json::json!({"image": {"sha256": "0".repeat(64)}}),
            &s,
        )
        .unwrap();
        assert_eq!(
            req.options.canon(),
            r#"{"debug_boxes":false,"format":"webp","instructions":"","quality":95,"source_lang":"auto","stages":["detect","ocr","translate","inpaint","letter","sfx"],"target_lang":"en","vision":false}"#
        );
        let explicit = parse_create(
            &serde_json::json!({"image": {"sha256": "0".repeat(64)}, "options": {"stages": ["sfx", "letter"], "quality": 95, "format": "webp", "target_lang": "en", "source_lang": "auto", "debug_boxes": false, "instructions": "  ", "vision": false}}),
            &s,
        )
        .unwrap();
        assert_eq!(explicit.options, req.options);
    }

    #[test]
    fn validation_rejects_bad_requests() {
        let s = Settings::default();
        let sha = "0".repeat(64);
        for body in [
            serde_json::json!({}),
            serde_json::json!({"image": {"sha256": sha, "url": "https://x"}}),
            serde_json::json!({"image": {"sha256": "ABC"}}),
            serde_json::json!({"image": {"sha256": sha}, "options": {"stages": []}}),
            serde_json::json!({"image": {"sha256": sha}, "options": {"stages": ["detect", "detect"]}}),
            serde_json::json!({"image": {"sha256": sha}, "options": {"stages": ["nope"]}}),
            serde_json::json!({"image": {"sha256": sha}, "options": {"source_lang": "xx"}}),
            serde_json::json!({"image": {"sha256": sha}, "options": {"quality": 0}}),
            serde_json::json!({"image": {"sha256": sha}, "options": {"quality": 95.5}}),
            serde_json::json!({"image": {"sha256": sha}, "context": {"depth": 99}}),
            serde_json::json!({"image": {"sha256": sha}, "priority": "now"}),
        ] {
            assert!(parse_create(&body, &s).is_err(), "accepted {body}");
        }
        // unknown fields are forward-compatible
        let ok = parse_create(
            &serde_json::json!({"image": {"sha256": sha, "future": 1}, "options": {"new_opt": true}, "x": 1}),
            &s,
        );
        assert!(ok.is_ok());
    }

    #[test]
    fn null_fields_are_absent() {
        let s = Settings::default();
        let sha = "0".repeat(64);
        let plain = parse_create(&serde_json::json!({"image": {"sha256": sha}}), &s).unwrap();
        // exactly what the P4 app sent on device
        let nulls = parse_create(
            &serde_json::json!({
                "image": {"sha256": sha, "headers": null},
                "options": {"source_lang": null, "target_lang": null, "format": null, "quality": null, "stages": null, "debug_boxes": null},
                "context": {"position": null, "depth": null, "client": "tachiyomisy", "source_id": null, "manga": null},
                "priority": null,
                "force": null
            }),
            &s,
        )
        .unwrap();
        assert_eq!(nulls.options, plain.options);
        assert_eq!(nulls.context.depth, None);
        assert!(nulls.context.position.is_none());
        assert!(!nulls.priority_stream && !nulls.force);
        for body in [
            serde_json::json!({"image": {"sha256": sha}, "options": null}),
            serde_json::json!({"image": {"sha256": sha}, "context": null}),
        ] {
            assert_eq!(parse_create(&body, &s).unwrap().options, plain.options);
        }
        // null is absent, not a wildcard: required fields and wrong types still fail
        assert!(parse_create(&serde_json::json!({"image": null}), &s).is_err());
        assert!(parse_create(&serde_json::json!({"image": {"sha256": null}}), &s).is_err());
        assert!(
            parse_create(
                &serde_json::json!({"image": {"sha256": sha}, "options": {"source_lang": 1}}),
                &s
            )
            .is_err()
        );
    }

    #[test]
    fn instructions_and_vision_are_canonical() {
        let sha = "0".repeat(64);
        let mut s = Settings::default();
        let p = |b: serde_json::Value, s: &Settings| parse_create(&b, s).map(|r| r.options);
        let plain = p(serde_json::json!({"image": {"sha256": sha}}), &s).unwrap();
        let ins = p(
            serde_json::json!({"image": {"sha256": sha}, "options": {"instructions": " Keep honorifics. "}}),
            &s,
        )
        .unwrap();
        assert_eq!(ins.instructions, "Keep honorifics.");
        assert_ne!(
            image_job_id(&sha, &ins, "V"),
            image_job_id(&sha, &plain, "V")
        );
        let vis = p(
            serde_json::json!({"image": {"sha256": sha}, "options": {"vision": true}}),
            &s,
        )
        .unwrap();
        assert_ne!(
            image_job_id(&sha, &vis, "V"),
            image_job_id(&sha, &plain, "V")
        );
        // exactly 2000 chars passes, 2001 is rejected
        let ok = "あ".repeat(2000);
        assert!(
            p(
                serde_json::json!({"image": {"sha256": sha}, "options": {"instructions": ok}}),
                &s
            )
            .is_ok()
        );
        let long = "a".repeat(2001);
        assert!(
            p(
                serde_json::json!({"image": {"sha256": sha}, "options": {"instructions": long}}),
                &s
            )
            .is_err()
        );
        assert!(
            p(
                serde_json::json!({"image": {"sha256": sha}, "options": {"vision": "yes"}}),
                &s
            )
            .is_err()
        );
        // omitted == server defaults; an explicit "" turns a server default off
        s.defaults.instructions = "Keep honorifics.".into();
        s.defaults.vision = true;
        let d = p(serde_json::json!({"image": {"sha256": sha}}), &s).unwrap();
        assert_eq!(
            (d.instructions.as_str(), d.vision),
            ("Keep honorifics.", true)
        );
        assert_eq!(d, p(serde_json::json!({"image": {"sha256": sha}, "options": {"instructions": "Keep honorifics.", "vision": true}}), &s).unwrap());
        let off = p(serde_json::json!({"image": {"sha256": sha}, "options": {"instructions": "", "vision": false}}), &s).unwrap();
        assert_eq!(off, plain);
    }

    #[test]
    fn job_id_formula() {
        let s = Settings::default();
        let req = parse_create(
            &serde_json::json!({"image": {"sha256": "a".repeat(64)}}),
            &s,
        )
        .unwrap();
        let canon = req.options.canon();
        let want = sha256_hex(format!("{}\n{canon}\nV1", "a".repeat(64)).as_bytes());
        assert_eq!(image_job_id(&"a".repeat(64), &req.options, "V1"), want);
        let want_url = sha256_hex(format!("url\nhttps://e/x.png\n{canon}\nV1").as_bytes());
        assert_eq!(url_job_id("https://e/x.png", &req.options, "V1"), want_url);
        // a different engine identity gives different ids for the same page + options
        assert_ne!(
            image_job_id(&"a".repeat(64), &req.options, "V2"),
            image_job_id(&"a".repeat(64), &req.options, "V1")
        );
        assert_ne!(
            url_job_id("https://e/x.png", &req.options, "V2"),
            url_job_id("https://e/x.png", &req.options, "V1")
        );
    }
}
