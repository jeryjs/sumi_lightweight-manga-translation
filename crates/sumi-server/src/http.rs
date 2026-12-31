//! HTTP/1.1 (+HTTP/2) routing for protocol v1. Bearer auth is checked in middleware for every
//! route, including unknown paths (401 before 404, like the mock).

use std::collections::HashMap;
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{DefaultBodyLimit, Extension, Path, Query, Request, State};
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::Sse;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::Value;

use crate::protocol::{ApiError, ErrorObj, http_status, is_sha, sha256_hex};
use crate::state::{self, State as AppState};

#[derive(Clone)]
struct ReqId(String);

fn new_request_id(st: &AppState) -> String {
    let n = st
        .req_seq
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("{nanos:016x}{n:016x}")
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut d = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        d |= x ^ y;
    }
    d == 0
}

fn json_response(status: u16, value: &Value, rid: &str) -> Response {
    let body = serde_json::to_vec(value).unwrap_or_default();
    let mut resp = Response::builder()
        .status(StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR))
        .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
        .header(header::CONTENT_LENGTH, body.len().to_string())
        .body(Body::from(body))
        .expect("response builds");
    if let Ok(v) = HeaderValue::from_str(rid) {
        resp.headers_mut().insert("x-request-id", v);
    }
    resp
}

fn error_response(e: &ApiError, rid: &str) -> Response {
    let obj = ErrorObj::new(e.code, &e.message, e.stage.clone(), rid);
    let status = http_status(e.code);
    let mut resp = json_response(
        status,
        &serde_json::to_value(&obj).unwrap_or(Value::Null),
        rid,
    );
    for (k, v) in &e.headers {
        if let (Ok(n), Ok(val)) = (HeaderName::try_from(k.as_str()), HeaderValue::from_str(v)) {
            resp.headers_mut().insert(n, val);
        }
    }
    resp
}

fn empty_response(status: u16, rid: &str) -> Response {
    let mut resp = Response::builder()
        .status(StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR))
        .header(header::CONTENT_LENGTH, "0")
        .body(Body::empty())
        .expect("response builds");
    if let Ok(v) = HeaderValue::from_str(rid) {
        resp.headers_mut().insert("x-request-id", v);
    }
    resp
}

async fn auth_mw(State(st): State<Arc<AppState>>, mut req: Request, next: Next) -> Response {
    let rid = new_request_id(&st);
    let want = format!("Bearer {}", st.settings.token);
    let ok = req
        .headers()
        .get(header::AUTHORIZATION)
        .map(|v| v.as_bytes())
        .map(|got| ct_eq(got, want.as_bytes()))
        .unwrap_or(false);
    if !ok {
        return error_response(&ApiError::unauthorized(), &rid);
    }
    req.extensions_mut().insert(ReqId(rid.clone()));
    let mut resp = next.run(req).await;
    if let Ok(v) = HeaderValue::from_str(&rid) {
        resp.headers_mut().insert("x-request-id", v);
    }
    resp
}

pub fn router(st: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/info", get(info))
        .route(
            "/v1/blobs/{sha}",
            get(blob_get).put(blob_put).head(blob_head),
        )
        .route("/v1/jobs", post(create_job))
        .route("/v1/jobs/{id}", get(get_job).delete(delete_job))
        .route("/v1/jobs/{id}/events", get(job_events))
        .fallback(fallback)
        .layer(DefaultBodyLimit::disable())
        .layer(middleware::from_fn_with_state(st.clone(), auth_mw))
        .with_state(st)
}

async fn fallback(Extension(rid): Extension<ReqId>) -> Response {
    error_response(&ApiError::not_found("no such route"), &rid.0)
}

async fn info(State(st): State<Arc<AppState>>, Extension(rid): Extension<ReqId>) -> Response {
    let mut v = state::info_json(&st);
    // optional, additive fields (the info object is open): resolved tier and translator per language
    if let Some(o) = v.as_object_mut() {
        if !st.settings.tier.is_empty() {
            o.insert("tier".into(), serde_json::json!(st.settings.tier));
        }
        if !st.settings.translators.is_empty() {
            o.insert(
                "translators".into(),
                serde_json::json!(st.settings.translators),
            );
        }
        if !st.settings.translator_features.is_empty() {
            o.insert(
                "translator_features".into(),
                serde_json::json!(st.settings.translator_features),
            );
        }
    }
    json_response(200, &v, &rid.0)
}

async fn blob_put(
    State(st): State<Arc<AppState>>,
    Path(digest): Path<String>,
    Extension(rid): Extension<ReqId>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let rid = rid.0;
    if !is_sha(&digest) {
        return error_response(
            &ApiError::bad_request("blob name must be a lowercase hex sha256"),
            &rid,
        );
    }
    let limit = st.settings.max_upload_bytes;
    if let Some(cl) = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        && cl > limit
    {
        return error_response(
            &ApiError::new(
                "too_large",
                format!("{cl} bytes > max_upload_bytes {limit}"),
            ),
            &rid,
        );
    }
    let bytes = match to_bytes(body, (limit.saturating_add(1)) as usize).await {
        Ok(b) => b,
        Err(_) => {
            return error_response(
                &ApiError::new(
                    "too_large",
                    format!("body exceeds max_upload_bytes {limit}"),
                ),
                &rid,
            );
        }
    };
    if bytes.len() as u64 > limit {
        return error_response(
            &ApiError::new(
                "too_large",
                format!("{} bytes > max_upload_bytes {limit}", bytes.len()),
            ),
            &rid,
        );
    }
    if sha256_hex(&bytes) != digest {
        return error_response(
            &ApiError::new("hash_mismatch", "body sha256 does not match the URL"),
            &rid,
        );
    }
    let blobs = st.blobs.clone();
    let sha = digest.clone();
    let res = tokio::task::spawn_blocking(move || blobs.put(&sha, &bytes)).await;
    match res {
        Ok(Ok(put)) => {
            if !put.evicted.is_empty() {
                st.prune_evicted(&put.evicted);
            }
            empty_response(if put.existed { 200 } else { 201 }, &rid)
        }
        Ok(Err(e)) => error_response(&ApiError::internal(format!("blob store: {e}")), &rid),
        Err(e) => error_response(&ApiError::internal(format!("blob write task: {e}")), &rid),
    }
}

fn blob_headers(resp: &mut Response, digest: &str, mime: &str, len: usize) {
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_str(mime).unwrap());
    h.insert(
        header::CONTENT_LENGTH,
        HeaderValue::from_str(&len.to_string()).unwrap(),
    );
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{digest}\"")) {
        h.insert(header::ETAG, etag);
    }
    h.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=31536000, immutable"),
    );
}

async fn blob_get(
    State(st): State<Arc<AppState>>,
    Path(digest): Path<String>,
    Extension(rid): Extension<ReqId>,
    headers: HeaderMap,
) -> Response {
    let rid = rid.0;
    if !is_sha(&digest) {
        return error_response(
            &ApiError::bad_request("blob name must be a lowercase hex sha256"),
            &rid,
        );
    }
    let blobs = st.blobs.clone();
    let sha = digest.clone();
    let data = match tokio::task::spawn_blocking(move || blobs.get(&sha)).await {
        Ok(Some(d)) => d,
        _ => {
            return error_response(
                &ApiError::not_found(format!("blob {digest} not found")),
                &rid,
            );
        }
    };
    let etag = format!("\"{digest}\"");
    if headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        == Some(etag.as_str())
    {
        let mut resp = Response::builder()
            .status(304)
            .body(Body::empty())
            .expect("response builds");
        let h = resp.headers_mut();
        if let Ok(v) = HeaderValue::from_str(&etag) {
            h.insert(header::ETAG, v);
        }
        h.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=31536000, immutable"),
        );
        if let Ok(v) = HeaderValue::from_str(&rid) {
            h.insert("x-request-id", v);
        }
        return resp;
    }
    let mime = crate::blob::mime_of(&data);
    let len = data.len();
    let mut resp = Response::builder()
        .status(200)
        .body(Body::from(data))
        .expect("response builds");
    blob_headers(&mut resp, &digest, mime, len);
    if let Ok(v) = HeaderValue::from_str(&rid) {
        resp.headers_mut().insert("x-request-id", v);
    }
    resp
}

async fn blob_head(
    State(st): State<Arc<AppState>>,
    Path(digest): Path<String>,
    Extension(rid): Extension<ReqId>,
) -> Response {
    let rid = rid.0;
    if !is_sha(&digest) {
        return error_response(
            &ApiError::bad_request("blob name must be a lowercase hex sha256"),
            &rid,
        );
    }
    let blobs = st.blobs.clone();
    let sha = digest.clone();
    let data = match tokio::task::spawn_blocking(move || blobs.get(&sha)).await {
        Ok(Some(d)) => d,
        _ => {
            // HEAD errors carry no body (Content-Length still describes the blob that is missing = 0)
            let mut resp = empty_response(404, &rid);
            if let Ok(v) = HeaderValue::from_str("application/json; charset=utf-8") {
                resp.headers_mut().insert(header::CONTENT_TYPE, v);
            }
            return resp;
        }
    };
    let mime = crate::blob::mime_of(&data);
    let len = data.len();
    let mut resp = Response::builder()
        .status(200)
        .body(Body::empty())
        .expect("response builds");
    blob_headers(&mut resp, &digest, mime, len);
    if let Ok(v) = HeaderValue::from_str(&rid) {
        resp.headers_mut().insert("x-request-id", v);
    }
    resp
}

async fn create_job(
    State(st): State<Arc<AppState>>,
    Extension(rid): Extension<ReqId>,
    body: Body,
) -> Response {
    let rid = rid.0;
    let bytes = match to_bytes(body, 1 << 20).await {
        Ok(b) => b,
        Err(_) => return error_response(&ApiError::bad_request("JSON body too large"), &rid),
    };
    let value: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            return error_response(&ApiError::bad_request(format!("invalid JSON: {e}")), &rid);
        }
    };
    match state::create_job(&st, &value, &rid) {
        Ok((status, resp)) => match serde_json::to_value(&resp) {
            Ok(v) => json_response(status, &v, &rid),
            Err(e) => error_response(&ApiError::internal(format!("serialize: {e}")), &rid),
        },
        Err(e) => {
            // Observability (P4b): a rejected job is otherwise only visible on the phone.
            tracing::warn!(rid = %rid, code = e.code, reason = %e.message, "POST /v1/jobs rejected");
            error_response(&e, &rid)
        }
    }
}

fn parse_wait(st: &AppState, q: &HashMap<String, String>) -> Result<f64, ApiError> {
    match q.get("wait") {
        None => Ok(0.0),
        Some(v) => {
            let w: f64 = v
                .parse()
                .map_err(|_| ApiError::bad_request("wait must be a number of seconds"))?;
            if w.is_nan() || w < 0.0 {
                return Err(ApiError::bad_request("wait must be >= 0"));
            }
            Ok(w.min(st.settings.max_wait_s as f64))
        }
    }
}

async fn get_job(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Extension(rid): Extension<ReqId>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let rid = rid.0;
    let wait = match parse_wait(&st, &q) {
        Ok(w) => w,
        Err(e) => return error_response(&e, &rid),
    };
    match state::get_job_view(&st, &id, wait).await {
        Ok(v) => json_response(200, &v, &rid),
        Err(e) => error_response(&e, &rid),
    }
}

async fn delete_job(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Extension(rid): Extension<ReqId>,
) -> Response {
    let rid = rid.0;
    match state::cancel_job(&st, &id, &rid) {
        Ok(v) => json_response(200, &v, &rid),
        Err(e) => error_response(&e, &rid),
    }
}

async fn job_events(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Extension(rid): Extension<ReqId>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let rid = rid.0;
    let inline = match q.get("inline") {
        None => 0usize,
        Some(v) => match v.parse::<i64>() {
            Ok(n) if n >= 0 => (n as u64).min(st.settings.max_inline_bytes) as usize,
            Ok(_) => return error_response(&ApiError::bad_request("inline must be >= 0"), &rid),
            Err(_) => {
                return error_response(&ApiError::bad_request("inline must be a byte count"), &rid);
            }
        },
    };
    if !state::job_exists(&st, &id) {
        return error_response(&ApiError::not_found(format!("unknown job {id}")), &rid);
    }
    let stream = state::sse_stream(st.clone(), id, inline);
    let mut resp = Sse::new(stream).into_response();
    {
        let h = resp.headers_mut();
        h.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache, no-transform"),
        );
        h.insert("x-accel-buffering", HeaderValue::from_static("no"));
        if let Ok(v) = HeaderValue::from_str(&rid) {
            h.insert("x-request-id", v);
        }
    }
    resp
}
