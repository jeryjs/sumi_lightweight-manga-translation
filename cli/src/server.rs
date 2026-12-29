//! `sumi serve`: a small local HTTP API around one loaded engine host.
//!
//! Endpoints:
//!   GET  /health        -> {"ok":true,"version":"..."}
//!   GET  /v1/info       -> resolved stage devices + default options
//!   POST /v1/translate  body = image bytes (JPEG/PNG) -> image/png (lettered page)
//!        ?format=json   -> page metadata (blocks, OCR text, translations, timings) instead
//!        ?uppercase=0&sfx=0   per-request overrides (sfx can only be turned off)
//!
//! The engine loads once at startup; pages go through its GPU queue (one page on the GPU at a
//! time), so the HTTP worker threads may accept requests concurrently.

use std::io::{Cursor, Read};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, anyhow};
use serde::Serialize;
use tiny_http::{Header, Method, Request, Response, Server};

use crate::engine::{self, EngineHost, PipelineOptions};

/// Largest accepted request body.
const MAX_BODY: u64 = 64 * 1024 * 1024;

type Resp = Response<Cursor<Vec<u8>>>;

/// Default listen address: loopback, since this API has no auth (S1 keeps it; flags, env
/// HOST / PORT and `[serve]` in sumi.toml override).
pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 7878;

/// Listener settings for [`serve`].
#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub host: String,
    pub port: u16,
    pub threads: usize,
}

struct State {
    host: EngineHost,
    opts: PipelineOptions,
    devices: String,
}

/// Serve `host` until the process is stopped.
pub fn serve(host: EngineHost, opts: PipelineOptions, so: &ServeOptions) -> Result<()> {
    let addr = sumi_runtime::bind::host_port(&so.host, so.port);
    let server = Arc::new(Server::http(&addr).map_err(|e| anyhow!("binding {addr}: {e}"))?);
    let devices = host.device_summary();
    eprintln!("sumi serve: http://{addr}  ({devices})");
    let state = Arc::new(State {
        host,
        opts,
        devices,
    });
    let workers: Vec<_> = (0..so.threads.max(1))
        .map(|_| {
            let server = Arc::clone(&server);
            let state = Arc::clone(&state);
            std::thread::spawn(move || {
                for req in server.incoming_requests() {
                    handle(&state, req);
                }
            })
        })
        .collect();
    for w in workers {
        let _ = w.join();
    }
    Ok(())
}

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).expect("static header is valid")
}

fn json_resp(status: u16, v: &impl Serialize) -> Resp {
    let body = serde_json::to_vec(v).unwrap_or_else(|_| b"{}".to_vec());
    Response::from_data(body)
        .with_status_code(status)
        .with_header(header("Content-Type", "application/json"))
}

fn error(status: u16, msg: &str) -> Resp {
    json_resp(status, &serde_json::json!({ "error": msg }))
}

fn handle(state: &State, mut req: Request) {
    let t0 = Instant::now();
    let method = req.method().clone();
    let url = req.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((url.as_str(), ""));
    let resp = match (&method, path) {
        (Method::Get, "/health") => json_resp(
            200,
            &serde_json::json!({ "ok": true, "version": env!("CARGO_PKG_VERSION") }),
        ),
        (Method::Get, "/v1/info") => json_resp(
            200,
            &serde_json::json!({ "devices": state.devices, "defaults": state.opts }),
        ),
        (Method::Post, "/v1/translate") => {
            translate(state, &mut req, query).unwrap_or_else(|(code, msg)| error(code, &msg))
        }
        (_, "/health" | "/v1/info" | "/v1/translate") => error(405, "method not allowed"),
        _ => error(404, "not found"),
    };
    eprintln!(
        "{method} {path} -> {} ({:.2}s)",
        resp.status_code().0,
        t0.elapsed().as_secs_f64()
    );
    let _ = req.respond(resp);
}

fn flag(k: &str, v: &str) -> Result<bool, (u16, String)> {
    match v {
        "1" | "true" | "" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err((400, format!("{k} must be 0/1/true/false (got {v:?})"))),
    }
}

fn translate(state: &State, req: &mut Request, query: &str) -> Result<Resp, (u16, String)> {
    let mut opts = state.opts.clone();
    opts.debug = false;
    let mut want_json = false;
    for kv in query.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        match k {
            "format" => {
                want_json = match v {
                    "json" => true,
                    "png" => false,
                    _ => return Err((400, format!("format must be png or json (got {v:?})"))),
                }
            }
            "uppercase" => opts.uppercase = flag(k, v)?,
            // sfx can only be switched off: the stage set is fixed when the engine loads
            "sfx" => opts.sfx = state.opts.sfx && flag(k, v)?,
            _ => return Err((400, format!("unknown query parameter {k:?}"))),
        }
    }
    if req.body_length().is_some_and(|n| n as u64 > MAX_BODY) {
        return Err((413, "image larger than 64 MiB".into()));
    }
    let mut body = Vec::new();
    req.as_reader()
        .take(MAX_BODY + 1)
        .read_to_end(&mut body)
        .map_err(|e| (400, format!("reading body: {e}")))?;
    if body.len() as u64 > MAX_BODY {
        return Err((413, "image larger than 64 MiB".into()));
    }
    if body.is_empty() {
        return Err((400, "empty body: POST the image bytes".into()));
    }
    let img = image::load_from_memory(&body)
        .map_err(|e| (415, format!("decoding image: {e}")))?
        .to_rgb8();
    let page_opts = engine::page_options(&opts, Vec::new());
    let res = state
        .host
        .run_page(img, page_opts)
        .map_err(|e| (500, format!("{e:#}")))?;
    let info = engine::page_info(&res, "request".into(), String::new(), state.host.devices());
    if want_json {
        return Ok(json_resp(200, &info));
    }
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(res.image)
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| (500, format!("encoding png: {e}")))?;
    let timings = serde_json::to_string(&info.timings_s).unwrap_or_default();
    Ok(Response::from_data(png)
        .with_header(header("Content-Type", "image/png"))
        .with_header(header("X-Sumi-Blocks", &info.blocks.len().to_string()))
        .with_header(header("X-Sumi-Timings", &timings)))
}
