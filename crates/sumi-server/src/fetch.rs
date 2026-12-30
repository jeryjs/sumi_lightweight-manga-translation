//! Server-side image fetch (`image.url`). Runs on `spawn_blocking`; per-request headers are used
//! once for the request and never stored in job state or logged.

use std::sync::Arc;
use std::time::Duration;

use crate::state::{State, complete_fetch};

pub(crate) fn spawn_fetch(
    st: Arc<State>,
    url_id: String,
    token: u64,
    url: String,
    headers: Vec<(String, String)>,
) {
    tokio::task::spawn_blocking(move || {
        // --test-hooks --fail-fetch: deterministic failure, no network
        let res = match st.hooks.fail_fetch.as_deref() {
            Some("forbidden") => Err((
                "fetch_forbidden",
                "injected fetch failure (forbidden)".to_string(),
            )),
            Some("bad_image") => Err((
                "fetch_bad_image",
                "injected fetch failure (bad_image)".to_string(),
            )),
            Some(_) => Err((
                "fetch_timeout",
                "injected fetch failure (timeout)".to_string(),
            )),
            None => fetch_bytes(&url, &headers, &st),
        };
        complete_fetch(&st, &url_id, token, res);
    });
}

fn fetch_bytes(
    url: &str,
    headers: &[(String, String)],
    st: &State,
) -> Result<Vec<u8>, (&'static str, String)> {
    let timeout = Duration::from_secs_f64(st.settings.fetch_timeout_secs.max(0.05));
    let config = ureq::Agent::config_builder()
        .tls_config(sumi_runtime::http::tls_config())
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .max_redirects(5)
        .build();
    let agent = ureq::Agent::new_with_config(config);
    let mut req = agent.get(url);
    for (k, v) in headers {
        req = req.header(k.as_str(), v.as_str());
    }
    let mut resp = match req.call() {
        Ok(r) => r,
        Err(e) => return Err(map_err(&e)),
    };
    let status = resp.status().as_u16();
    if status >= 400 {
        if status < 500 {
            return Err(("fetch_forbidden", format!("source answered HTTP {status}")));
        }
        return Err((
            "fetch_timeout",
            format!("source answered HTTP {status} (transient)"),
        ));
    }
    let limit = st.settings.max_upload_bytes;
    let data = match resp
        .body_mut()
        .with_config()
        .limit(limit.saturating_add(1))
        .read_to_vec()
    {
        Ok(d) => d,
        Err(e) => return Err(map_err(&e)),
    };
    if data.len() as u64 > limit {
        return Err(("too_large", "fetched image exceeds max_upload_bytes".into()));
    }
    if crate::runner::image_size(&data).is_none() {
        return Err((
            "fetch_bad_image",
            "fetched bytes are not a decodable image".into(),
        ));
    }
    Ok(data)
}

fn map_err(e: &ureq::Error) -> (&'static str, String) {
    match e {
        ureq::Error::StatusCode(code) => {
            let code = *code;
            if (400..500).contains(&code) {
                ("fetch_forbidden", format!("source answered HTTP {code}"))
            } else {
                (
                    "fetch_timeout",
                    format!("source answered HTTP {code} (transient)"),
                )
            }
        }
        ureq::Error::BodyExceedsLimit(n) => (
            "too_large",
            format!("fetched image exceeds max_upload_bytes ({n})"),
        ),
        other => ("fetch_timeout", format!("fetch failed: {other}")),
    }
}
