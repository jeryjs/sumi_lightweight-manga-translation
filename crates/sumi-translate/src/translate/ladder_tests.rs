//! D43 amended: the unknown-capability reasoning ladder against a scripted mock endpoint.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};

use super::{OpenAiCompat, OpenAiSettings, PageExtras};
use crate::caps::{CapSource, Known, Negotiated, ReasoningCaps, ReasoningPref, TranslatorCaps};
use crate::translate::NegotiationSink;
use sumi_text::prompt::Task;

type Reqs = Arc<Mutex<Vec<Value>>>;

/// HTTP server answering each chat request with `reply(request_json, n)`.
fn mock(reply: impl Fn(&Value, usize) -> (u16, String) + Send + 'static) -> (String, Reqs) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", l.local_addr().unwrap());
    let reqs: Reqs = Arc::default();
    let r2 = reqs.clone();
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { break };
            let mut rd = BufReader::new(s.try_clone().unwrap());
            let mut len = 0;
            loop {
                let mut line = String::new();
                if rd.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                let lc = line.to_ascii_lowercase();
                if let Some(v) = lc.strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0; len];
            rd.read_exact(&mut body).unwrap();
            let v: Value = serde_json::from_slice(&body).unwrap_or_default();
            let n = {
                let mut g = r2.lock().unwrap();
                g.push(v.clone());
                g.len() - 1
            };
            let (st, b) = reply(&v, n);
            let _ = write!(
                s,
                "HTTP/1.1 {st} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            );
        }
    });
    (url, reqs)
}

fn ok(content: &str, finish: &str) -> (u16, String) {
    let b = json!({"choices": [{"message": {"content": content}, "finish_reason": finish}]});
    (200, b.to_string())
}
const GOOD: &str = r#"{"1": "Hi!"}"#;
fn reject() -> (u16, String) {
    (
        400,
        r#"{"error":"unsupported value for reasoning_effort"}"#.into(),
    )
}

fn client(
    url: &str,
    caps: TranslatorCaps,
    pref: ReasoningPref,
    neg: Negotiated,
) -> (OpenAiCompat, Arc<Mutex<Vec<Negotiated>>>) {
    let saved: Arc<Mutex<Vec<Negotiated>>> = Arc::default();
    let s2 = saved.clone();
    let s = OpenAiSettings {
        base_url: url.into(),
        api_key: Some("k".into()),
        model: Some("m".into()),
        timeout: Duration::from_secs(10),
        caps,
        reasoning: pref,
        negotiated: neg,
        sink: Some(NegotiationSink(Arc::new(move |n| {
            s2.lock().unwrap().push(n.clone())
        }))),
        ..Default::default()
    };
    (OpenAiCompat::from_settings(&s), saved)
}

fn run(c: &OpenAiCompat) -> Vec<Option<String>> {
    c.translate(Task::Page, &["やあ".into()], &[], &PageExtras::default())
        .unwrap()
        .lines
}

fn efforts(r: &Reqs) -> Vec<Option<String>> {
    r.lock()
        .unwrap()
        .iter()
        .map(|v| v["reasoning_effort"].as_str().map(String::from))
        .collect()
}
fn s(x: &str) -> Option<String> {
    Some(x.into())
}
fn last_level(saved: &Arc<Mutex<Vec<Negotiated>>>) -> Option<String> {
    saved
        .lock()
        .unwrap()
        .last()
        .and_then(|n| n.reasoning_level.clone())
}

#[test]
fn unknown_sends_none_first() {
    let (url, reqs) = mock(|_, _| ok(GOOD, "stop"));
    let (c, saved) = client(
        &url,
        Default::default(),
        ReasoningPref::Lowest,
        Negotiated::default(),
    );
    assert_eq!(run(&c), vec![s("Hi!")]);
    assert_eq!(efforts(&reqs), vec![s("none")]);
    assert!(saved.lock().unwrap().is_empty(), "nothing to persist");
    assert_eq!(
        c.reasoning_mode(),
        "reasoning_effort=none (capability unknown)"
    );
}

#[test]
fn every_rung_on_400() {
    // rejected levels step down one at a time and the working one is persisted
    for (rejects, want, level) in [
        (1, vec![s("none"), s("minimal")], s("minimal")),
        (2, vec![s("none"), s("minimal"), s("low")], s("low")),
        (
            3,
            vec![s("none"), s("minimal"), s("low"), None],
            s("omitted"),
        ),
    ] {
        let (url, reqs) = mock(move |_, n| {
            if n < rejects {
                reject()
            } else {
                ok(GOOD, "stop")
            }
        });
        let (c, saved) = client(
            &url,
            Default::default(),
            ReasoningPref::Off,
            Negotiated::default(),
        );
        assert_eq!(run(&c), vec![s("Hi!")]);
        assert_eq!(efforts(&reqs), want);
        assert_eq!(last_level(&saved), level);
        assert!(
            reqs.lock()
                .unwrap()
                .last()
                .unwrap()
                .get("reasoning_effort")
                .is_none()
                == (rejects == 3)
        );
    }
}

#[test]
fn empty_length_reply_is_a_failed_step() {
    let (url, reqs) = mock(|v, _| {
        if v["reasoning_effort"] == "none" {
            ok("", "length")
        } else {
            ok(GOOD, "stop")
        }
    });
    let (c, saved) = client(
        &url,
        Default::default(),
        ReasoningPref::Lowest,
        Negotiated::default(),
    );
    assert_eq!(run(&c), vec![s("Hi!")]);
    assert_eq!(efforts(&reqs), vec![s("none"), s("minimal")]);
    assert_eq!(last_level(&saved), s("minimal"));
}

#[test]
fn omitted_retries_once_with_more_max_tokens() {
    let mut neg = Negotiated::new("x", "m");
    neg.reasoning_level = s("omitted");
    let (url, reqs) = mock(|_, n| {
        if n == 0 {
            ok("", "length")
        } else {
            ok(GOOD, "stop")
        }
    });
    let neg = Negotiated {
        base_url: url.clone(),
        ..neg
    };
    let (c, _) = client(&url, Default::default(), ReasoningPref::Lowest, neg);
    assert_eq!(run(&c), vec![s("Hi!")]);
    let r = reqs.lock().unwrap();
    assert_eq!(r.len(), 2);
    assert!(r.iter().all(|v| v.get("reasoning_effort").is_none()));
    let (a, b) = (
        r[0]["max_tokens"].as_u64().unwrap(),
        r[1]["max_tokens"].as_u64().unwrap(),
    );
    assert!(b > a * 3, "{a} -> {b}");
}

#[test]
fn persisted_level_is_used_and_reset_on_model_change() {
    let (url, reqs) = mock(|_, _| ok(GOOD, "stop"));
    let mut neg = Negotiated::new(&url, "m");
    neg.reasoning_level = s("low");
    let (c, _) = client(&url, Default::default(), ReasoningPref::Lowest, neg.clone());
    run(&c);
    neg.model = "other".into();
    let (c2, _) = client(&url, Default::default(), ReasoningPref::Lowest, neg);
    run(&c2);
    assert_eq!(efforts(&reqs), vec![s("low"), s("none")]);
}

#[test]
fn known_capability_and_provider_unchanged() {
    let known = TranslatorCaps {
        reasoning: ReasoningCaps {
            supported: Known::yes(CapSource::Metadata),
            efforts: vec!["minimal".into(), "high".into()],
            mandatory: false,
        },
        ..Default::default()
    };
    let (url, reqs) = mock(|_, _| ok(GOOD, "stop"));
    let (c, _) = client(
        &url,
        known.clone(),
        ReasoningPref::Lowest,
        Negotiated::default(),
    );
    run(&c);
    let (c, _) = client(
        &url,
        Default::default(),
        ReasoningPref::Provider,
        Negotiated::default(),
    );
    run(&c);
    assert_eq!(efforts(&reqs), vec![s("minimal"), None]);
    // a known-capability rejection still drops the field for good (no ladder)
    let (url, reqs) = mock(|_, n| if n == 0 { reject() } else { ok(GOOD, "stop") });
    let (c, saved) = client(&url, known, ReasoningPref::Lowest, Negotiated::default());
    run(&c);
    assert_eq!(efforts(&reqs), vec![s("minimal"), None]);
    let n = saved.lock().unwrap().last().cloned().unwrap();
    assert!(n.no_reasoning && n.reasoning_level.is_none());
}
