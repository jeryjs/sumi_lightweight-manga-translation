//! The global subscriber: one per process, so this binary holds a single test.

use std::sync::{Arc, Mutex};

use sumi_log::{LevelFilter, LevelSpec, Mode, Options, Source};

#[test]
fn levels_apply_to_every_sink_change_at_runtime_and_keep_job_attribution() {
    let dir = std::env::temp_dir().join(format!("sumi-log-init-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ring = sumi_log::init(Options {
        mode: Mode::Tui,
        dir: Some(dir.clone()),
        level: LevelSpec::defaults(),
    })
    .unwrap();
    assert!(
        sumi_log::init(Options {
            mode: Mode::Tui,
            dir: None,
            level: LevelSpec::defaults()
        })
        .is_err()
    );
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s2 = seen.clone();
    sumi_log::on_level_change(move |l| s2.lock().unwrap().push(l));

    let job = tracing::info_span!("job", id = "j1");
    job.in_scope(|| {
        tracing::debug!("hidden debug");
        tracing::info!(stage = "ocr", "shown info");
    });
    sumi_log::set_level(LevelSpec::uniform("error", Source::Runtime).unwrap()).unwrap();
    job.in_scope(|| {
        tracing::warn!("hidden warn");
        tracing::error!("shown error");
    });
    assert!(
        sumi_log::set_level(LevelSpec {
            sinks: "loud".into(),
            ..LevelSpec::defaults()
        })
        .is_err()
    );
    sumi_log::set_level(LevelSpec::uniform("debug", Source::Runtime).unwrap()).unwrap();
    tracing::debug!(target: "hyper", "hidden noise");
    tracing::info!(target: "hyper", "hyper info");
    job.in_scope(|| tracing::debug!("shown debug"));

    let got: Vec<(String, Option<String>)> = ring
        .since(0, 100)
        .iter()
        .filter(|r| r.target != "sumi_log")
        .map(|r| (r.message.clone(), r.job.as_deref().map(String::from)))
        .collect();
    let j = || Some("j1".to_string());
    assert_eq!(
        got,
        [
            ("shown info".to_string(), j()),
            ("shown error".to_string(), j()),
            ("hyper info".to_string(), None),
            ("shown debug".to_string(), j()),
        ]
    );
    assert_eq!(
        *seen.lock().unwrap(),
        [LevelFilter::INFO, LevelFilter::ERROR, LevelFilter::DEBUG]
    );
    assert_eq!(sumi_log::level().unwrap().sinks, "debug");
    let file = std::fs::read_to_string(dir.join("sumi.log")).unwrap();
    assert!(file.contains("[j1] init: shown error"), "{file}");
    assert!(
        file.contains("INFO  [j1] init: shown info stage=ocr"),
        "{file}"
    );
    assert!(!file.contains("hidden"), "{file}");
}
