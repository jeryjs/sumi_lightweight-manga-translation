//! `sumi download-models` and `sumi models status` (D46): which models the settings need, and
//! fetching them. `--json` gives NDJSON events and a final summary on stdout; progress bars go to
//! stderr only when it is a terminal (never `\r` into a pipe).

use std::io::{IsTerminal, Write};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use anyhow::Result;
use serde_json::json;

use super::doctor::{model_json, wanted};
use super::{coded, emit, exit, mark_partial};
use crate::engine::PipelineOptions;
use crate::models::{self, DlEvent, ModelStatus, human};

/// Which models a download covers.
pub enum Pick {
    /// required/optional under the settings and not installed (default)
    Needed,
    /// every downloadable catalogue model not installed
    All,
    /// these ids (fetched even when present: files are size-checked and skipped)
    Ids(Vec<String>),
}

fn check_ids(st: &[ModelStatus], ids: &[String]) -> Result<()> {
    if let Some(k) = ids.iter().find(|k| !st.iter().any(|m| &m.model.id == *k)) {
        let all: Vec<&str> = st.iter().map(|m| m.model.id.as_str()).collect();
        return Err(coded(
            exit::USAGE,
            "unknown_model",
            format!("unknown model {k:?}; catalogue models: {}", all.join(", ")),
        ));
    }
    Ok(())
}

/// `sumi models status`.
pub fn status(opts: &PipelineOptions, from: &str, json: bool) -> Result<()> {
    let st = models::status(opts);
    let (tier, why) = super::doctor::effective(opts, from);
    if json {
        emit(&json!({
            "ok": true,
            "tier": tier.as_str(),
            "tier_reason": why,
            "source_lang": opts.lang,
            "models_dir": crate::config::models_dir(),
            "missing_required": models::missing_required(opts),
            "models": st.iter().map(model_json).collect::<Vec<_>>(),
        }));
        return Ok(());
    }
    println!(
        "tier {} ({why}), models in {}",
        tier.as_str(),
        crate::config::models_dir().display()
    );
    for m in &st {
        println!(
            "{:<20} {:<9} {:<8} {:<8} {:>9}  {}",
            m.model.id,
            m.model.stage.as_str(),
            if m.present { "ok" } else { "MISSING" },
            m.need.label(),
            human(m.model.bytes()),
            m.why
        );
    }
    Ok(())
}

/// `sumi download-models`.
pub fn download(
    opts: &PipelineOptions,
    from: &str,
    pick: Pick,
    dry_run: bool,
    json: bool,
) -> Result<()> {
    let (_, src) = models::catalog();
    let st = models::status(opts);
    let ort_id = sumi_runtime::ortfetch::ID;
    let root = crate::config::project_root();
    // ONNX Runtime: a pseudo id next to the catalogue models (U9); fetched when missing
    let ort_pin = sumi_runtime::ortfetch::pin();
    let ort_missing = sumi_runtime::runtime::ort_dll_path().is_none();
    let want_ort = match &pick {
        Pick::Needed | Pick::All => ort_missing && ort_pin.is_some(),
        Pick::Ids(ids) => ids.iter().any(|k| k == ort_id),
    };
    if let Pick::Ids(ids) = &pick {
        let models: Vec<String> = ids.iter().filter(|k| *k != ort_id).cloned().collect();
        check_ids(&st, &models)?;
    }
    let (tier, why) = super::doctor::effective(opts, from);
    let chosen: Vec<&ModelStatus> = st
        .iter()
        .filter(|m| match &pick {
            Pick::Needed => wanted(m),
            Pick::All => !m.present && m.downloadable(),
            Pick::Ids(ids) => ids.contains(&m.model.id),
        })
        .collect();
    let dir = crate::config::models_dir();
    let mut ids: Vec<&str> = chosen.iter().map(|m| m.model.id.as_str()).collect();
    let mut bytes: u64 = chosen.iter().map(|m| m.model.bytes()).sum();
    if want_ort {
        ids.insert(0, ort_id);
        bytes += ort_pin.map_or(0, |p| p.bytes);
    }
    if json {
        emit(
            &json!({"event": "plan", "tier": tier.as_str(), "tier_reason": why,
            "models_dir": dir, "catalogue": src, "models": ids, "bytes": bytes, "dry_run": dry_run}),
        );
    } else {
        println!("models -> {} (catalogue: {src})", dir.display());
        println!("tier {} ({why})", tier.as_str());
        if dry_run {
            if want_ort {
                println!(
                    "[plan] {ort_id} {} ({}) -> {}",
                    sumi_runtime::ortfetch::VERSION,
                    human(ort_pin.map_or(0, |p| p.bytes)),
                    sumi_runtime::ortfetch::dir(&root).display()
                );
            }
            for m in &chosen {
                println!(
                    "[plan] {} ({}) -> {}",
                    m.model.id,
                    human(m.model.bytes()),
                    m.dir.display()
                );
            }
            println!(
                "{} models, {} (dry run: nothing downloaded)",
                ids.len(),
                human(bytes)
            );
        }
    }
    let (mut done, mut failed, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
    if !dry_run {
        let cancel = AtomicBool::new(false);
        let tty = std::io::stderr().is_terminal();
        if want_ort {
            let dest = sumi_runtime::ortfetch::dir(&root);
            if json {
                emit(&json!({"event": "start", "id": ort_id, "dir": dest,
                    "bytes": ort_pin.map_or(0, |p| p.bytes),
                    "version": sumi_runtime::ortfetch::VERSION}));
            } else {
                println!(
                    "[download] {ort_id} {} -> {}",
                    sumi_runtime::ortfetch::VERSION,
                    dest.display()
                );
            }
            let mut last = Instant::now() - Duration::from_secs(1);
            let r = sumi_runtime::ortfetch::fetch_ort(&root, &cancel, &mut |ev| {
                report(ort_id, ev, json, tty, &mut last)
            });
            finish(ort_id, r.map(|_| ()), json, &mut done, &mut failed);
        }
        for m in &chosen {
            let id = m.model.id.as_str();
            if !m.downloadable() {
                let reason = models::export_hint(&m.model);
                if json {
                    emit(&json!({"event": "skipped", "id": id, "reason": reason}));
                } else {
                    println!("[skip] {id}: {reason}");
                }
                skipped.push(id);
                continue;
            }
            if json {
                emit(&json!({"event": "start", "id": id, "dir": m.dir, "bytes": m.model.bytes()}));
            } else {
                println!("[download] {id} -> {}", m.dir.display());
            }
            let mut last = Instant::now() - Duration::from_secs(1);
            let r = models::fetch_model(&m.model, &dir, &cancel, &mut |ev| {
                report(id, ev, json, tty, &mut last)
            });
            finish(id, r, json, &mut done, &mut failed);
        }
    }
    if !failed.is_empty() {
        mark_partial();
    }
    // what the settings still miss after this run
    let missing = models::missing_required(opts);
    if json {
        let mut v = json!({"ok": failed.is_empty(), "done": true, "dry_run": dry_run,
            "downloaded": done, "failed": failed, "skipped": skipped,
            "missing_required": missing});
        if !failed.is_empty() {
            v["error"] = json!({"code": "partial",
                "message": format!("{} of {} models failed", failed.len(), ids.len())});
        }
        emit(&v);
    } else if !dry_run {
        if matches!(pick, Pick::Needed) {
            println!(
                "models the current settings do not use were skipped; fetch them by id, e.g. sumi download-models zh-ocr zh-translate"
            );
        }
        if !failed.is_empty() {
            eprintln!(
                "{} of {} models failed: {}",
                failed.len(),
                ids.len(),
                failed.join(", ")
            );
        }
    }
    Ok(())
}

/// One download event as NDJSON (`--json`) or a line, with a throttled progress bar on a terminal.
fn report(id: &str, ev: DlEvent, json: bool, tty: bool, last: &mut Instant) {
    match ev {
        DlEvent::File {
            path,
            index,
            count,
            size,
            ..
        } => {
            if json {
                emit(&json!({"event": "file", "id": id, "path": path,
                    "index": index, "count": count, "bytes": size}));
            } else {
                println!("  {path} ({})", human(size));
            }
        }
        DlEvent::Bytes { done, total, .. }
            if done >= total || last.elapsed() >= Duration::from_millis(500) =>
        {
            *last = Instant::now();
            if json {
                emit(&json!({"event": "progress", "id": id, "done": done, "total": total}));
            }
            if tty {
                let mut e = std::io::stderr().lock();
                let _ = write!(e, "\r    {} / {}        ", human(done), human(total));
                if done >= total {
                    let _ = writeln!(e);
                }
                let _ = e.flush();
            }
        }
        _ => {}
    }
}

/// The `done` / `failed` line of one item.
fn finish<'a>(
    id: &'a str,
    r: Result<()>,
    json: bool,
    done: &mut Vec<&'a str>,
    failed: &mut Vec<&'a str>,
) {
    match r {
        Ok(()) => {
            if json {
                emit(&json!({"event": "done", "id": id, "sha256_verified": true}));
            } else {
                println!("[download] {id}: done (sha256 verified)");
            }
            done.push(id);
        }
        Err(e) => {
            let msg = format!("{e:#}");
            if json {
                emit(&json!({"event": "failed", "id": id,
                    "error": {"code": "download_failed", "message": msg}}));
            } else {
                eprintln!("[failed] {id}: {msg}");
            }
            failed.push(id);
        }
    }
}
