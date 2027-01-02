//! `sumi bench diff A B`: metric deltas of two scored runs, overall and per group, regressions
//! first. A gated metric that gets worse than its tolerance (overall) ends the command with
//! exit 3.

use std::collections::BTreeMap;

use anyhow::Result;
use serde_json::{Value, json};

use super::{DiffArgs, read_json, round4, run_dir};
use crate::agent::{self, exit};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dir {
    Higher,
    Lower,
    Neutral,
}

/// Which way is better for a metric.
pub fn direction(k: &str) -> Dir {
    if matches!(k, "pages" | "blocks" | "labels.pages") {
        return Dir::Neutral;
    }
    let det_rate = k.starts_with("det.") && !k.ends_with("merges") && !k.ends_with("splits");
    if det_rate || k.starts_with("letter.min_line_px") || k.starts_with("letter.fit") {
        return Dir::Higher;
    }
    Dir::Lower
}

/// Gate tolerance: (absolute, relative) worsening allowed before it is a regression.
pub fn gate(k: &str) -> Option<(f64, f64)> {
    Some(match k {
        "failed" | "neg.translated_blocks" => (0.0, 0.0),
        "untranslated_rate" => (0.01, 0.0),
        "neg.mean_abs_diff" => (0.5, 0.0),
        "letter.micro_blocks" | "letter.no_ink_blocks" => (1.0, 0.0),
        "letter.min_line_px_p10" => (1.0, 0.0),
        "letter.overflow_share" => (0.01, 0.0),
        "erase.residue_share" | "erase.over_share" => (0.02, 0.0),
        "det.recall" | "det.f1" | "ocr.cer" => (0.02, 0.0),
        "perf.total_ms_p50" => (0.0, 0.15),
        _ => return None,
    })
}

#[derive(Debug, Clone)]
pub struct Delta {
    pub group: String,
    pub metric: String,
    pub a: Option<f64>,
    pub b: Option<f64>,
    /// worse / better / same / n/a
    pub verdict: &'static str,
    pub gated: bool,
}

/// Compare one metric; only the overall group is gated (tags are reported).
pub fn compare(group: &str, k: &str, a: Option<f64>, b: Option<f64>) -> Delta {
    let dir = direction(k);
    let (verdict, gated) = match (a, b) {
        (Some(x), Some(y)) => {
            let worse_by = match dir {
                Dir::Higher => x - y,
                Dir::Lower => y - x,
                Dir::Neutral => 0.0,
            };
            let gated = group == "overall"
                && gate(k).is_some_and(|(abs, rel)| worse_by > abs.max(rel * x.abs()) + 1e-9);
            let v = if dir == Dir::Neutral || worse_by.abs() < 1e-9 {
                "same"
            } else if worse_by > 0.0 {
                "worse"
            } else {
                "better"
            };
            (v, gated)
        }
        _ => ("n/a", false),
    };
    Delta {
        group: group.to_string(),
        metric: k.to_string(),
        a,
        b,
        verdict,
        gated,
    }
}

fn map(v: &Value) -> BTreeMap<String, Option<f64>> {
    v.as_object()
        .map(|o| o.iter().map(|(k, x)| (k.clone(), x.as_f64())).collect())
        .unwrap_or_default()
}

pub fn deltas(sa: &Value, sb: &Value, by_tag: bool) -> Vec<Delta> {
    let mut sets = vec![("overall".to_string(), &sa["overall"], &sb["overall"])];
    if by_tag && let Some(ga) = sa["groups"].as_object() {
        for (g, va) in ga {
            sets.push((g.clone(), va, &sb["groups"][g]));
        }
    }
    let mut out = Vec::new();
    for (g, va, vb) in sets {
        let (ma, mb) = (map(va), map(vb));
        let mut keys: Vec<&String> = ma.keys().chain(mb.keys()).collect();
        keys.sort();
        keys.dedup();
        for k in keys {
            out.push(compare(
                &g,
                k,
                ma.get(k).copied().flatten(),
                mb.get(k).copied().flatten(),
            ));
        }
    }
    // gated regressions, then other regressions, then improvements, then the rest
    let rank = |d: &Delta| match (d.gated, d.verdict) {
        (true, _) => 0,
        (_, "worse") => 1,
        (_, "better") => 2,
        _ => 3,
    };
    out.sort_by_key(|d| (rank(d), d.group != "overall"));
    out
}

pub fn run(a: &DiffArgs) -> Result<()> {
    let (da, db) = (run_dir(&a.a)?, run_dir(&a.b)?);
    let load = |d: &std::path::Path| {
        read_json(&d.join("score.json")).map_err(|_| {
            agent::coded(
                exit::ERROR,
                "not_scored",
                format!(
                    "{} has no score.json: sumi bench score {}",
                    d.display(),
                    d.display()
                ),
            )
        })
    };
    let (sa, sb) = (load(&da)?, load(&db)?);
    let (ra, rb) = (
        read_json(&da.join("run.json"))?,
        read_json(&db.join("run.json"))?,
    );
    let mut warnings = Vec::new();
    if ra["suite"]["sha256"] != rb["suite"]["sha256"]
        || ra["suite"]["pages"] != rb["suite"]["pages"]
    {
        warnings.push("the runs used different suites or page selections".to_string());
    }
    if ra["identity"]["devices"] != rb["identity"]["devices"] {
        warnings.push("the runs used different devices: perf deltas compare hardware".to_string());
    }
    let ds = deltas(&sa, &sb, a.by == "tag");
    let regressions: Vec<&Delta> = ds.iter().filter(|d| d.gated).collect();
    let shown: Vec<&Delta> = ds
        .iter()
        .filter(|d| a.all || d.verdict == "worse" || d.verdict == "better")
        .collect();
    if a.json {
        for d in &shown {
            agent::emit(&json!({
                "event": "delta", "group": d.group, "metric": d.metric, "a": d.a, "b": d.b,
                "delta": d.a.zip(d.b).map(|(x, y)| round4(y - x)),
                "verdict": d.verdict, "gated": d.gated,
            }));
        }
        agent::emit(&json!({
            "done": true, "a": da.display().to_string(), "b": db.display().to_string(),
            "regressions": regressions.iter().map(|d| &d.metric).collect::<Vec<_>>(),
            "warnings": warnings,
        }));
    } else {
        for w in &warnings {
            eprintln!("warning: {w}");
        }
        println!(
            "{:<3} {:<22} {:<30} {:>12} {:>12}",
            "", "group", "metric", "A", "B"
        );
        let f = |v: Option<f64>| v.map_or("-".to_string(), |x| format!("{x}"));
        for d in &shown {
            let mark = if d.gated {
                "!!"
            } else if d.verdict == "worse" {
                "-"
            } else if d.verdict == "better" {
                "+"
            } else {
                ""
            };
            println!(
                "{mark:<3} {:<22} {:<30} {:>12} {:>12}",
                d.group,
                d.metric,
                f(d.a),
                f(d.b)
            );
        }
        println!(
            "\n{} gated regression(s){}",
            regressions.len(),
            if regressions.is_empty() {
                ""
            } else {
                ": exit 3"
            }
        );
    }
    if !regressions.is_empty() {
        agent::mark_partial();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directions_and_gates() {
        assert_eq!(direction("det.recall"), Dir::Higher);
        assert_eq!(direction("det.merges"), Dir::Lower);
        assert_eq!(direction("ocr.cer"), Dir::Lower);
        assert_eq!(direction("pages"), Dir::Neutral);
        let d = compare("overall", "det.recall", Some(0.9), Some(0.85));
        assert!(d.gated && d.verdict == "worse");
        let d = compare("overall", "det.recall", Some(0.9), Some(0.89));
        assert!(!d.gated && d.verdict == "worse");
        assert!(!compare("dense", "failed", Some(0.0), Some(2.0)).gated);
        assert!(compare("overall", "failed", Some(0.0), Some(1.0)).gated);
        assert!(!compare("overall", "perf.total_ms_p50", Some(1000.0), Some(1100.0)).gated);
        assert!(compare("overall", "perf.total_ms_p50", Some(1000.0), Some(1200.0)).gated);
        assert_eq!(
            compare("overall", "ocr.cer", None, Some(0.1)).verdict,
            "n/a"
        );
    }

    #[test]
    fn regressions_sort_first() {
        let a = json!({"overall": {"failed": 0.0, "det.f1": 0.5}, "groups": {}});
        let b = json!({"overall": {"failed": 1.0, "det.f1": 0.9}, "groups": {}});
        let ds = deltas(&a, &b, true);
        assert_eq!(ds[0].metric, "failed");
        assert_eq!(ds[1].verdict, "better");
    }
}
