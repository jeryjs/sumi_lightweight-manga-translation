//! `sumi bench` agent contract on synthetic runs (no models, no GPU): score, diff (exit 3 on a
//! gated regression), sheet, label, baseline, JSON error objects and exit codes. Every test runs
//! sumi in its own scratch folder with stdin from null and stdout/stderr piped.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use image::{Rgb, RgbImage};
use serde_json::{Value, json};

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sumi-bench-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("sumi.toml"), "").unwrap();
    d
}

fn sumi(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sumi"))
        .current_dir(dir)
        .arg("--config")
        .arg(dir.join("sumi.toml"))
        .args(args)
        .env_remove("SUMI_LOG")
        .env_remove("RUST_LOG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap()
}

fn lines(o: &Output) -> Vec<Value> {
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("not JSON: {l}: {e}")))
        .collect()
}

/// A run folder with two pages: `p1` (main, one bubble lettered with `letter_h` px lines) and
/// `n1` (negative, untouched unless `touch_negative`).
fn fake_run(root: &Path, name: &str, letter_h: u32, touch_negative: bool, total_ms: f64) {
    let dir = root.join(".bench/runs").join(name);
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::create_dir_all(dir.join("pages")).unwrap();
    let (w, h) = (200u32, 300u32);
    // p1: dark "source text" in the bubble, erased on the plate, lettered on the final
    let mut orig = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
    for y in 60..120 {
        for x in 60..70 {
            orig.put_pixel(x, y, Rgb([0, 0, 0]));
        }
    }
    let plate = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
    let mut fin = plate.clone();
    for row in 0..2 {
        let y0 = 60 + row * (letter_h + 6);
        for y in y0..y0 + letter_h {
            for x in 55..135 {
                fin.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
    }
    orig.save(dir.join("in/p1.png")).unwrap();
    plate.save(dir.join("pages/p1-03-clean.png")).unwrap();
    fin.save(dir.join("pages/p1-translated.png")).unwrap();
    let meta = json!({"size": [w, h], "blocks": [
        {"kind": "dialogue", "rect": [50, 50, 100, 80], "text": "あいうえお", "translation": "HELLO THERE"}
    ]});
    std::fs::write(dir.join("pages/p1.json"), meta.to_string()).unwrap();
    // n1: negative page
    let neg = RgbImage::from_pixel(w, h, Rgb([200, 200, 200]));
    let mut neg_fin = neg.clone();
    if touch_negative {
        for y in 0..100 {
            for x in 0..100 {
                neg_fin.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
    }
    neg.save(dir.join("in/n1.png")).unwrap();
    neg.save(dir.join("pages/n1-03-clean.png")).unwrap();
    neg_fin.save(dir.join("pages/n1-translated.png")).unwrap();
    let nblocks = if touch_negative {
        json!([{"kind": "dialogue", "rect": [0, 0, 100, 100], "text": "HELLO", "translation": "HELLO"}])
    } else {
        json!([])
    };
    std::fs::write(
        dir.join("pages/n1.json"),
        json!({"size": [w, h], "blocks": nblocks}).to_string(),
    )
    .unwrap();
    let rec = |id: &str, split: &str, tags: &[&str], translated: u32| {
        json!({"event": "page", "id": id, "lang": "ja", "split": split, "tags": tags, "ok": true,
            "input": format!("in/{id}.png"), "timings_ms": {"detect": 100.0, "total": total_ms},
            "blocks": translated, "translated": translated, "untranslated": 0})
    };
    let pages = [
        rec("p1", "main", &["dense"], 1),
        rec("n1", "negative", &["blank"], u32::from(touch_negative)),
    ];
    let text: String = pages.iter().map(|p| format!("{p}\n")).collect();
    std::fs::write(dir.join("pages.jsonl"), text).unwrap();
    let run = json!({"version": 1, "name": name, "suite": {"sha256": "x", "pages": 2},
        "identity": {"devices": {"detect": "cpu"}, "translators": {"backend": "local"}}});
    std::fs::write(dir.join("run.json"), run.to_string()).unwrap();
}

#[test]
fn score_measures_lettering_and_negatives() {
    let d = scratch("score");
    fake_run(&d, "a", 14, false, 1000.0);
    let o = sumi(&d, &["bench", "score", "a", "--json"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = lines(&o);
    let done = v.last().unwrap();
    assert_eq!(done["done"], true);
    let m = &done["metrics"];
    assert_eq!(m["letter.min_line_px_p50"], 14.0);
    assert_eq!(m["letter.micro_blocks"], 0.0);
    assert_eq!(m["neg.translated_blocks"], 0.0);
    assert_eq!(m["neg.mean_abs_diff"], 0.0);
    // the dark source ink was erased on the plate
    assert_eq!(m["erase.residue_share"], 0.0);
    let s: Value =
        serde_json::from_str(&std::fs::read_to_string(d.join(".bench/runs/a/score.json")).unwrap())
            .unwrap();
    assert!(s["groups"]["dense"].is_object() && s["groups"]["split:negative"].is_object());
}

#[test]
fn diff_exits_3_on_a_gated_regression() {
    let d = scratch("diff");
    fake_run(&d, "a", 14, false, 1000.0);
    fake_run(&d, "b", 6, true, 1000.0);
    for r in ["a", "b"] {
        assert_eq!(sumi(&d, &["bench", "score", r]).status.code(), Some(0));
    }
    let o = sumi(&d, &["bench", "diff", "a", "b", "--json"]);
    assert_eq!(
        o.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = lines(&o);
    let done = v.last().unwrap();
    let regs: Vec<&str> = done["regressions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    assert!(regs.contains(&"neg.translated_blocks"), "{regs:?}");
    // lettering alone: 14 px lines -> 6 px lines
    fake_run(&d, "c", 6, false, 1000.0);
    assert_eq!(sumi(&d, &["bench", "score", "c"]).status.code(), Some(0));
    let o = sumi(&d, &["bench", "diff", "a", "c", "--json"]);
    assert_eq!(o.status.code(), Some(3));
    let lr = lines(&o);
    let lregs = lr.last().unwrap()["regressions"].to_string();
    assert!(lregs.contains("letter.min_line_px_p10"), "{lregs}");
    assert!(!lregs.contains("neg."), "{lregs}");
    // regressions come first
    assert_eq!(v[0]["gated"], true);
    // same run: no regression, exit 0
    assert_eq!(
        sumi(&d, &["bench", "diff", "a", "a"]).status.code(),
        Some(0)
    );
}

#[test]
fn sheet_label_and_baseline() {
    let d = scratch("sheet");
    fake_run(&d, "a", 14, false, 1000.0);
    fake_run(&d, "b", 12, false, 900.0);
    let o = sumi(&d, &["bench", "label", "a", "--ids", "p1,zz", "--json"]);
    assert_eq!(o.status.code(), Some(3), "missing page is a partial result");
    let v = lines(&o);
    assert_eq!(v[0]["written"], json!(["p1"]));
    assert_eq!(v[0]["missing"], json!(["zz"]));
    let lab = d.join(".bench/labels/p1.json");
    assert!(lab.is_file() && d.join(".bench/labels/labeller.html").is_file());
    // a second draft never overwrites hand work
    let o = sumi(&d, &["bench", "label", "a", "--ids", "p1", "--json"]);
    assert_eq!(lines(&o)[0]["kept"], json!(["p1"]));

    let o = sumi(&d, &["bench", "sheet", "a", "b", "--json"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = lines(&o);
    let done = v.last().unwrap();
    let out = PathBuf::from(done["out"].as_str().unwrap());
    let out = if out.is_absolute() { out } else { d.join(out) };
    assert!(out.join("index.html").is_file());
    assert!(out.join("p1-boxes.jpg").is_file() && out.join("p1-final.jpg").is_file());
    assert!(
        out.join("p1-zoom.jpg").is_file(),
        "labelled page has a zoom row"
    );
    assert!(out.join("grid-00.jpg").is_file());
    let sheet = image::open(out.join("p1-final.jpg")).unwrap();
    assert!(sheet.width() >= 2 * 900, "two readable columns");

    let o = sumi(&d, &["bench", "baseline", "show", "--json"]);
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(lines(&o)[0]["error"]["code"], "no_baseline");
    assert_eq!(
        sumi(&d, &["bench", "baseline", "set", "a"]).status.code(),
        Some(0)
    );
    let o = sumi(&d, &["bench", "baseline", "show", "--json"]);
    assert!(lines(&o)[0]["baseline"].as_str().unwrap().ends_with('a'));
}

#[test]
fn errors_are_json_objects_with_exit_codes() {
    let d = scratch("errors");
    let o = sumi(&d, &["bench", "score", "nope", "--json"]);
    assert_eq!(o.status.code(), Some(1));
    let v = lines(&o);
    assert_eq!(v.len(), 1);
    assert_eq!(v[0]["ok"], false);
    assert_eq!(v[0]["error"]["code"], "no_run");

    std::fs::write(d.join("bad.toml"), "version = 2\n").unwrap();
    let o = sumi(&d, &["bench", "run", "--suite", "bad.toml", "--json"]);
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(lines(&o)[0]["error"]["code"], "bad_suite");

    let o = sumi(
        &d,
        &[
            "bench", "run", "--suite", "x.toml", "--split", "bogus", "--json",
        ],
    );
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(lines(&o)[0]["error"]["code"], "usage");

    // --judge needs --vs
    let o = sumi(&d, &["bench", "score", "a", "--judge", "p", "--json"]);
    assert_eq!(o.status.code(), Some(2));

    // top-level --json / --tier belong after the bench action
    let o = sumi(&d, &["--json", "bench", "baseline", "show"]);
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn every_bench_help_ends_with_the_exit_codes() {
    let d = scratch("help");
    for sub in [
        vec!["bench", "--help"],
        vec!["bench", "run", "--help"],
        vec!["bench", "score", "--help"],
        vec!["bench", "diff", "--help"],
        vec!["bench", "sheet", "--help"],
        vec!["bench", "label", "--help"],
        vec!["bench", "baseline", "set", "--help"],
    ] {
        let o = sumi(&d, &sub);
        assert_eq!(o.status.code(), Some(0), "{sub:?}");
        let text = String::from_utf8_lossy(&o.stdout);
        assert!(text.contains("130  forced stop"), "{sub:?}: {text}");
    }
}
