// Dev probe: run the Rust Fume translator over the dialogue texts of a page recorded in
// outputs/<page>.json and compare against the Python translations stored there.
use anyhow::Result;
use manga_translate::fume::FumeTranslator;
use manga_translate::runtime::{self, DevicePref};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let page = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("page01-sailormoon");
    let root = runtime::project_root();
    let js = std::fs::read_to_string(root.join(format!("outputs/{page}.json")))?;
    let v: serde_json::Value = serde_json::from_str(&js)?;
    let blocks = v["blocks"].as_array().unwrap();
    let mut lines = Vec::new();
    let mut expect = Vec::new();
    for b in blocks {
        if b["kind"] == "sfx" {
            continue;
        }
        let t = b["text"].as_str().unwrap_or("");
        if t.is_empty() {
            continue;
        }
        lines.push(t.to_string());
        expect.push(b["translation"].as_str().unwrap_or("").to_string());
    }
    let t0 = std::time::Instant::now();
    let mut tr = FumeTranslator::new(DevicePref::Auto)?;
    let load = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let got = tr.translate_page(&lines)?;
    let dt = t1.elapsed().as_secs_f64();
    println!(
        "device={} lines={} load={:.2}s translate={:.3}s",
        tr.device,
        lines.len(),
        load,
        dt
    );
    for i in 0..lines.len() {
        let same = got[i] == expect[i];
        println!(
            "[{i}] {} src={:?}",
            if same { "OK " } else { "DIFF" },
            lines[i]
        );
        println!("     got={:?}", got[i]);
        if !same {
            println!("     exp={:?}", expect[i]);
        }
    }
    Ok(())
}
