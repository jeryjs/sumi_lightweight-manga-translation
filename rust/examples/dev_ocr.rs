// Dev probe: run manga-ocr over the block unions recorded in outputs/<page>.json and print
// text + confidence so they can be diffed against the Python run.
use anyhow::Result;
use manga_translate::image_util::RgbImage;
use manga_translate::ocr::MangaOcr;
use manga_translate::runtime::{self, DevicePref};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let page = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("page01-sailormoon");
    let root = runtime::project_root();
    let img = RgbImage::load(&root.join(format!("inputs/{page}.jpg")))?;
    let js = std::fs::read_to_string(root.join(format!("outputs/{page}.json")))?;
    let v: serde_json::Value = serde_json::from_str(&js)?;
    let blocks = v["blocks"].as_array().unwrap();
    let mut crops = Vec::new();
    for b in blocks {
        if b["kind"] == "sfx" {
            continue;
        }
        let u = b["union"].as_array().unwrap();
        let c: Vec<i32> = u.iter().map(|x| x.as_i64().unwrap() as i32).collect();
        crops.push(img.crop(c[0] - 4, c[1] - 4, c[2] + 4, c[3] + 4));
    }
    let mut ocr = MangaOcr::new(DevicePref::Auto)?;
    let t0 = std::time::Instant::now();
    let res = ocr.recognize_batch(&crops)?;
    println!(
        "device={} blocks={} ocr={:.3}s",
        ocr.device,
        res.len(),
        t0.elapsed().as_secs_f64()
    );
    for (i, r) in res.iter().enumerate() {
        println!("#{i} conf={:.3} {:?}", r.conf, r.text);
    }
    Ok(())
}
