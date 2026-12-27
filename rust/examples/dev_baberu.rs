// Parity probe: Baberu OCR on the SFX block crops recorded in the Python outputs JSON.
use anyhow::Result;
use manga_translate::image_util::RgbImage;
use manga_translate::ocr_baberu::BaberuOcr;
use manga_translate::runtime::{self, DevicePref};

fn main() -> Result<()> {
    let root = runtime::project_root();
    let mut ocr = BaberuOcr::new(DevicePref::Auto)?;
    println!("device {:?}", ocr.device);
    for name in ["page01-sailormoon", "page02-toradora", "page03-kon4koma"] {
        let img = RgbImage::load(&root.join(format!("inputs/{name}.jpg")))?;
        let info: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
            root.join(format!("outputs/{name}.json")),
        )?)?;
        for b in info["blocks"].as_array().unwrap() {
            if b["kind"] != "sfx" {
                continue;
            }
            let u = b["union"].as_array().unwrap();
            let (x1, y1, x2, y2) = (
                u[0].as_i64().unwrap() as i32,
                u[1].as_i64().unwrap() as i32,
                u[2].as_i64().unwrap() as i32,
                u[3].as_i64().unwrap() as i32,
            );
            let crop = img.crop(
                (x1 - 4).max(0),
                (y1 - 4).max(0),
                (x2 + 4).min(img.w as i32),
                (y2 + 4).min(img.h as i32),
            );
            let t = std::time::Instant::now();
            let got = ocr.recognize(&crop)?;
            println!(
                "{name} [{x1},{y1},{x2},{y2}] py={:?} rs={got:?} ({:.3}s)",
                b["text"].as_str().unwrap_or(""),
                t.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
