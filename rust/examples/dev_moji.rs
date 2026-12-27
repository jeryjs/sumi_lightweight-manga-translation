// Parity probe: Moji Detect RF-DETR detections on the 3 reference pages.
use anyhow::Result;
use manga_translate::detect_moji::MojiDetector;
use manga_translate::image_util::RgbImage;
use manga_translate::runtime::{self, DevicePref};

fn main() -> Result<()> {
    let root = runtime::project_root();
    let mut m = MojiDetector::new(DevicePref::Auto)?;
    println!("device {:?}", m.device);
    for name in ["page01-sailormoon", "page02-toradora", "page03-kon4koma"] {
        let img = RgbImage::load(&root.join(format!("inputs/{name}.jpg")))?;
        let t = std::time::Instant::now();
        let boxes = m.detect(&img, None)?;
        println!(
            "{name}: {} boxes in {:.3}s",
            boxes.len(),
            t.elapsed().as_secs_f64()
        );
        for b in &boxes {
            println!(
                "  {} {} {} {} cls={} s={:.4}",
                b.x1, b.y1, b.x2, b.y2, b.label, b.score
            );
        }
    }
    Ok(())
}
