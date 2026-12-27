// Dev probe: detect + block grouping for a page, prints JSON-ish summary for parity checks.
use anyhow::Result;
use manga_translate::blocks::{build_blocks, reading_order};
use manga_translate::detect::Detector;
use manga_translate::image_util::RgbImage;
use manga_translate::runtime::{self, DevicePref};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let page = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("inputs/page01-sailormoon.jpg");
    let img = RgbImage::load(&runtime::project_root().join(page))?;
    let mut det = Detector::new(DevicePref::Auto)?;
    let t0 = std::time::Instant::now();
    let boxes = det.detect(&img, 0.30)?;
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "device={} boxes={} detect={:.3}s",
        det.device,
        boxes.len(),
        dt
    );
    for b in &boxes {
        println!(
            "  BOX {} label={} score={:.4}",
            b.bbox()
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(","),
            b.label,
            b.score
        );
    }
    let blocks = reading_order(build_blocks(&boxes));
    println!("blocks={}", blocks.len());
    for (i, b) in blocks.iter().enumerate() {
        println!(
            "  #{i} kind={} union={} bubble={}",
            b.kind.as_str(),
            b.union
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(","),
            b.bubble
                .map(|v| v
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(","))
                .unwrap_or_default()
        );
    }
    Ok(())
}
