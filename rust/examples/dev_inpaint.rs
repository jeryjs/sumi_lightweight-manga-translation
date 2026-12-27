// Dev probe: run LaMa inpainting with the Python-produced mask and diff against the
// Python clean plate.
use anyhow::Result;
use manga_translate::image_util::RgbImage;
use manga_translate::inpaint::LaMaInpaint;
use manga_translate::runtime::{self, DevicePref};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let page = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("page01-sailormoon");
    let root = runtime::project_root();
    let img = RgbImage::load(&root.join(format!("inputs/{page}.jpg")))?;
    let mask_img = image::open(root.join(format!("outputs/{page}-02-mask.png")))
        .map_err(|e| anyhow::anyhow!(e))?
        .to_luma8();
    let mask = mask_img.into_raw();
    let py_clean = RgbImage::load(&root.join(format!("outputs/{page}-03-clean.png")))?;
    let mut lama = LaMaInpaint::new(DevicePref::Auto)?;
    let t0 = std::time::Instant::now();
    let clean = lama.inpaint(&img, &mask)?;
    let dt = t0.elapsed().as_secs_f64();
    let mut sum = 0.0f64;
    let mut maxd = 0i32;
    let mut big = 0usize;
    for (a, b) in clean.data.iter().zip(&py_clean.data) {
        let d = (*a as i32 - *b as i32).abs();
        sum += d as f64;
        maxd = maxd.max(d);
        if d > 12 {
            big += 1;
        }
    }
    let n = clean.data.len() as f64;
    println!(
        "device={} inpaint={:.3}s mean_abs_diff={:.3} max_diff={maxd} >12: {:.2}%",
        lama.device,
        dt,
        sum / n,
        big as f64 * 100.0 / n
    );
    clean.save_png(
        &std::path::Path::new("C:/tmp/manga-sfx-exp").join(format!("rs_clean_{page}.png")),
    )?;
    Ok(())
}
