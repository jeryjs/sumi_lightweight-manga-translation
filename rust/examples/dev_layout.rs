// Dev probe: run Koharu layout masks on a page and compare with Python-dumped masks.
use anyhow::Result;
use manga_translate::image_util::RgbImage;
use manga_translate::layout_mask::KoharuLayout;
use manga_translate::runtime::{self, DevicePref};

fn load_py(name: &str) -> Option<Vec<u8>> {
    let p = std::path::Path::new("C:/tmp/manga-sfx-exp").join(name);
    let img = image::open(p).ok()?.to_luma8();
    Some(img.into_raw())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let page = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("page01-sailormoon");
    let img = RgbImage::load(&runtime::project_root().join(format!("inputs/{page}.jpg")))?;
    let mut lm = KoharuLayout::new(DevicePref::Auto)?;
    let t0 = std::time::Instant::now();
    let m = lm.predict(&img)?;
    let dt = t0.elapsed().as_secs_f64();
    let masks: Vec<(&str, &manga_translate::mask::BitMask)> = vec![
        ("text", &m.text),
        ("ono", &m.ono),
        ("bubble", &m.bubble),
        ("panel", &m.panel),
        ("glyph", &m.glyph),
    ];
    println!("device={} predict={:.3}s", lm.device, dt);
    for (name, bm) in &masks {
        let count = bm.data.iter().filter(|&&v| v).count();
        let mut iou_str = String::new();
        if let Some(py) = load_py(&format!("py_layout_{page}_{name}.png")) {
            let (mut inter, mut uni) = (0usize, 0usize);
            for (i, &v) in bm.data.iter().enumerate() {
                let p = py.get(i).copied().unwrap_or(0) > 0;
                inter += usize::from(v && p);
                uni += usize::from(v || p);
            }
            iou_str = format!(
                " IoU={:.3} (py={})",
                inter as f64 / uni.max(1) as f64,
                py.iter().filter(|&&v| v > 0).count()
            );
        }
        println!("  {name:<7} px={count}{iou_str}");
    }
    Ok(())
}
