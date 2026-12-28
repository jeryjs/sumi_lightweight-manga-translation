//! Chinese dialogue OCR: PaddleOCR PP-OCRv4 recogniser (CTC over a 48 px high line).
//! Vertical columns are cut into character tiles (right to left) and laid out as one
//! horizontal strip, the input the recogniser was trained on.

use std::path::PathBuf;

use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;

use crate::image_util::{PilKernel, RgbImage, pil_resize};
use crate::ocr::{MangaOcr, OcrOut};
use crate::runtime::{self, Device, DevicePref, Stage, oe};

const H: usize = 48;

pub fn model_path() -> PathBuf {
    crate::config::models_dir()
        .join("ocr-paddle-zh")
        .join("PP-OCRv4")
        .join("ch_PP-OCRv4_rec_infer.onnx")
}

pub struct PaddleOcr {
    session: Session,
    pub device: Device,
    /// class index -> text (0 = CTC blank, last = space)
    chars: Vec<String>,
}

impl PaddleOcr {
    pub fn new(pref: DevicePref) -> Result<Self> {
        let p = model_path();
        anyhow::ensure!(
            p.is_file(),
            "Chinese OCR model missing ({}); run: sumi download-models zh-ocr",
            p.display()
        );
        let loaded = runtime::make_session(&p, Stage::Ocr, pref, 8)?;
        let dict: String = {
            let m = loaded.session.metadata().map_err(oe)?;
            m.custom("character").unwrap_or_default()
        };
        anyhow::ensure!(!dict.is_empty(), "OCR model has no character list");
        let mut chars = vec![String::new()];
        chars.extend(dict.lines().map(str::to_string));
        chars.push(" ".to_string());
        Ok(Self {
            session: loaded.session,
            device: loaded.device,
            chars,
        })
    }

    fn run(&mut self, strip: &RgbImage) -> Result<(String, f32)> {
        let w =
            ((H as f32 * strip.w as f32 / strip.h.max(1) as f32).ceil() as usize).clamp(8, 3200);
        let r = pil_resize(strip, w, H, PilKernel::Bilinear);
        let mut x = vec![0f32; 3 * H * w];
        for y in 0..H {
            for xx in 0..w {
                let p = r.pixel(xx, y);
                for c in 0..3 {
                    // BGR, scaled to [-1, 1]
                    x[c * H * w + y * w + xx] = (p[2 - c] as f32 / 255.0 - 0.5) / 0.5;
                }
            }
        }
        let t = Tensor::from_array((vec![1usize, 3, H, w], x)).map_err(oe)?;
        let out = self.session.run(ort::inputs!["x" => t]).map_err(oe)?;
        let (shape, data) = out[0].try_extract_tensor::<f32>().map_err(oe)?;
        let (steps, n) = (shape[1] as usize, shape[2] as usize);
        let (mut text, mut sum, mut k, mut prev) = (String::new(), 0f32, 0usize, 0usize);
        for s in 0..steps {
            let row = &data[s * n..(s + 1) * n];
            let (i, p) =
                row.iter().enumerate().fold(
                    (0usize, f32::MIN),
                    |a, (i, &v)| if v > a.1 { (i, v) } else { a },
                );
            if i != 0
                && i != prev
                && let Some(c) = self.chars.get(i)
            {
                text.push_str(c);
                sum += p;
                k += 1;
            }
            prev = i;
        }
        Ok((
            text.trim().to_string(),
            if k == 0 { 0.0 } else { sum / k as f32 },
        ))
    }

    pub fn recognize_batch(&mut self, crops: &[RgbImage]) -> Result<Vec<OcrOut>> {
        let mut out = Vec::with_capacity(crops.len());
        for c in crops {
            let (mut text, mut conf, mut n) = (String::new(), 0f32, 0usize);
            for s in strips(c) {
                let (t, p) = self.run(&s)?;
                if !t.is_empty() {
                    text.push_str(&t);
                    conf += p;
                    n += 1;
                }
            }
            out.push(OcrOut {
                text,
                conf: if n == 0 { 0.0 } else { conf / n as f32 },
            });
        }
        Ok(out)
    }
}

/// Adapter from [`PaddleOcr`] to the engine's OCR stage (D24: zh dialogue OCR). The engine
/// supplies a 4 px margin around each block (see `Ocr::margin`), as the zh check required.
pub struct EnginePaddle(pub PaddleOcr);

impl EnginePaddle {
    pub fn new(pref: DevicePref) -> Result<Self> {
        Ok(Self(PaddleOcr::new(pref)?))
    }
}

impl sumi_engine::pipeline::Ocr for EnginePaddle {
    fn read(&mut self, crop: &image::RgbImage) -> Result<String> {
        if crop.width() == 0 || crop.height() == 0 {
            return Ok(String::new());
        }
        let img = RgbImage::new(
            crop.width() as usize,
            crop.height() as usize,
            crop.as_raw().clone(),
        );
        let mut out = self.0.recognize_batch(&[img])?;
        Ok(out.pop().map(|o| o.text).unwrap_or_default())
    }

    fn device(&self) -> &'static str {
        self.0.device.as_str()
    }

    fn margin(&self) -> i32 {
        4
    }
}

/// Dialogue OCR for the configured source language.
pub enum DialogueOcr {
    Manga(MangaOcr),
    Paddle(PaddleOcr),
}

impl DialogueOcr {
    pub fn new(lang: &str, pref: DevicePref) -> Result<Self> {
        Ok(match lang {
            "zh" => Self::Paddle(PaddleOcr::new(pref).context("loading Chinese OCR")?),
            _ => Self::Manga(MangaOcr::new(pref).context("loading OCR")?),
        })
    }

    pub fn device(&self) -> Device {
        match self {
            Self::Manga(o) => o.device,
            Self::Paddle(o) => o.device,
        }
    }

    pub fn recognize_batch(&mut self, crops: &[RgbImage]) -> Result<Vec<OcrOut>> {
        match self {
            Self::Manga(o) => o.recognize_batch(crops),
            Self::Paddle(o) => o.recognize_batch(crops),
        }
    }
}

/// Runs of non-zero profile values, merging gaps up to max_gap, keeping runs >= min_len.
fn runs(prof: &[usize], min_len: usize, max_gap: usize) -> Vec<(usize, usize)> {
    let mut raw: Vec<(usize, usize)> = Vec::new();
    let mut start = None;
    for (i, &v) in prof.iter().chain(std::iter::once(&0)).enumerate() {
        match (v > 0, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                raw.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for r in raw {
        match merged.last_mut() {
            Some(last) if r.0 - last.1 <= max_gap => last.1 = r.1,
            _ => merged.push(r),
        }
    }
    merged.retain(|r| r.1 - r.0 >= min_len);
    merged
}

fn canvas(w: usize, h: usize, c: [u8; 3]) -> RgbImage {
    RgbImage::new(w, h, c.repeat(w * h))
}

fn paste(dst: &mut RgbImage, src: &RgbImage, x: usize, y: usize) {
    for yy in 0..src.h {
        for xx in 0..src.w {
            let (dx, dy) = (x + xx, y + yy);
            if dx < dst.w && dy < dst.h {
                let i = (dy * dst.w + dx) * 3;
                dst.data[i..i + 3].copy_from_slice(&src.pixel(xx, yy));
            }
        }
    }
}

/// Cut a text block into horizontal strips for the recogniser: horizontal lines as they are,
/// vertical columns (right to left) as one strip of square character tiles.
pub fn strips(img: &RgbImage) -> Vec<RgbImage> {
    let (w, h) = (img.w, img.h);
    if w < 4 || h < 4 {
        return vec![img.clone()];
    }
    let g = img.to_gray();
    let mean = g.iter().map(|&v| v as u64).sum::<u64>() as f32 / g.len() as f32;
    let dark_text = mean >= 128.0;
    let ink: Vec<bool> = g
        .iter()
        .map(|&v| if dark_text { v < 128 } else { v > 160 })
        .collect();
    let paper = if dark_text { [255u8; 3] } else { [0u8; 3] };
    let at = |x: usize, y: usize| ink[y * w + x];

    if (h as f32) <= 1.1 * w as f32 {
        // horizontal text: one strip per line
        let prof: Vec<usize> = (0..h)
            .map(|y| (0..w).filter(|&x| at(x, y)).count())
            .collect();
        let lines = runs(&prof, 4, 1);
        if lines.is_empty() {
            return vec![img.clone()];
        }
        return lines
            .into_iter()
            .map(|(a, b)| img.crop(0, a as i32 - 3, w as i32, b as i32 + 3))
            .collect();
    }

    // vertical text: columns right to left, each cut into roughly square characters
    let cprof: Vec<usize> = (0..w)
        .map(|x| (0..h).filter(|&y| at(x, y)).count())
        .collect();
    let mut cols = runs(&cprof, 3, 2);
    cols.reverse();
    let side = cols.iter().map(|c| c.1 - c.0).max().unwrap_or(w) + 4;
    let mut tiles: Vec<RgbImage> = Vec::new();
    for (a, b) in cols {
        let cw = b - a;
        let rprof: Vec<usize> = (0..h)
            .map(|y| (a..b).filter(|&x| at(x, y)).count())
            .collect();
        let mut chars: Vec<(usize, usize)> = Vec::new();
        for seg in runs(&rprof, 1, 0) {
            match chars.last_mut() {
                // strokes of one character (e.g. the bars of 二) stay together
                Some(cur) if (seg.1 - cur.0) as f32 <= cw as f32 * 1.15 => cur.1 = seg.1,
                _ => chars.push(seg),
            }
        }
        // runs touching the crop's top/bottom edge are bubble outline, not text (crops are padded)
        for (c0, c1) in chars
            .into_iter()
            .filter(|c| c.1 - c.0 >= 2 && c.0 > 1 && c.1 < h - 1)
        {
            let ch = img.crop(a as i32 - 1, c0 as i32 - 1, b as i32 + 1, c1 as i32 + 1);
            let s = ch.w.max(ch.h) + 4;
            let mut t = canvas(s, s, paper);
            paste(&mut t, &ch, (s - ch.w) / 2, (s - ch.h) / 2);
            tiles.push(pil_resize(&t, side, side, PilKernel::Bilinear));
        }
    }
    if tiles.is_empty() {
        return vec![img.clone()];
    }
    let gap = 2;
    let mut strip = canvas(tiles.len() * (side + gap) + gap, side, paper);
    for (i, t) in tiles.iter().enumerate() {
        paste(&mut strip, t, gap + i * (side + gap), 0);
    }
    vec![strip]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_merge_small_gaps() {
        assert_eq!(
            runs(&[0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1], 2, 1),
            vec![(1, 5), (8, 11)]
        );
    }

    #[test]
    fn vertical_block_becomes_one_strip() {
        // two dark 10x10 "characters" stacked in one column, 4 px apart, on white
        let (w, h) = (14usize, 30usize);
        let mut img = canvas(w, h, [255; 3]);
        for y in (2..12).chain(16..26) {
            for x in 2..12 {
                let i = (y * w + x) * 3;
                img.data[i..i + 3].copy_from_slice(&[0, 0, 0]);
            }
        }
        let s = strips(&img);
        assert_eq!(s.len(), 1);
        assert!(
            s[0].w > s[0].h,
            "strip should be horizontal: {}x{}",
            s[0].w,
            s[0].h
        );
    }
}
