//! Chinese dialogue OCR (D24): PaddleOCR PP-OCRv4 recogniser, CTC over a 48 px high line.
//! Vertical columns are cut into character tiles (right to left) and laid out as one
//! horizontal strip, the input the recogniser was trained on. Moved from the CLI in R3;
//! preprocessing and decoding are unchanged (R2 zh output is the reference).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use sumi_image::{PilKernel, RgbImage, pil_resize};

use crate::runtime::{Device, Runtime, oe};

const H: usize = 48;

/// Recogniser file inside the `zh-ocr` model folder.
pub fn model_file(dir: &Path) -> PathBuf {
    dir.join("PP-OCRv4").join("ch_PP-OCRv4_rec_infer.onnx")
}

pub struct Paddle {
    session: Session,
    int: std::sync::Arc<crate::runtime::Interrupt>,
    pub device: Device,
    /// class index -> text (0 = CTC blank, last = space)
    chars: Vec<String>,
}

impl Paddle {
    /// `dir` = the `zh-ocr` model folder. `gpu` = wanted on CUDA (D24 default: CPU; the
    /// recogniser is small and CPU kept R2's text).
    pub fn load(rt: &Runtime, dir: &Path, gpu: bool, mem_mb: usize) -> Result<Self> {
        let p = model_file(dir);
        anyhow::ensure!(
            p.is_file(),
            "Chinese OCR model missing ({}); download model key zh-ocr",
            p.display()
        );
        let (session, device) = rt.session(&p, gpu, mem_mb)?;
        let dict: String = session
            .metadata()
            .map_err(oe)?
            .custom("character")
            .unwrap_or_default();
        anyhow::ensure!(!dict.is_empty(), "Paddle OCR model has no character list");
        let mut chars = vec![String::new()];
        chars.extend(dict.lines().map(str::to_string));
        chars.push(" ".to_string());
        Ok(Self {
            int: rt.interrupt.clone(),
            session,
            device,
            chars,
        })
    }

    fn run(&mut self, strip: &RgbImage) -> Result<String> {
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
        let out = self
            .session
            .run_with_options(ort::inputs!["x" => t], self.int.opts())
            .map_err(oe)?;
        let (shape, data) = out[0].try_extract_tensor::<f32>().map_err(oe)?;
        let (steps, n) = (shape[1] as usize, shape[2] as usize);
        let (mut text, mut prev) = (String::new(), 0usize);
        for s in 0..steps {
            let row = &data[s * n..(s + 1) * n];
            let (i, _) =
                row.iter().enumerate().fold(
                    (0usize, f32::MIN),
                    |a, (i, &v)| if v > a.1 { (i, v) } else { a },
                );
            if i != 0
                && i != prev
                && let Some(c) = self.chars.get(i)
            {
                text.push_str(c);
            }
            prev = i;
        }
        Ok(text.trim().to_string())
    }

    pub fn read(&mut self, crop: &image::RgbImage) -> Result<String> {
        if crop.width() == 0 || crop.height() == 0 {
            return Ok(String::new());
        }
        let img = RgbImage::new(
            crop.width() as usize,
            crop.height() as usize,
            crop.as_raw().clone(),
        );
        let mut text = String::new();
        for s in strips(&img) {
            text.push_str(&self.run(&s).context("paddle recogniser")?);
        }
        Ok(text)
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
        assert!(s[0].w > s[0].h, "strip should be horizontal");
    }
}
