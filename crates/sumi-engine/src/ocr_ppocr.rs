//! Line recogniser for the PP-OCRv5 language models (korean, latin, eslav; Apache-2.0): CTC over
//! a 48 px high line, characters from the model folder's `dict.txt`. The models read one line,
//! so a block crop is first split into horizontal lines by its ink profile and the lines are
//! joined with a space (these scripts separate words with spaces).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use sumi_image::{PilKernel, RgbImage, pil_resize};

use crate::runtime::{Device, Runtime, oe};

const H: usize = 48;

/// Recogniser and character list inside a PP-OCRv5 model folder.
pub fn files(dir: &Path) -> (PathBuf, PathBuf) {
    (dir.join("rec.onnx"), dir.join("dict.txt"))
}

pub struct PpOcr {
    session: Session,
    int: std::sync::Arc<crate::runtime::Interrupt>,
    pub device: Device,
    /// class index -> text (0 = CTC blank, last = space)
    chars: Vec<String>,
}

impl PpOcr {
    /// `dir` = a PP-OCRv5 rec model folder (`rec.onnx`, `dict.txt`); `id` names the catalogue
    /// model in the missing-model error.
    pub fn load(rt: &Runtime, dir: &Path, id: &str, gpu: bool, mem_mb: usize) -> Result<Self> {
        let (model, dict) = files(dir);
        anyhow::ensure!(
            model.is_file() && dict.is_file(),
            "OCR model missing ({}); download model key {id}",
            dir.display()
        );
        let text = std::fs::read_to_string(&dict)
            .with_context(|| format!("reading {}", dict.display()))?;
        let mut chars = vec![String::new()];
        chars.extend(text.lines().map(str::to_string));
        chars.push(" ".to_string());
        let (session, device) = rt.session(&model, gpu, mem_mb)?;
        Ok(Self {
            int: rt.interrupt.clone(),
            session,
            device,
            chars,
        })
    }

    fn run(&mut self, line: &RgbImage) -> Result<String> {
        let w = ((H as f32 * line.w as f32 / line.h.max(1) as f32).ceil() as usize).clamp(8, 3200);
        let r = pil_resize(line, w, H, PilKernel::Bilinear);
        let mut x = vec![0f32; 3 * H * w];
        for y in 0..H {
            for xx in 0..w {
                let p = r.pixel(xx, y);
                for c in 0..3 {
                    // BGR, scaled to [-1, 1] (PaddleOCR rec preprocessing)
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
        let mut parts = Vec::new();
        for l in lines(&img) {
            let t = self.run(&l).context("PP-OCRv5 recogniser")?;
            if !t.is_empty() {
                parts.push(t);
            }
        }
        Ok(parts.join(" "))
    }
}

/// Horizontal text lines of a block crop, top to bottom, each trimmed to its ink with a 3 px
/// margin. Rows count as ink when at least 1.5% of the width (min 2 px) is ink; gaps up to 2 px
/// (accents, broken strokes) are merged; runs under 8 px are dots or noise. No line found = the
/// whole crop.
pub fn lines(img: &RgbImage) -> Vec<RgbImage> {
    let (w, h) = (img.w, img.h);
    if w < 4 || h < 4 {
        return vec![img.clone()];
    }
    let g = img.to_gray();
    let mean = g.iter().map(|&v| v as u64).sum::<u64>() as f32 / g.len() as f32;
    let dark_text = mean >= 128.0;
    let ink = |x: usize, y: usize| {
        let v = g[y * w + x];
        if dark_text { v < 150 } else { v > 160 }
    };
    let thresh = ((w as f32 * 0.015) as usize).max(2);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut start = None;
    for y in 0..=h {
        let on = y < h && (0..w).filter(|&x| ink(x, y)).count() >= thresh;
        match (on, start) {
            (true, None) => start = Some(y),
            (false, Some(s)) => {
                match runs.last_mut() {
                    Some(last) if s - last.1 <= 2 => last.1 = y,
                    _ => runs.push((s, y)),
                }
                start = None;
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (a, b) in runs.into_iter().filter(|r| r.1 - r.0 >= 8) {
        let cols: Vec<usize> = (0..w).filter(|&x| (a..b).any(|y| ink(x, y))).collect();
        let (Some(&x0), Some(&x1)) = (cols.first(), cols.last()) else {
            continue;
        };
        out.push(img.crop(x0 as i32 - 3, a as i32 - 3, x1 as i32 + 4, b as i32 + 3));
    }
    if out.is_empty() {
        vec![img.clone()]
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(w: usize, h: usize, bars: &[(usize, usize, usize, usize)]) -> RgbImage {
        let mut img = RgbImage::new(w, h, vec![255; w * h * 3]);
        for &(x0, y0, x1, y1) in bars {
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y * w + x) * 3;
                    img.data[i..i + 3].copy_from_slice(&[0, 0, 0]);
                }
            }
        }
        img
    }

    #[test]
    fn two_lines_split_and_trimmed() {
        let img = page(100, 60, &[(10, 5, 90, 20), (30, 35, 70, 50)]);
        let l = lines(&img);
        assert_eq!(l.len(), 2);
        assert!(l[1].w < l[0].w, "second line is trimmed to its ink");
    }

    #[test]
    fn accent_gap_merges_and_dots_drop() {
        // an accent 2 px above its line stays with it; a lone 3 px dot is dropped
        let img = page(
            100,
            60,
            &[(20, 4, 24, 8), (10, 10, 90, 24), (50, 50, 53, 53)],
        );
        assert_eq!(lines(&img).len(), 1);
    }

    #[test]
    fn blank_crop_is_read_whole() {
        let img = page(40, 30, &[]);
        assert_eq!(lines(&img).len(), 1);
    }
}
