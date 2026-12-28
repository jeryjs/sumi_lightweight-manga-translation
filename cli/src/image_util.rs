//! Minimal RGB image type + the image operations the pipeline needs.
//!
//! Resizing is a bit-exact port of Pillow 13's 8-bit resampler (`ImagingResample`):
//! f64 filter coefficients quantised to 22-bit fixed point, int32 accumulation with rounding
//! bias, 8-bit intermediate between the two separable passes, and Pillow's pass-order rule
//! ("vertical first when height is scaled down more than twice as much as width"). This
//! keeps Rust preprocessing identical to the Python reference so model outputs match.

use std::path::Path;

use anyhow::{Context, Result};
use image::{ImageBuffer, Rgb};

/// Save an 8-bit grayscale PNG (debug mask artifacts, like `Image.fromarray(mask)`).
pub fn save_gray_png(path: &Path, w: usize, h: usize, data: &[u8]) -> Result<()> {
    anyhow::ensure!(data.len() == w * h, "invalid grayscale buffer size");
    let buf = image::GrayImage::from_raw(w as u32, h as u32, data.to_vec())
        .context("invalid grayscale buffer")?;
    buf.save(path)
        .with_context(|| format!("saving image {}", path.display()))
}

/// Pillow resampling kernels we need (`Resample.c`: bilinear_filter / bicubic_filter).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PilKernel {
    Bilinear,
    Bicubic,
}

impl PilKernel {
    fn support(self) -> f64 {
        match self {
            PilKernel::Bilinear => 1.0,
            PilKernel::Bicubic => 2.0,
        }
    }
    fn kernel(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            PilKernel::Bilinear => {
                if x < 1.0 {
                    1.0 - x
                } else {
                    0.0
                }
            }
            PilKernel::Bicubic => {
                const A: f64 = -0.5;
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
        }
    }
}

/// Pillow `PRECISION_BITS = 32 - 8 - 2`.
const PRECISION_BITS: u32 = 22;
const PRECISION_ONE: f64 = (1u64 << PRECISION_BITS) as f64;

/// Per-output-pixel filter taps, normalised and quantised exactly like Pillow's
/// `precompute_coeffs` + `normalize_coeffs_8bpc` (INT32 fixed point).
fn precompute_coeffs(
    in_size: usize,
    out_size: usize,
    kernel: PilKernel,
) -> (Vec<i32>, Vec<Vec<i32>>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = kernel.support() * filterscale;
    let inv_filterscale = 1.0 / filterscale;
    let mut xmins = Vec::with_capacity(out_size);
    let mut weights: Vec<Vec<i32>> = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as i32;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i32;
        if xmax > in_size as i32 {
            xmax = in_size as i32;
        }
        let count = (xmax - xmin).max(0) as usize;
        let mut k = Vec::with_capacity(count);
        let mut ww = 0.0f64;
        for x in 0..count {
            let w = kernel.kernel(((x as i32 + xmin) as f64 - center + 0.5) * inv_filterscale);
            k.push(w);
            ww += w;
        }
        if ww != 0.0 {
            for w in &mut k {
                *w /= ww;
            }
        }
        // `normalize_coeffs_8bpc`: round half away from zero, truncating cast like C.
        let kk: Vec<i32> = k
            .iter()
            .map(|&v| {
                if v < 0.0 {
                    (-0.5 + v * PRECISION_ONE) as i32
                } else {
                    (0.5 + v * PRECISION_ONE) as i32
                }
            })
            .collect();
        xmins.push(xmin);
        weights.push(kk);
    }
    (xmins, weights)
}

/// `clip8(ss0)`: arithmetic shift + clamp (same as Pillow's `clip8_lookups`).
#[inline]
fn clip8(acc: i64) -> u8 {
    (acc >> PRECISION_BITS).clamp(0, 255) as u8
}

#[inline]
fn accum_bias() -> i64 {
    1 << (PRECISION_BITS - 1)
}

/// One separable horizontal pass of the 8-bit resampler: `(w, h)` -> `(nw, h)`.
fn resample_horizontal(src: &[u8], w: usize, h: usize, nw: usize, kernel: PilKernel) -> Vec<u8> {
    let (xmins, weights) = precompute_coeffs(w, nw, kernel);
    let mut out = vec![0u8; nw * h * 3];
    for y in 0..h {
        let row = &src[y * w * 3..(y + 1) * w * 3];
        let out_row = &mut out[y * nw * 3..(y + 1) * nw * 3];
        for xx in 0..nw {
            let xmin = xmins[xx] as usize;
            let k = &weights[xx];
            for c in 0..3 {
                let mut acc = accum_bias();
                for (x, &kv) in k.iter().enumerate() {
                    acc += row[(xmin + x) * 3 + c] as i64 * kv as i64;
                }
                out_row[xx * 3 + c] = clip8(acc);
            }
        }
    }
    out
}

/// One separable vertical pass of the 8-bit resampler: `(w, h)` -> `(w, nh)`.
fn resample_vertical(src: &[u8], w: usize, h: usize, nh: usize, kernel: PilKernel) -> Vec<u8> {
    let (ymins, weights) = precompute_coeffs(h, nh, kernel);
    let stride = w * 3;
    let mut out = vec![0u8; w * nh * 3];
    for yy in 0..nh {
        let ymin = ymins[yy] as usize;
        let k = &weights[yy];
        let out_row = &mut out[yy * stride..(yy + 1) * stride];
        for x in 0..w {
            let base = x * 3;
            for c in 0..3 {
                let mut acc = accum_bias();
                for (y, &kv) in k.iter().enumerate() {
                    acc += src[(ymin + y) * stride + base + c] as i64 * kv as i64;
                }
                out_row[base + c] = clip8(acc);
            }
        }
    }
    out
}

/// Pillow-exact 8-bit resampler (`Image.resize(..., BILINEAR|BICUBIC)` on an RGB image).
pub fn pil_resize(img: &RgbImage, nw: usize, nh: usize, kernel: PilKernel) -> RgbImage {
    let (w, h) = (img.w, img.h);
    let need_h = nw != w;
    let need_v = nh != h;
    if !need_h && !need_v {
        return img.clone();
    }
    // Pillow: run the vertical pass first when height is scaled down more than twice as
    // much as width (changes which pass rounds in 8 bits).
    let dw = w as i64 - nw as i64;
    let dh = h as i64 - nh as i64;
    let horizontal_first = !(dh > 0 && dh > dw * 2);
    let mut cur = img.data.clone();
    let (mut cw, mut ch) = (w, h);
    if horizontal_first {
        if need_h {
            cur = resample_horizontal(&cur, cw, ch, nw, kernel);
            cw = nw;
        }
        if need_v {
            cur = resample_vertical(&cur, cw, ch, nh, kernel);
            ch = nh;
        }
    } else {
        if need_v {
            cur = resample_vertical(&cur, cw, ch, nh, kernel);
            ch = nh;
        }
        if need_h {
            cur = resample_horizontal(&cur, cw, ch, nw, kernel);
            cw = nw;
        }
    }
    RgbImage {
        w: cw,
        h: ch,
        data: cur,
    }
}

#[derive(Clone, Debug)]
pub struct RgbImage {
    pub w: usize,
    pub h: usize,
    /// RGB8, row-major, `w * h * 3` bytes.
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(w: usize, h: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), w * h * 3, "invalid RGB buffer size");
        Self { w, h, data }
    }

    pub fn load(path: &Path) -> Result<Self> {
        let img = image::open(path)
            .with_context(|| format!("opening image {}", path.display()))?
            .to_rgb8();
        Ok(Self {
            w: img.width() as usize,
            h: img.height() as usize,
            data: img.into_raw(),
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let buf =
            ImageBuffer::<Rgb<u8>, _>::from_raw(self.w as u32, self.h as u32, self.data.clone())
                .context("invalid RGB buffer")?;
        buf.save(path)
            .with_context(|| format!("saving image {}", path.display()))
    }

    pub fn save_png(&self, path: &Path) -> Result<()> {
        self.save(path)
    }

    /// Decode an encoded image (JPEG/PNG/WebP...) from memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let img = image::load_from_memory(bytes)
            .context("decoding image")?
            .to_rgb8();
        Ok(Self {
            w: img.width() as usize,
            h: img.height() as usize,
            data: img.into_raw(),
        })
    }

    /// Encode as PNG into memory.
    pub fn to_png_bytes(&self) -> Result<Vec<u8>> {
        let mut out = std::io::Cursor::new(Vec::new());
        image::write_buffer_with_format(
            &mut out,
            &self.data,
            self.w as u32,
            self.h as u32,
            image::ExtendedColorType::Rgb8,
            image::ImageFormat::Png,
        )
        .context("encoding PNG")?;
        Ok(out.into_inner())
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.w + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    /// Crop to `[x1, x2) x [y1, y2)` with Pillow semantics: coordinates are clamped to the image.
    pub fn crop(&self, x1: i32, y1: i32, x2: i32, y2: i32) -> RgbImage {
        let cx1 = x1.clamp(0, self.w as i32) as usize;
        let cy1 = y1.clamp(0, self.h as i32) as usize;
        let cx2 = x2.clamp(0, self.w as i32) as usize;
        let cy2 = y2.clamp(0, self.h as i32) as usize;
        if cx2 <= cx1 || cy2 <= cy1 {
            return RgbImage {
                w: 0,
                h: 0,
                data: Vec::new(),
            };
        }
        let cw = cx2 - cx1;
        let ch = cy2 - cy1;
        let mut data = Vec::with_capacity(cw * ch * 3);
        for y in cy1..cy2 {
            let start = (y * self.w + cx1) * 3;
            data.extend_from_slice(&self.data[start..start + cw * 3]);
        }
        RgbImage { w: cw, h: ch, data }
    }

    /// Pillow's `convert("L")`: `(R*19595 + G*38470 + B*7471 + 0x8000) >> 16` per pixel.
    #[inline]
    pub fn luma(r: u8, g: u8, b: u8) -> u8 {
        ((r as u32 * 19595 + g as u32 * 38470 + b as u32 * 7471 + 0x8000) >> 16) as u8
    }

    /// Grayscale copy via Pillow's `convert("L")` formula.
    pub fn to_gray(&self) -> Vec<u8> {
        self.data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| Self::luma(p[0], p[1], p[2]))
            .collect()
    }

    /// Mean and population std of the luma (Pillow `convert("L")` values) inside
    /// `[x1, x2) x [y1, y2)`.
    pub fn luma_stats(&self, x1: usize, y1: usize, x2: usize, y2: usize) -> (f32, f32) {
        let x2 = x2.min(self.w);
        let y2 = y2.min(self.h);
        if x1 >= x2 || y1 >= y2 {
            return (255.0, 0.0);
        }
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        let mut n = 0u64;
        for y in y1..y2 {
            for x in x1..x2 {
                let p = self.pixel(x, y);
                let l = Self::luma(p[0], p[1], p[2]) as f64;
                sum += l;
                sum2 += l * l;
                n += 1;
            }
        }
        let mean = sum / n as f64;
        let var = (sum2 / n as f64 - mean * mean).max(0.0);
        (mean as f32, var.sqrt() as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luma_matches_pillow_formula() {
        assert_eq!(RgbImage::luma(255, 255, 255), 255);
        assert_eq!(RgbImage::luma(0, 0, 0), 0);
        // Pillow: (255*19595 + 0 + 0 + 0x8000) >> 16 = 76
        assert_eq!(RgbImage::luma(255, 0, 0), 76);
    }

    #[test]
    fn pillow_resize_identity_and_passthrough() {
        let img = RgbImage::new(3, 2, (0..18).collect());
        let same = pil_resize(&img, 3, 2, PilKernel::Bilinear);
        assert_eq!(same.data, img.data);
        // width-only change must not touch the vertical direction
        let wide = pil_resize(&img, 6, 2, PilKernel::Bilinear);
        assert_eq!((wide.w, wide.h), (6, 2));
    }

    #[test]
    fn pillow_resize_box_average_of_constant_is_constant() {
        let img = RgbImage::new(10, 10, vec![200u8; 300]);
        let out = pil_resize(&img, 4, 7, PilKernel::Bicubic);
        assert!(out.data.iter().all(|&v| v == 200));
    }
}
