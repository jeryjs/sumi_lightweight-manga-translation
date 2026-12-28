//! Image utilities: re-exported RGB image type + the Pillow-exact resampling the pipeline needs.
//!
//! Resizing is a bit-exact port of Pillow 13's 8-bit resampler (`ImagingResample`):
//! f64 filter coefficients quantised to 22-bit fixed point, int32 accumulation with rounding
//! bias, 8-bit intermediate between the two separable passes, and Pillow's pass-order rule
//! ("vertical first when height is scaled down more than twice as much as width"). This
//! keeps Rust preprocessing identical to the Python reference so model outputs match.

use std::path::Path;

use anyhow::{Context, Result};

pub use sumi_letter::image::RgbImage;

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
