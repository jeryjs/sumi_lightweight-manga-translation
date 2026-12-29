//! Layout stage: Koharu layout-highres split ONNX (perennialtech main + fp16 mask head)
//! with the pure-Rust RF-DETR post-processing from sumi-koharu (D20).
//! Preprocess ported from the P1d harness (cv2 INTER_AREA down / bilinear up, white
//! 1920 canvas, ImageNet normalisation).

use std::path::Path;

use anyhow::Result;
use image::RgbImage;
use ort::session::Session;
use ort::value::Tensor;
use sumi_koharu::koharu_layout_highres::{self as klh, Layout, Thresholds};

use crate::runtime::{Device, Runtime, oe};

pub const RES: usize = 1920;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

fn area_weights(input: usize, output: usize) -> Vec<f32> {
    let scale = input as f64 / output as f64;
    let mut weights = vec![0.0f32; output * input];
    for (dst, row) in weights.chunks_exact_mut(input).enumerate() {
        let start = dst as f64 * scale;
        let end = start + scale;
        let cell = scale.min(input as f64 - start);
        let last = (end.floor() as i64).min(input as i64 - 1);
        let first = (start.ceil() as i64).min(last);
        if first as f64 - start > 1e-3 {
            row[first as usize - 1] += ((first as f64 - start) / cell) as f32;
        }
        for src in first..last {
            row[src as usize] += (1.0 / cell) as f32;
        }
        if end - last as f64 > 1e-3 {
            row[last as usize] += ((end - last as f64).min(1.0).min(cell) / cell) as f32;
        }
    }
    weights
}

/// Page -> normalised CHW [3,1920,1920].
pub fn preprocess(img: &RgbImage) -> Vec<f32> {
    let (h, w) = (img.height() as usize, img.width() as usize);
    let raw = img.as_raw();
    let scale = RES as f64 / h.max(w) as f64;
    let side = |len: usize| ((len as f64 * scale).round_ties_even() as i64).max(1) as usize;
    let (nh, nw) = (side(h), side(w));
    let resized: Vec<f32> = if (nh, nw) == (h, w) {
        let mut v = vec![0f32; 3 * h * w];
        for (i, px) in raw.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                v[c * h * w + i] = px[c] as f32;
            }
        }
        v
    } else if scale < 1.0 {
        let rows = area_weights(h, nh);
        let cols = area_weights(w, nw);
        let mut tmp = vec![0f32; 3 * nh * w];
        for c in 0..3 {
            for ih in 0..nh {
                let r = &rows[ih * h..(ih + 1) * h];
                for x in 0..w {
                    let mut acc = 0f32;
                    for (y, &rw) in r.iter().enumerate() {
                        if rw != 0.0 {
                            acc += rw * raw[(y * w + x) * 3 + c] as f32;
                        }
                    }
                    tmp[(c * nh + ih) * w + x] = acc;
                }
            }
        }
        let mut out = vec![0f32; 3 * nh * nw];
        for c in 0..3 {
            for ih in 0..nh {
                let row = &tmp[(c * nh + ih) * w..(c * nh + ih + 1) * w];
                for iw in 0..nw {
                    let col = &cols[iw * w..(iw + 1) * w];
                    let acc: f32 = row.iter().zip(col).map(|(a, b)| a * b).sum();
                    out[(c * nh + ih) * nw + iw] = acc.round_ties_even();
                }
            }
        }
        out
    } else {
        let (sy, sx) = (h as f64 / nh as f64, w as f64 / nw as f64);
        let axis = |dst: usize, len: usize, s: f64| {
            let real = (s * (dst as f64 + 0.5) - 0.5).max(0.0);
            let i0 = (real.floor() as usize).min(len - 1);
            if i0 < len - 1 {
                (i0, i0 + 1, real - i0 as f64)
            } else {
                (i0, i0, 0.0)
            }
        };
        let mut out = vec![0f32; 3 * nh * nw];
        for dy in 0..nh {
            let (y0, y1, wy) = axis(dy, h, sy);
            for dx in 0..nw {
                let (x0, x1, wx) = axis(dx, w, sx);
                for c in 0..3 {
                    let p = |yy: usize, xx: usize| raw[(yy * w + xx) * 3 + c] as f64;
                    let top = p(y0, x0) + (p(y0, x1) - p(y0, x0)) * wx;
                    let bot = p(y1, x0) + (p(y1, x1) - p(y1, x0)) * wx;
                    out[(c * nh + dy) * nw + dx] =
                        ((top + (bot - top) * wy) as f32).round_ties_even();
                }
            }
        }
        out
    };
    let plane = RES * RES;
    let mut chw = vec![0f32; 3 * plane];
    for c in 0..3 {
        chw[c * plane..(c + 1) * plane].fill((1.0 - MEAN[c]) / STD[c]);
        for y in 0..nh {
            for x in 0..nw {
                let v = resized[(c * nh + y) * nw + x];
                chw[c * plane + y * RES + x] = (v / 255.0 - MEAN[c]) / STD[c];
            }
        }
    }
    chw
}

/// Mask-head planes (k x 480x480) upscaled to page space. E2: `mask_at` was the serial part of
/// `detect_post` on the GPU thread; planes are independent, so they run on scoped threads.
/// Same output, in order, as calling `klh::mask_at` per plane.
pub fn masks_at(planes: &[f32], k: usize, w: u32, h: u32) -> Vec<klh::Mask> {
    const N: usize = 480 * 480;
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 8)
        .min(k.max(1));
    if threads <= 1 {
        return (0..k)
            .map(|i| klh::mask_at(&planes[i * N..(i + 1) * N], w, h))
            .collect();
    }
    let per = k.div_ceil(threads);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..k)
            .step_by(per)
            .map(|a| {
                let b = (a + per).min(k);
                s.spawn(move || {
                    (a..b)
                        .map(|i| klh::mask_at(&planes[i * N..(i + 1) * N], w, h))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("mask_at thread panicked"))
            .collect()
    })
}

pub struct LayoutModel {
    main: Session,
    head: Session,
    pub device: Device,
    pub thresholds: Thresholds,
    /// last detect: (pre, main, head, post) ms
    pub split: [f64; 4],
}

impl LayoutModel {
    pub fn load(rt: &Runtime, main: &Path, head: &Path, gpu: bool, mem_mb: usize) -> Result<Self> {
        let (main, device) = rt.session(main, gpu, mem_mb)?;
        let (head, _) = rt.session(head, gpu, mem_mb)?;
        Ok(Self {
            main,
            head,
            device,
            thresholds: Thresholds::default(),
            split: [0.0; 4],
        })
    }

    pub fn detect(&mut self, img: &RgbImage) -> Result<Layout> {
        let t = std::time::Instant::now();
        let chw = preprocess(img);
        let pre = t.elapsed().as_secs_f64() * 1000.0;
        let l = self.detect_with(img, chw)?;
        self.split[0] = pre;
        Ok(l)
    }

    /// Detect with a precomputed [`preprocess`] tensor (I3c: prepared off the GPU thread).
    pub fn detect_with(&mut self, img: &RgbImage, chw: Vec<f32>) -> Result<Layout> {
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1000.0;
        self.split[0] = 0.0;
        let t = std::time::Instant::now();
        let input = Tensor::from_array((vec![1usize, 3, RES, RES], chw)).map_err(oe)?;
        let outs = self
            .main
            .run(ort::inputs!["pixel_values" => input])
            .map_err(oe)?;
        let logits = outs[0].try_extract_tensor::<f32>().map_err(oe)?.1.to_vec();
        let boxes = outs[1].try_extract_tensor::<f32>().map_err(oe)?.1.to_vec();
        let spatial = outs[2].try_extract_tensor::<f32>().map_err(oe)?.1.to_vec();
        let query = outs[3].try_extract_tensor::<f32>().map_err(oe)?.1.to_vec();
        drop(outs);
        self.split[1] = ms(t);
        let t = std::time::Instant::now();
        let (w, h) = (img.width(), img.height());
        let sels = klh::select(&boxes, &logits, w, h, self.thresholds);
        let mut masks = Vec::with_capacity(sels.len());
        if !sels.is_empty() {
            let k = sels.len();
            let mut qf = vec![0f32; k * 256];
            for (i, s) in sels.iter().enumerate() {
                qf[i * 256..(i + 1) * 256]
                    .copy_from_slice(&query[s.query * 256..s.query * 256 + 256]);
            }
            let qt = Tensor::from_array((vec![1usize, k, 256], qf)).map_err(oe)?;
            let st = Tensor::from_array((vec![1usize, 256, 160, 160], spatial)).map_err(oe)?;
            let ho = self
                .head
                .run(ort::inputs!["spatial_features" => st, "query_features" => qt])
                .map_err(oe)?;
            let (_, ml) = ho[0].try_extract_tensor::<f32>().map_err(oe)?;
            self.split[2] = ms(t);
            masks = masks_at(ml, k, w, h);
        }
        let l = klh::layout_from(sels, masks, img);
        self.split[3] = ms(t) - self.split[2];
        Ok(l)
    }
}

#[cfg(test)]
mod masks_at_tests {
    use super::{klh, masks_at};

    #[test]
    fn parallel_masks_match_serial() {
        const N: usize = 480 * 480;
        let k = 13;
        let planes: Vec<f32> = (0..k * N)
            .map(|i| (((i * 7919) % 1000) as f32 / 500.0) - 1.0)
            .collect();
        let (w, h) = (1110, 1600);
        let par = masks_at(&planes, k, w, h);
        assert_eq!(par.len(), k);
        for (i, m) in par.iter().enumerate() {
            let s = klh::mask_at(&planes[i * N..(i + 1) * N], w, h);
            assert_eq!(
                (m.x, m.y, m.width, m.height),
                (s.x, s.y, s.width, s.height),
                "mask {i}"
            );
            assert!(m.pixels == s.pixels, "mask {i} pixels differ");
        }
        assert!(masks_at(&planes, 0, w, h).is_empty());
    }
}
