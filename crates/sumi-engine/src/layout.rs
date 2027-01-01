//! Layout stage: Koharu layout-highres split ONNX (perennialtech main + fp16 mask head)
//! with the pure-Rust RF-DETR post-processing from sumi-koharu (D20).
//! Preprocess ported from the P1d harness (cv2 INTER_AREA down / bilinear up, white
//! 1920 canvas, ImageNet normalisation).

use std::path::Path;

use anyhow::Result;
use image::RgbImage;
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use sumi_koharu::koharu_layout_highres::{self as klh, Layout, Thresholds};

use crate::runtime::{Device, Runtime, oe};

/// Native highres input side (D20); the D33 re-exports take 1272 / 1032.
pub const RES: usize = 1920;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// cv2 INTER_AREA taps per output index: (source index, weight) in ascending source order, i.e.
/// only the non-zero entries of the dense weight row of the P1d port. Every source index gets at
/// most one weight, so summing the taps in this order is bit-identical to the dense loops.
fn area_taps(input: usize, output: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = input as f64 / output as f64;
    (0..output)
        .map(|dst| {
            let start = dst as f64 * scale;
            let end = start + scale;
            let cell = scale.min(input as f64 - start);
            let last = (end.floor() as i64).min(input as i64 - 1);
            let first = (start.ceil() as i64).min(last);
            let mut taps = Vec::with_capacity((last - first + 2) as usize);
            if first as f64 - start > 1e-3 {
                taps.push((first as usize - 1, ((first as f64 - start) / cell) as f32));
            }
            for src in first..last {
                taps.push((src as usize, (1.0 / cell) as f32));
            }
            if end - last as f64 > 1e-3 {
                let wl = (end - last as f64).min(1.0).min(cell) / cell;
                taps.push((last as usize, wl as f32));
            }
            taps
        })
        .collect()
}

/// ImageNet normalisation of one 0..255 sample of channel `c`.
fn norm(c: usize, v: f32) -> f32 {
    (v / 255.0 - MEAN[c]) / STD[c]
}

/// Bilinear source pair and weight for one output index (cv2 INTER_LINEAR, half-pixel centres).
fn linear_tap(dst: usize, len: usize, out: usize) -> (usize, usize, f64) {
    let s = len as f64 / out as f64;
    let real = (s * (dst as f64 + 0.5) - 0.5).max(0.0);
    let i0 = (real.floor() as usize).min(len - 1);
    if i0 < len - 1 {
        (i0, i0 + 1, real - i0 as f64)
    } else {
        (i0, i0, 0.0)
    }
}

/// Resize like cv2: INTER_AREA when shrinking, INTER_LINEAR when enlarging (per axis),
/// rounded to u8. Identity when the size is unchanged.
pub fn resize_cv(img: &RgbImage, nw: u32, nh: u32) -> RgbImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if (nw as usize, nh as usize) == (w, h) {
        return img.clone();
    }
    let taps = |len: usize, out: usize| -> Vec<Vec<(usize, f32)>> {
        if out < len {
            area_taps(len, out)
        } else {
            (0..out)
                .map(|d| {
                    let (a, b, f) = linear_tap(d, len, out);
                    vec![(a, (1.0 - f) as f32), (b, f as f32)]
                })
                .collect()
        }
    };
    let (ty, tx) = (taps(h, nh as usize), taps(w, nw as usize));
    let raw = img.as_raw();
    let mut out = RgbImage::new(nw, nh);
    let mut acc = vec![0f32; 3 * w];
    for (oy, row_taps) in ty.iter().enumerate() {
        acc.fill(0.0);
        for &(y, wt) in row_taps {
            for (a, &p) in acc.iter_mut().zip(&raw[y * 3 * w..(y + 1) * 3 * w]) {
                *a += wt * p as f32;
            }
        }
        for (ox, col_taps) in tx.iter().enumerate() {
            let mut s = [0f32; 3];
            for &(x, wt) in col_taps {
                for c in 0..3 {
                    s[c] += wt * acc[3 * x + c];
                }
            }
            out.put_pixel(
                ox as u32,
                oy as u32,
                image::Rgb(s.map(|v| v.round().clamp(0.0, 255.0) as u8)),
            );
        }
    }
    out
}

/// Page -> normalised CHW [3,res,res] (long side scaled to `res`, white padding).
/// cv2 INTER_AREA down / bilinear up as in the P1d harness. Output rows run in parallel: each
/// does the vertical pass over the interleaved RGB source rows, then the horizontal pass and the
/// normalisation straight into the three planes.
pub fn preprocess(img: &RgbImage, res: usize) -> Vec<f32> {
    let (h, w) = (img.height() as usize, img.width() as usize);
    let raw = img.as_raw().as_slice();
    let scale = res as f64 / h.max(w) as f64;
    let side = |len: usize| ((len as f64 * scale).round_ties_even() as i64).max(1) as usize;
    let (nh, nw) = (side(h), side(w));
    let plane = res * res;
    let mut chw = vec![0f32; 3 * plane];
    for (c, p) in chw.chunks_exact_mut(plane).enumerate() {
        p.fill((1.0 - MEAN[c]) / STD[c]);
    }
    let (p0, rest) = chw.split_at_mut(plane);
    let (p1, p2) = rest.split_at_mut(plane);
    let rows = p0[..nh * res]
        .par_chunks_mut(res)
        .zip(p1[..nh * res].par_chunks_mut(res))
        .zip(p2[..nh * res].par_chunks_mut(res))
        .enumerate();
    let stride = 3 * w;
    if (nh, nw) == (h, w) {
        rows.for_each(|(y, ((r0, r1), r2))| {
            let mut out = [r0, r1, r2];
            for (x, px) in raw[y * stride..(y + 1) * stride]
                .as_chunks::<3>()
                .0
                .iter()
                .enumerate()
            {
                for (c, o) in out.iter_mut().enumerate() {
                    o[x] = norm(c, px[c] as f32);
                }
            }
        });
    } else if scale < 1.0 {
        let (ty, tx) = (area_taps(h, nh), area_taps(w, nw));
        rows.for_each_init(
            || vec![0f32; stride],
            |acc, (iy, ((r0, r1), r2))| {
                acc.fill(0.0);
                for &(y, wt) in &ty[iy] {
                    let src = &raw[y * stride..(y + 1) * stride];
                    for (a, &p) in acc.iter_mut().zip(src) {
                        *a += wt * p as f32;
                    }
                }
                let mut out = [r0, r1, r2];
                for (ix, taps) in tx.iter().enumerate() {
                    let mut s = [0f32; 3];
                    for &(x, wt) in taps {
                        for (c, sc) in s.iter_mut().enumerate() {
                            *sc += acc[x * 3 + c] * wt;
                        }
                    }
                    for (c, o) in out.iter_mut().enumerate() {
                        o[ix] = norm(c, s[c].round_ties_even());
                    }
                }
            },
        );
    } else {
        let cols: Vec<_> = (0..nw).map(|dx| linear_tap(dx, w, nw)).collect();
        rows.for_each(|(dy, ((r0, r1), r2))| {
            let (y0, y1, wy) = linear_tap(dy, h, nh);
            let mut out = [r0, r1, r2];
            for (dx, &(x0, x1, wx)) in cols.iter().enumerate() {
                for (c, o) in out.iter_mut().enumerate() {
                    let p = |yy: usize, xx: usize| raw[(yy * w + xx) * 3 + c] as f64;
                    let top = p(y0, x0) + (p(y0, x1) - p(y0, x0)) * wx;
                    let bot = p(y1, x0) + (p(y1, x1) - p(y1, x0)) * wx;
                    o[dx] = norm(c, ((top + (bot - top) * wy) as f32).round_ties_even());
                }
            }
        });
    }
    chw
}

/// Mask-head planes (k x 480x480) upscaled to page space. E2: `mask_at` was the serial part of
/// `detect_post` on the GPU thread; planes are independent, so they run on scoped threads.
/// Same output, in order, as calling `klh::mask_at` per plane.
pub fn masks_at(planes: &[f32], side: usize, k: usize, w: u32, h: u32) -> Vec<klh::Mask> {
    let n = side * side;
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 8)
        .min(k.max(1));
    if threads <= 1 {
        return (0..k)
            .map(|i| klh::mask_at_side(&planes[i * n..(i + 1) * n], side, w, h))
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
                        .map(|i| klh::mask_at_side(&planes[i * n..(i + 1) * n], side, w, h))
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
    int: std::sync::Arc<crate::runtime::Interrupt>,
    head: Session,
    pub device: Device,
    /// input side the main graph was exported for (D33)
    pub res: usize,
    pub thresholds: Thresholds,
    /// Queries per mask-head call: 0 = all in one call (CPU tiers: chunking costs time and saves
    /// no RAM), 16 on gpu-4g (+-1 px, 1920 head 3.8 GB -> ~3.5 GB total VRAM).
    pub chunk: usize,
    /// last detect: (pre, main, head, post) ms
    pub split: [f64; 4],
}

impl LayoutModel {
    pub fn load(
        rt: &Runtime,
        main: &Path,
        head: &Path,
        res: usize,
        gpu: bool,
        mem_mb: usize,
    ) -> Result<Self> {
        let (main, device) = rt.detector_session(main, gpu, mem_mb)?;
        let (head, _) = rt.detector_session(head, gpu, mem_mb)?;
        Ok(Self {
            int: rt.interrupt.clone(),
            main,
            head,
            device,
            res,
            thresholds: Thresholds::default(),
            chunk: 0,
            split: [0.0; 4],
        })
    }

    pub fn detect(&mut self, img: &RgbImage) -> Result<Layout> {
        let t = std::time::Instant::now();
        let chw = preprocess(img, self.res);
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
        let input = Tensor::from_array((vec![1usize, 3, self.res, self.res], chw)).map_err(oe)?;
        let outs = self
            .main
            .run_with_options(ort::inputs!["pixel_values" => input], self.int.opts())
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
            let chunk = if self.chunk == 0 {
                k
            } else {
                self.chunk.min(k)
            };
            let side = (spatial.len() / 256).isqrt();
            for part in sels.chunks(chunk) {
                let c = part.len();
                let mut qf = vec![0f32; c * 256];
                for (i, s) in part.iter().enumerate() {
                    qf[i * 256..(i + 1) * 256]
                        .copy_from_slice(&query[s.query * 256..s.query * 256 + 256]);
                }
                let qt = Tensor::from_array((vec![1usize, c, 256], qf)).map_err(oe)?;
                let st = Tensor::from_array((vec![1usize, 256, side, side], spatial.clone()))
                    .map_err(oe)?;
                let ho = self
                    .head
                    .run_with_options(
                        ort::inputs!["spatial_features" => st, "query_features" => qt],
                        self.int.opts(),
                    )
                    .map_err(oe)?;
                let (shape, ml) = ho[0].try_extract_tensor::<f32>().map_err(oe)?;
                let mside = shape[2] as usize;
                masks.extend(masks_at(ml, mside, c, w, h));
            }
            self.split[2] = ms(t);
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
        const S: usize = 480;
        const N: usize = S * S;
        let k = 13;
        let planes: Vec<f32> = (0..k * N)
            .map(|i| (((i * 7919) % 1000) as f32 / 500.0) - 1.0)
            .collect();
        let (w, h) = (1110, 1600);
        let par = masks_at(&planes, S, k, w, h);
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
        assert!(masks_at(&planes, S, 0, w, h).is_empty());
    }
}

#[cfg(test)]
mod preprocess_tests {
    use super::{MEAN, STD, preprocess};
    use image::RgbImage;

    /// The original dense single-threaded implementation, kept as the reference.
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

    fn reference(img: &RgbImage, res: usize) -> Vec<f32> {
        let (h, w) = (img.height() as usize, img.width() as usize);
        let raw = img.as_raw();
        let scale = res as f64 / h.max(w) as f64;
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
        let plane = res * res;
        let mut chw = vec![0f32; 3 * plane];
        for c in 0..3 {
            chw[c * plane..(c + 1) * plane].fill((1.0 - MEAN[c]) / STD[c]);
            for y in 0..nh {
                for x in 0..nw {
                    let v = resized[(c * nh + y) * nw + x];
                    chw[c * plane + y * res + x] = (v / 255.0 - MEAN[c]) / STD[c];
                }
            }
        }
        chw
    }

    fn page(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let v = |c: u32| {
                let flat = (x / 17 + y / 11) % 3 == 0;
                if flat {
                    255
                } else {
                    ((x * 7 + y * 13 + c * 29) ^ (x * y)) as u8
                }
            };
            image::Rgb([v(0), v(1), v(2)])
        })
    }

    #[test]
    fn matches_dense_reference_bitwise() {
        // area down (portrait, landscape, ratios just below 1 and far below), identity, bilinear up
        let cases = [
            (300, 217, 96),
            (217, 300, 96),
            (250, 400, 64),
            (130, 97, 128),
            (1111, 1601, 312),
            (97, 131, 131),
            (131, 97, 131),
            (40, 64, 128),
            (64, 40, 100),
        ];
        for (w, h, res) in cases {
            let img = page(w, h);
            let (a, b) = (reference(&img, res), preprocess(&img, res));
            assert_eq!(a.len(), b.len());
            let bad = a
                .iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(bad, 0, "{w}x{h} -> {res}: {bad} values differ");
        }
    }
}
