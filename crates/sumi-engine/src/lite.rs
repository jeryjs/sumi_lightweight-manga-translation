//! D34 lite-4g detector: ogkalu comic-text-and-bubble-detector v4-s int8 (text
//! boxes), LGLayout (bubbles with instance masks, panels) and LGTextMask (per-box glyph masks),
//! with an ink-threshold fallback where LGTextMask clearly fails (SFX, logos, barcodes, thick
//! glyphs; X2b). Feeds Koharu's own `layout_from`, so the rest of the pipeline is unchanged.
//! Pre/post follow the model cards (HF-SCOUT usage scripts, X2 eval_cheap/mask_replace).

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use image::RgbImage;
use image::imageops::{self, FilterType};
use ort::session::Session;
use ort::value::Tensor;
use sumi_koharu::koharu_layout_highres::{self as klh, Layout, Mask, Sel};

use crate::runtime::{Device, Runtime, oe};

const TEXT_THR: f32 = 0.35;
/// LGLayout bubble / block / panel
const LG_THR: [f32; 3] = [0.35, 0.35, 0.45];
const LG_NMS: f32 = 0.7;
const LG_EDGE: f64 = 1024.0;
/// LGLayout v2: pages with a shorter long edge are upscaled to it, by at most LG_MAX_UP
const LG_MIN_LONG: f64 = 320.0;
const LG_MAX_UP: f64 = 4.0;
const STRIDE: usize = 32;
const TM_MAX_PIXELS: f64 = 589_824.0;
const TM_MAX_EDGE: f64 = 1280.0;
const TM_PAD: i32 = 24;
const TM_THR: f32 = 0.42;
/// ink fallback when LGTextMask covers less than 1/INK_MISS of the box's ink
const INK_MISS: usize = 10;
// Koharu CLASS_NAMES indices
const L_TEXT: usize = 0;
const L_BUBBLE: usize = 2;
const L_PANEL: usize = 3;

type Bx = [f32; 4];

pub struct LiteDetector {
    text: Session,
    int: std::sync::Arc<crate::runtime::Interrupt>,
    layout: Session,
    mask: Session,
    pub device: Device,
    /// last detect: (pre, boxes, masks, post) ms
    pub split: [f64; 4],
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// HWC u8 -> CHW /255 on a (pw, ph) canvas filled with `pad`.
fn chw(img: &RgbImage, pw: usize, ph: usize, pad: f32) -> Vec<f32> {
    let plane = pw * ph;
    let mut v = vec![pad / 255.0; 3 * plane];
    for (x, y, p) in img.enumerate_pixels() {
        let i = y as usize * pw + x as usize;
        for c in 0..3 {
            v[c * plane + i] = p[c] as f32 / 255.0;
        }
    }
    v
}

fn clip(b: Bx, w: u32, h: u32) -> Option<Bx> {
    let c = [
        b[0].clamp(0.0, w as f32),
        b[1].clamp(0.0, h as f32),
        b[2].clamp(0.0, w as f32),
        b[3].clamp(0.0, h as f32),
    ];
    (c[2] - c[0] >= 1.0 && c[3] - c[1] >= 1.0).then_some(c)
}

fn iou(a: Bx, b: Bx) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let i = iw * ih;
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    if u > 0.0 { i / u } else { 0.0 }
}

/// Greedy NMS, highest score first.
fn nms(mut c: Vec<(f32, Bx, usize)>, thr: f32) -> Vec<(f32, Bx, usize)> {
    c.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept: Vec<(f32, Bx, usize)> = Vec::new();
    for d in c {
        if kept.iter().all(|k| iou(k.1, d.1) < thr) {
            kept.push(d);
        }
    }
    kept
}

fn ibox(b: Bx) -> [i32; 4] {
    [
        b[0].floor() as i32,
        b[1].floor() as i32,
        b[2].ceil() as i32,
        b[3].ceil() as i32,
    ]
}

/// Page-space mask from a bool grid at (ox, oy), cropped to its set pixels.
fn mask_from(grid: &[bool], gw: usize, ox: u32, oy: u32) -> Mask {
    let gh = grid.len().checked_div(gw).unwrap_or(0);
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for y in 0..gh {
        for x in 0..gw {
            if grid[y * gw + x] {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x0 == usize::MAX {
        return Mask {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            pixels: Vec::new(),
        };
    }
    let (bw, bh) = (x1 - x0, y1 - y0);
    let mut pixels = vec![0u8; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            if grid[(y0 + y) * gw + x0 + x] {
                pixels[y * bw + x] = 255;
            }
        }
    }
    Mask {
        x: ox + x0 as u32,
        y: oy + y0 as u32,
        width: bw as u32,
        height: bh as u32,
        pixels,
    }
}

fn box_mask(b: Bx) -> Mask {
    let [x0, y0, x1, y1] = ibox(b);
    let (w, h) = ((x1 - x0).max(0) as u32, (y1 - y0).max(0) as u32);
    Mask {
        x: x0.max(0) as u32,
        y: y0.max(0) as u32,
        width: w,
        height: h,
        pixels: vec![255; (w * h) as usize],
    }
}

/// Bilinear sample of a (w x h) plane at continuous (u, v), edge-clamped.
fn bilinear(p: &[f32], stride: usize, w: usize, h: usize, u: f64, v: f64) -> f32 {
    let (u, v) = (u.max(0.0), v.max(0.0));
    let x0 = (u.floor() as usize).min(w - 1);
    let y0 = (v.floor() as usize).min(h - 1);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = ((u - x0 as f64) as f32, (v - y0 as f64) as f32);
    let fx = if x1 == x0 { 0.0 } else { fx };
    let fy = if y1 == y0 { 0.0 } else { fy };
    let at = |x: usize, y: usize| p[y * stride + x];
    let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
    let bot = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
    top + (bot - top) * fy
}

/// Config `mask_overlap_strategy = confidence_weighted_argmax`: a bubble pixel (prob >= 0.5)
/// belongs to the overlapping bubble with the highest prob * confidence, so conjoined bubbles
/// split at their neck instead of both claiming it.
#[allow(clippy::type_complexity)]
fn overlap_argmax(p: &[(f32, Bx, i32, i32, usize, Vec<f32>)]) -> Vec<(f32, Bx, Mask)> {
    let at = |j: usize, x: i32, y: i32| -> f32 {
        let (_, _, ox, oy, gw, ref v) = p[j];
        let (dx, dy) = (x - ox, y - oy);
        if dx < 0 || dy < 0 || dx as usize >= gw {
            return 0.0;
        }
        v.get(dy as usize * gw + dx as usize)
            .copied()
            .unwrap_or(0.0)
    };
    p.iter()
        .enumerate()
        .map(|(i, (conf, pb, ox, oy, gw, v))| {
            let mut grid = vec![false; v.len()];
            for (k, &pi) in v.iter().enumerate() {
                if pi < 0.5 {
                    continue;
                }
                let (x, y) = (ox + (k % gw) as i32, oy + (k / gw) as i32);
                grid[k] = (0..p.len()).all(|j| {
                    if j == i {
                        return true;
                    }
                    let pj = at(j, x, y);
                    let (a, b) = (pi * conf, pj * p[j].0);
                    pj < 0.5 || a > b || (a == b && i < j)
                });
            }
            (*conf, *pb, mask_from(&grid, *gw, *ox as u32, *oy as u32))
        })
        .collect()
}

/// LGLayout v2 page scale (config `imgsz`, `min_long`, `max_upscale`).
fn lg_scale(long: u32) -> f64 {
    let long = long as f64;
    if long < LG_MIN_LONG {
        (LG_MIN_LONG / long).min(LG_MAX_UP)
    } else {
        (LG_EDGE / long).min(1.0)
    }
}

/// cv2 BORDER_REFLECT index (pad < n).
fn reflect(i: usize, n: usize) -> u32 {
    (if i < n { i } else { (2 * n - 1 - i).min(n - 1) }) as u32
}

/// Otsu threshold of luma values.
fn otsu(hist: &[u32; 256], total: u32) -> u8 {
    let sum: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let (mut wb, mut sb, mut best, mut t) = (0f64, 0f64, -1f64, 0u8);
    for (i, &c) in hist.iter().enumerate() {
        wb += c as f64;
        if wb == 0.0 {
            continue;
        }
        let wf = total as f64 - wb;
        if wf == 0.0 {
            break;
        }
        sb += i as f64 * c as f64;
        let (mb, mf) = (sb / wb, (sum - sb) / wf);
        let v = wb * wf * (mb - mf) * (mb - mf);
        if v > best {
            best = v;
            t = i as u8;
        }
    }
    t
}

impl LiteDetector {
    pub fn load(
        rt: &Runtime,
        text: &Path,
        layout: &Path,
        mask: &Path,
        gpu: bool,
        mem_mb: usize,
    ) -> Result<Self> {
        let (text, device) = rt.detector_session(text, gpu, mem_mb)?;
        let (layout, _) = rt.detector_session(layout, gpu, mem_mb)?;
        let (mask, _) = rt.detector_session(mask, gpu, mem_mb)?;
        Ok(Self {
            int: rt.interrupt.clone(),
            text,
            layout,
            mask,
            device,
            split: [0.0; 4],
        })
    }

    pub fn detect(&mut self, page: &RgbImage) -> Result<Layout> {
        let t = Instant::now();
        let texts = self.text_boxes(page)?;
        let (bubbles, panels) = self.layout_boxes(page)?;
        self.split = [0.0, ms(t), 0.0, 0.0];
        let t = Instant::now();
        let mut sels = Vec::new();
        let mut masks = Vec::new();
        for (score, b) in texts {
            masks.push(self.text_mask(page, b)?);
            sels.push(Sel {
                query: sels.len(),
                label: L_TEXT,
                score,
                bbox: b,
            });
        }
        self.split[2] = ms(t);
        let t = Instant::now();
        for (score, b, m) in bubbles {
            sels.push(Sel {
                query: sels.len(),
                label: L_BUBBLE,
                score,
                bbox: b,
            });
            masks.push(m);
        }
        for (score, b) in panels {
            sels.push(Sel {
                query: sels.len(),
                label: L_PANEL,
                score,
                bbox: b,
            });
            masks.push(box_mask(b));
        }
        let l = klh::layout_from(sels, masks, page);
        self.split[3] = ms(t);
        Ok(l)
    }

    /// ogkalu v4-s: text_bubble + text_free boxes in page pixels.
    fn text_boxes(&mut self, page: &RgbImage) -> Result<Vec<(f32, Bx)>> {
        let (w, h) = page.dimensions();
        let r = imageops::resize(page, 640, 640, FilterType::Triangle);
        let img =
            Tensor::from_array((vec![1usize, 3, 640, 640], chw(&r, 640, 640, 0.0))).map_err(oe)?;
        let size = Tensor::from_array((vec![1usize, 2], vec![w as i64, h as i64])).map_err(oe)?;
        let o = self
            .text
            .run_with_options(
                ort::inputs!["images" => img, "orig_target_sizes" => size],
                self.int.opts(),
            )
            .map_err(oe)?;
        let labels = o["labels"]
            .try_extract_tensor::<i64>()
            .map_err(oe)?
            .1
            .to_vec();
        let boxes = o["boxes"]
            .try_extract_tensor::<f32>()
            .map_err(oe)?
            .1
            .to_vec();
        let scores = o["scores"]
            .try_extract_tensor::<f32>()
            .map_err(oe)?
            .1
            .to_vec();
        let mut out = Vec::new();
        for (i, &s) in scores.iter().enumerate() {
            if s >= TEXT_THR && matches!(labels.get(i), Some(1 | 2)) {
                let b = [
                    boxes[4 * i],
                    boxes[4 * i + 1],
                    boxes[4 * i + 2],
                    boxes[4 * i + 3],
                ];
                if let Some(b) = clip(b, w, h) {
                    out.push((s, b));
                }
            }
        }
        Ok(out)
    }

    /// LGLayout v2 (LibreYOLO26s-seg): bubbles with instance masks (32 prototypes), panels.
    /// Blocks are not used: ogkalu gives the text boxes.
    #[allow(clippy::type_complexity)]
    fn layout_boxes(&mut self, page: &RgbImage) -> Result<(Vec<(f32, Bx, Mask)>, Vec<(f32, Bx)>)> {
        let (w, h) = page.dimensions();
        let scale = lg_scale(w.max(h));
        let nw = ((w as f64 * scale).round() as u32).max(1);
        let nh = ((h as f64 * scale).round() as u32).max(1);
        let r = crate::layout::resize_cv(page, nw, nh);
        let pw = (nw as usize).div_ceil(STRIDE) * STRIDE;
        let ph = (nh as usize).div_ceil(STRIDE) * STRIDE;
        let x =
            Tensor::from_array((vec![1usize, 3, ph, pw], chw(&r, pw, ph, 114.0))).map_err(oe)?;
        let o = self
            .layout
            .run_with_options(ort::inputs!["images" => x], self.int.opts())
            .map_err(oe)?;
        let (s0, p) = o["output0"].try_extract_tensor::<f32>().map_err(oe)?;
        let (a, nf) = (s0[2] as usize, s0[1] as usize);
        let (s1, protos) = o["output1"].try_extract_tensor::<f32>().map_err(oe)?;
        let (np, mh, mw) = (s1[1] as usize, s1[2] as usize, s1[3] as usize);
        let g = |row: usize, i: usize| p[row * a + i];
        let mut cand: [Vec<(f32, Bx, usize)>; 3] = Default::default();
        for i in 0..a {
            let (mut c, mut conf) = (0, f32::MIN);
            for k in 0..3 {
                if g(4 + k, i) > conf {
                    (c, conf) = (k, g(4 + k, i));
                }
            }
            if conf < LG_THR[c] {
                continue;
            }
            let (cx, cy, bw, bh) = (g(0, i), g(1, i), g(2, i), g(3, i));
            cand[c].push((
                conf,
                [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0],
                i,
            ));
        }
        let [bub, _, pan] = cand;
        let to_page = |b: Bx| clip(b.map(|v| (v as f64 / scale) as f32), w, h);
        // (conf, page box, grid origin x/y, grid width, sigmoid probabilities)
        let mut probs: Vec<(f32, Bx, i32, i32, usize, Vec<f32>)> = Vec::new();
        for (conf, b, i) in nms(bub, LG_NMS) {
            let Some(pb) = to_page(b) else { continue };
            let mut plane = vec![0f32; mh * mw];
            for k in 0..np.min(nf.saturating_sub(7)) {
                let c = g(7 + k, i);
                let pr = &protos[k * mh * mw..(k + 1) * mh * mw];
                for (d, s) in plane.iter_mut().zip(pr) {
                    *d += c * s;
                }
            }
            let [x0, y0, x1, y1] = ibox(pb);
            let (gw, gh) = ((x1 - x0) as usize, (y1 - y0) as usize);
            let mut pr = vec![0f32; gw * gh];
            let (sx, sy) = (mw as f64 / pw as f64, mh as f64 / ph as f64);
            for yy in 0..gh {
                let v = ((y0 as f64 + yy as f64 + 0.5) * scale) * sy - 0.5;
                for xx in 0..gw {
                    let u = ((x0 as f64 + xx as f64 + 0.5) * scale) * sx - 0.5;
                    let l = bilinear(&plane, mw, mw, mh, u, v).clamp(-40.0, 40.0);
                    pr[yy * gw + xx] = 1.0 / (1.0 + (-l).exp());
                }
            }
            probs.push((conf, pb, x0, y0, gw, pr));
        }
        let bubbles = overlap_argmax(&probs);
        let panels = nms(pan, LG_NMS)
            .into_iter()
            .filter_map(|(conf, b, _)| to_page(b).map(|b| (conf, b)))
            .collect();
        Ok((bubbles, panels))
    }

    /// LGTextMask v2 erase mask for one text box (+ ink fallback), in page pixels.
    /// The v2 `orient` output (is_vertical, sin, cos) is deliberately unused: the vertical and
    /// tilt decision is Koharu's ink-geometry `typography` (vendored unmodified, D21).
    /// The max_pixels/max_edge cap is v1's; v2 dropped it, Sumi keeps it as a RAM guard.
    fn text_mask(&mut self, page: &RgbImage, b: Bx) -> Result<Mask> {
        let (pw, ph) = (page.width() as i32, page.height() as i32);
        let bx = ibox(b);
        let c = [
            (bx[0] - TM_PAD).max(0),
            (bx[1] - TM_PAD).max(0),
            (bx[2] + TM_PAD).min(pw),
            (bx[3] + TM_PAD).min(ph),
        ];
        let (cw, ch) = ((c[2] - c[0]) as usize, (c[3] - c[1]) as usize);
        if cw == 0 || ch == 0 {
            return Ok(box_mask(b));
        }
        let crop =
            imageops::crop_imm(page, c[0] as u32, c[1] as u32, cw as u32, ch as u32).to_image();
        let scale = (TM_MAX_EDGE / cw.max(ch) as f64)
            .min((TM_MAX_PIXELS / (cw * ch) as f64).sqrt())
            .min(1.0);
        let sw = ((cw as f64 * scale).round() as usize).max(STRIDE);
        let sh = ((ch as f64 * scale).round() as usize).max(STRIDE);
        let (tw, th) = (sw.div_ceil(STRIDE) * STRIDE, sh.div_ceil(STRIDE) * STRIDE);
        let rs = if (sw, sh) == (cw, ch) {
            crop.clone()
        } else {
            imageops::resize(&crop, sw as u32, sh as u32, FilterType::Triangle)
        };
        let plane = tw * th;
        let mut t = vec![0f32; 4 * plane];
        for y in 0..th {
            let ry = reflect(y, sh);
            for x in 0..tw {
                let px = rs.get_pixel(reflect(x, sw), ry);
                for k in 0..3 {
                    t[k * plane + y * tw + x] = px[k] as f32 / 255.0;
                }
            }
        }
        // box prompt (relative to the crop), scaled
        let rel = [bx[0] - c[0], bx[1] - c[1], bx[2] - c[0], bx[3] - c[1]];
        let (fx, fy) = (sw as f64 / cw as f64, sh as f64 / ch as f64);
        let px0 = (rel[0] as f64 * fx).floor() as usize;
        let px1 = ((rel[2] as f64 * fx).ceil() as usize).min(sw);
        let py0 = (rel[1] as f64 * fy).floor() as usize;
        let py1 = ((rel[3] as f64 * fy).ceil() as usize).min(sh);
        for y in py0..py1 {
            t[3 * plane + y * tw + px0..3 * plane + y * tw + px1].fill(1.0);
        }
        let input = Tensor::from_array((vec![1usize, 4, th, tw], t)).map_err(oe)?;
        let o = self
            .mask
            .run_with_options(ort::inputs!["input" => input], self.int.opts())
            .map_err(oe)?;
        let (_, m) = o["mask"].try_extract_tensor::<f32>().map_err(oe)?;
        let erase = &m[..plane];
        let mut grid = vec![false; cw * ch];
        for y in 0..ch {
            let v = (y as f64 + 0.5) / fy - 0.5;
            for x in 0..cw {
                let u = (x as f64 + 0.5) / fx - 0.5;
                grid[y * cw + x] = bilinear(erase, tw, sw, sh, u, v) >= TM_THR;
            }
        }
        // ink fallback inside the box: Otsu split, the minority side is the ink
        let (rx0, ry0, rx1, ry1) = (
            rel[0] as usize,
            rel[1] as usize,
            rel[2] as usize,
            rel[3] as usize,
        );
        let mut hist = [0u32; 256];
        let luma = |x: usize, y: usize| {
            let p = crop.get_pixel(x as u32, y as u32);
            ((p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114) / 1000) as u8
        };
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                hist[luma(x, y) as usize] += 1;
            }
        }
        let total = ((rx1 - rx0) * (ry1 - ry0)) as u32;
        let thr = otsu(&hist, total);
        let dark: u32 = hist[..=thr as usize].iter().sum();
        let dark_ink = dark * 2 <= total;
        let is_ink = |l: u8| if dark_ink { l <= thr } else { l > thr };
        let (mut ink, mut hit) = (0usize, 0usize);
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                if is_ink(luma(x, y)) {
                    ink += 1;
                    hit += grid[y * cw + x] as usize;
                }
            }
        }
        if ink > 0 && hit * INK_MISS < ink {
            for y in ry0..ry1 {
                for x in rx0..rx1 {
                    if is_ink(luma(x, y)) {
                        grid[y * cw + x] = true;
                    }
                }
            }
        }
        let mask = mask_from(&grid, cw, c[0] as u32, c[1] as u32);
        Ok(if mask.width == 0 { box_mask(b) } else { mask })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_keeps_best_of_overlaps() {
        let k = nms(
            vec![
                (0.5, [0.0, 0.0, 10.0, 10.0], 0),
                (0.9, [1.0, 1.0, 10.0, 10.0], 1),
                (0.4, [50.0, 50.0, 60.0, 60.0], 2),
            ],
            0.7,
        );
        assert_eq!(k.iter().map(|d| d.2).collect::<Vec<_>>(), vec![1, 2]);
    }

    #[test]
    fn lg_scale_follows_v2_config() {
        assert_eq!(lg_scale(2048), 0.5);
        assert_eq!(lg_scale(800), 1.0);
        assert_eq!(lg_scale(160), 2.0);
        assert_eq!(lg_scale(50), 4.0);
    }

    #[test]
    fn overlap_goes_to_the_stronger_bubble() {
        // two 4x1 bubbles overlapping at x = 2..4
        let p = vec![
            (0.9, [0.0, 0.0, 4.0, 1.0], 0, 0, 4, vec![0.9; 4]),
            (0.5, [2.0, 0.0, 6.0, 1.0], 2, 0, 4, vec![0.9; 4]),
        ];
        let m = overlap_argmax(&p);
        assert_eq!((m[0].2.x, m[0].2.width), (0, 4));
        assert_eq!((m[1].2.x, m[1].2.width), (4, 2));
    }

    #[test]
    fn otsu_splits_bimodal() {
        let mut h = [0u32; 256];
        h[20] = 100;
        h[240] = 900;
        let t = otsu(&h, 1000);
        assert!((20..240).contains(&t));
    }

    #[test]
    fn mask_from_crops_to_set_pixels() {
        let mut g = vec![false; 5 * 4];
        g[6] = true;
        g[13] = true;
        let m = mask_from(&g, 5, 10, 20);
        assert_eq!((m.x, m.y, m.width, m.height), (11, 21, 3, 2));
        assert_eq!(m.pixels.iter().filter(|&&p| p == 255).count(), 2);
    }
}
