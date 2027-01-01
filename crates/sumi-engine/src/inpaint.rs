//! Inpaint stage: ogkalu LaMa (dynamic) with Koharu-style windowing (windows.rs plan,
//! side 800, per panel; per window Koharu's Lama::inference: whole if <= 800, else contour
//! boxes + margin 128, symmetric pad to 8, alpha-blend by mask). Falls back to Liiesl int8
//! (fixed 512) when the ogkalu run fails, e.g. on CUDA OOM (D20). Ported from the P1f harness.
//! Low tiers (E5) run a fixed-512 model directly: Liiesl int8 or hayai-inpaint-nano.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use image::{GrayImage, Luma, RgbImage, imageops};
use imageproc::contours::{BorderType, find_contours_with_threshold};
use imageproc::distance_transform::Norm;
use imageproc::morphology::{dilate, erode};
use ort::session::Session;
use ort::value::Tensor;
use sumi_image::{PilKernel, pil_resize};
use sumi_koharu::koharu_layout_highres::{Kind, Layout};
use sumi_koharu::{Rect, Region, plan};

use crate::runtime::{Device, Runtime, oe};

const WHOLE: u32 = 800;
const MARGIN: u32 = 128;
const FIXED: usize = 512;

fn sym(i: usize, n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let i = i % (n * 2);
    if i < n { i } else { n * 2 - i - 1 }
}

fn ceil8(v: u32) -> u32 {
    v.div_ceil(8) * 8
}

/// One lettering's dilated glyph mask, in page pixels.
pub struct Hole {
    pub mask: GrayImage,
    pub rect: Rect,
    pub panel: Option<Rect>,
    /// index into layout.lettering
    pub lettering: usize,
}

fn to_rect(b: [f32; 4], w: u32, h: u32) -> Rect {
    let x0 = (b[0].floor().max(0.0) as u32).min(w);
    let y0 = (b[1].floor().max(0.0) as u32).min(h);
    let x1 = (b[2].ceil().max(0.0) as u32).min(w);
    let y1 = (b[3].ceil().max(0.0) as u32).min(h);
    Rect {
        x: x0 as i32,
        y: y0 as i32,
        width: x1.saturating_sub(x0),
        height: y1.saturating_sub(y0),
    }
}

/// Holes for the letterings in `keep` (indices into layout.lettering): glyph mask dilated 3 px (L-inf).
pub fn holes(layout: &Layout, keep: &[usize]) -> Vec<Hole> {
    let (w, h) = (layout.width, layout.height);
    keep.iter()
        .filter_map(|&i| {
            let l = layout.lettering.get(i)?;
            let m = &l.mask;
            if m.width == 0 || m.height == 0 {
                return None;
            }
            // local canvas around the mask with room for the dilation
            let x0 = m.x.saturating_sub(3);
            let y0 = m.y.saturating_sub(3);
            let x1 = (m.x + m.width + 3).min(w);
            let y1 = (m.y + m.height + 3).min(h);
            let mut g = GrayImage::new(x1 - x0, y1 - y0);
            for yy in 0..m.height {
                for xx in 0..m.width {
                    if m.pixels[(yy * m.width + xx) as usize] != 0 {
                        g.put_pixel(m.x + xx - x0, m.y + yy - y0, Luma([255]));
                    }
                }
            }
            let g = dilate(&g, Norm::LInf, 3);
            let mut page = GrayImage::new(w, h);
            imageops::replace(&mut page, &g, x0.into(), y0.into());
            let panel = l
                .panel
                .and_then(|p| layout.panels.get(p))
                .map(|p| to_rect(p.bbox, w, h));
            Some(Hole {
                mask: page,
                rect: Rect {
                    x: x0 as i32,
                    y: y0 as i32,
                    width: x1 - x0,
                    height: y1 - y0,
                },
                panel,
                lettering: i,
            })
        })
        .collect()
}

/// E3: glyphs inside a speech bubble that no lettering mask covers (the layout model missed them,
/// e.g. the middle お of a stacked おおうん) join the hole of the nearest text of that bubble being
/// erased, so the plate never keeps part of the source. A candidate is a dark 8-connected
/// component of the bubble interior (mask eroded 4 px past the outline) that no hole covers, lies
/// within one glyph of the bubble's text, does not touch the interior edge, and is glyph-sized.
/// Returns the number of components added.
pub fn cover_bubble_ink(holes: &mut [Hole], layout: &Layout, page: &RgbImage) -> usize {
    let (pw, ph) = page.dimensions();
    let mut added = 0;
    for bub in &layout.bubbles {
        let text: Vec<usize> = bub
            .lettering
            .iter()
            .copied()
            .filter(|&i| {
                layout
                    .lettering
                    .get(i)
                    .is_some_and(|l| l.kind == Kind::Text)
            })
            .collect();
        // (hole index, bbox) of this bubble's texts that are being erased
        let leads: Vec<(usize, [f32; 4])> = text
            .iter()
            .filter_map(|&i| {
                let k = holes.iter().position(|h| h.lettering == i)?;
                Some((k, layout.lettering[i].bbox))
            })
            .collect();
        if leads.is_empty() {
            continue;
        }
        let m = &bub.mask;
        let (w, h) = (m.width, m.height);
        if w < 16 || h < 16 || m.x + w > pw || m.y + h > ph {
            continue;
        }
        // the bubble's text area (grown by one glyph) and glyph size (column width / line height)
        let (mut near, mut g) = ([i32::MAX, i32::MAX, i32::MIN, i32::MIN], 0i32);
        for &i in &text {
            let b = layout.lettering[i].bbox;
            let b = [
                b[0] as i32,
                b[1] as i32,
                b[2].ceil() as i32,
                b[3].ceil() as i32,
            ];
            near = [
                near[0].min(b[0]),
                near[1].min(b[1]),
                near[2].max(b[2]),
                near[3].max(b[3]),
            ];
            g = g.max((b[2] - b[0]).min(b[3] - b[1]));
        }
        if g < 4 {
            continue;
        }
        let near = [near[0] - g, near[1] - g, near[2] + g, near[3] + g];
        let mut inside = GrayImage::new(w, h);
        for (k, &p) in m.pixels.iter().enumerate() {
            if p != 0 {
                inside.put_pixel(k as u32 % w, k as u32 / w, Luma([255]));
            }
        }
        let inside = erode(&inside, Norm::LInf, 4);
        let luma = |x: u32, y: u32| {
            let p = page.get_pixel(m.x + x, m.y + y).0;
            (p[0] as u32 * 299 + p[1] as u32 * 587 + p[2] as u32 * 114) / 1000
        };
        let mut ls: Vec<u32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .filter(|&(x, y)| inside.get_pixel(x, y).0[0] != 0)
            .map(|(x, y)| luma(x, y))
            .collect();
        if ls.len() < 64 {
            continue;
        }
        let mid = ls.len() / 2;
        let bg = *ls.select_nth_unstable(mid).1;
        if bg < 160 {
            continue; // dark or inverted bubble: no "dark ink on a light balloon" rule
        }
        let cand = |x: u32, y: u32| {
            let (px, py) = (m.x + x, m.y + y);
            inside.get_pixel(x, y).0[0] != 0
                && luma(x, y) + 60 < bg
                && (near[0]..near[2]).contains(&(px as i32))
                && (near[1]..near[3]).contains(&(py as i32))
                && !holes.iter().any(|hh| hh.mask.get_pixel(px, py).0[0] != 0)
        };
        let mut seen = vec![false; (w * h) as usize];
        let mut adds: Vec<(usize, Vec<(u32, u32)>)> = Vec::new();
        for y0 in 0..h {
            for x0 in 0..w {
                let k0 = (y0 * w + x0) as usize;
                if seen[k0] || !cand(x0, y0) {
                    continue;
                }
                seen[k0] = true;
                let (mut stack, mut comp, mut edge) = (vec![(x0, y0)], Vec::new(), false);
                let mut bb = [x0, y0, x0, y0];
                while let Some((x, y)) = stack.pop() {
                    comp.push((x, y));
                    bb = [bb[0].min(x), bb[1].min(y), bb[2].max(x), bb[3].max(y)];
                    for (dx, dy) in [
                        (-1, -1),
                        (0, -1),
                        (1, -1),
                        (-1, 0),
                        (1, 0),
                        (-1, 1),
                        (0, 1),
                        (1, 1),
                    ] {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                            edge = true;
                            continue;
                        }
                        let (nx, ny) = (nx as u32, ny as u32);
                        if inside.get_pixel(nx, ny).0[0] == 0 {
                            edge = true;
                            continue;
                        }
                        let k = (ny * w + nx) as usize;
                        if !seen[k] && cand(nx, ny) {
                            seen[k] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
                let side = ((bb[2] - bb[0]).max(bb[3] - bb[1]) + 1) as i32;
                if edge || comp.len() < 15 || side * 4 < g || side * 5 > g * 8 {
                    continue;
                }
                // nearest erased text of the bubble (distance from the component centre to its box)
                let (cx, cy) = (
                    (m.x + (bb[0] + bb[2]) / 2) as f32,
                    (m.y + (bb[1] + bb[3]) / 2) as f32,
                );
                let dist = |b: &[f32; 4]| {
                    let dx = (b[0] - cx).max(cx - b[2]).max(0.0);
                    let dy = (b[1] - cy).max(cy - b[3]).max(0.0);
                    dx * dx + dy * dy
                };
                let lead = leads
                    .iter()
                    .min_by(|a, b| dist(&a.1).total_cmp(&dist(&b.1)))
                    .map_or(leads[0].0, |l| l.0);
                adds.push((lead, comp));
                added += 1;
            }
        }
        for (k, comp) in adds {
            let hole = &mut holes[k];
            let r = hole.rect;
            let mut u = [
                r.x as u32,
                r.y as u32,
                r.x as u32 + r.width,
                r.y as u32 + r.height,
            ];
            for (x, y) in comp {
                let (px, py) = (m.x + x, m.y + y);
                // 5 px: a glyph's anti-aliased edge; 3 px left a grey ghost (p5)
                let (x1, y1) = (px.saturating_sub(5), py.saturating_sub(5));
                let (x2, y2) = ((px + 6).min(pw), (py + 6).min(ph));
                for yy in y1..y2 {
                    for xx in x1..x2 {
                        hole.mask.put_pixel(xx, yy, Luma([255]));
                    }
                }
                u = [u[0].min(x1), u[1].min(y1), u[2].max(x2), u[3].max(y2)];
            }
            hole.rect = Rect {
                x: u[0] as i32,
                y: u[1] as i32,
                width: u[2] - u[0],
                height: u[3] - u[1],
            };
        }
    }
    added
}

fn boxes_from_mask(mask: &GrayImage) -> Vec<[u32; 4]> {
    let (w, h) = mask.dimensions();
    let mut padded = GrayImage::new(w + 2, h + 2);
    imageops::replace(&mut padded, mask, 1, 1);
    find_contours_with_threshold::<u32>(&padded, 127)
        .into_iter()
        .filter(|c| c.border_type == BorderType::Outer && c.parent.is_none())
        .filter_map(|c| {
            let xs = c.points.iter().map(|p| p.x);
            let ys = c.points.iter().map(|p| p.y);
            let (l, r) = (xs.clone().min()?, xs.max()?);
            let (t, b) = (ys.clone().min()?, ys.max()?);
            Some([l.saturating_sub(1), t.saturating_sub(1), r.min(w), b.min(h)])
        })
        .filter(|[l, t, r, b]| r > l && b > t)
        .collect()
}

fn crop_box(iw: u32, ih: u32, [l, t, r, b]: [u32; 4], margin: u32) -> [u32; 4] {
    let (iw, ih) = (i64::from(iw), i64::from(ih));
    let cw = i64::from(r - l) + 2 * i64::from(margin);
    let ch = i64::from(b - t) + 2 * i64::from(margin);
    let cx = (i64::from(l) + i64::from(r)) / 2;
    let cy = (i64::from(t) + i64::from(b)) / 2;
    let (rl, rr, rt, rb) = (cx - cw / 2, cx + cw / 2, cy - ch / 2, cy + ch / 2);
    let (mut l, mut r, mut t, mut b) = (rl.max(0), rr.min(iw), rt.max(0), rb.min(ih));
    if rl < 0 {
        r += -rl;
    }
    if rr > iw {
        l -= rr - iw;
    }
    if rt < 0 {
        b += -rt;
    }
    if rb > ih {
        t -= rb - ih;
    }
    [
        l.clamp(0, iw) as u32,
        t.clamp(0, ih) as u32,
        r.clamp(0, iw) as u32,
        b.clamp(0, ih) as u32,
    ]
}

/// How the page is split for the model (I3b latency A/B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InpaintMode {
    /// Koharu windows, each run at its own (dynamic) shape.
    Windows,
    /// Koharu windows, each padded to the smallest static square bucket, so ORT
    /// reuses a handful of plans instead of re-planning per window shape.
    Buckets,
    /// One run over the whole page (dynamic shape per page size).
    Whole,
    /// pick Whole / Buckets / Liiesl int8 from free VRAM at load (D20 inpaint policy)
    Auto,
}

const BUCKETS: [usize; 3] = [512, 768, 1024];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InpaintKind {
    /// ogkalu/lama-manga-onnx-dynamic (image + mask, any size).
    Ogkalu,
    /// Liiesl/lama-manga-onnx-quant (single input [1,4,512,512]).
    Liiesl,
    /// JustANormalTinkerer/hayai-inpaint-nano (img [1,3,512,512] 0..1 + hole_mask -> rgb_comp).
    Nano,
}

impl InpaintKind {
    /// Fixed 512x512 input (windowed only; no whole-page run).
    pub fn fixed(self) -> bool {
        self != InpaintKind::Ogkalu
    }
}

struct Model {
    session: Session,
    int: std::sync::Arc<crate::runtime::Interrupt>,
    kind: InpaintKind,
    device: Device,
    /// pad ogkalu inputs to a static bucket shape
    buckets: bool,
}

impl Model {
    /// Koharu `Lama::pad_forward` for ogkalu.
    fn ogkalu(&mut self, img: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let (mut hp, mut wp) = (ceil8(h as u32) as usize, ceil8(w as u32) as usize);
        if self.buckets
            && let Some(&b) = BUCKETS.iter().find(|&&b| b >= hp.max(wp))
        {
            (hp, wp) = (b, b);
        }
        let plane = hp * wp;
        let (raw, mr) = (img.as_raw(), mask.as_raw());
        let mut x = vec![0f32; 3 * plane];
        let mut m = vec![0f32; plane];
        for y in 0..hp {
            let sy = sym(y, h);
            for xx in 0..wp {
                let sx = sym(xx, w);
                let si = (sy * w + sx) * 3;
                let di = y * wp + xx;
                for c in 0..3 {
                    x[c * plane + di] = raw[si + c] as f32 / 255.0;
                }
                if mr[sy * w + sx] != 0 {
                    m[di] = 1.0;
                }
            }
        }
        let it = Tensor::from_array((vec![1usize, 3, hp, wp], x)).map_err(oe)?;
        let mt = Tensor::from_array((vec![1usize, 1, hp, wp], m)).map_err(oe)?;
        let outs = self
            .session
            .run_with_options(ort::inputs!["image" => it, "mask" => mt], self.int.opts())
            .map_err(oe)?;
        let (_, o) = outs[0].try_extract_tensor::<f32>().map_err(oe)?;
        let mut out = img.clone();
        for y in 0..h {
            for xx in 0..w {
                if mr[y * w + xx] != 0 {
                    let si = y * wp + xx;
                    let px =
                        std::array::from_fn(|c| (o[c * plane + si].clamp(0.0, 1.0) * 255.0) as u8);
                    out.put_pixel(xx as u32, y as u32, image::Rgb(px));
                }
            }
        }
        Ok(out)
    }

    /// Koharu `Lama::inference`: whole if long side <= 800, else contour boxes + margin.
    fn koharu(&mut self, img: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
        if img.width().max(img.height()) <= WHOLE {
            return self.ogkalu(img, mask);
        }
        let mut result = img.clone();
        for bx in boxes_from_mask(mask) {
            let [l, t, r, b] = crop_box(img.width(), img.height(), bx, MARGIN);
            let ci = imageops::crop_imm(img, l, t, r - l, b - t).to_image();
            let cm = imageops::crop_imm(mask, l, t, r - l, b - t).to_image();
            let drawn = self.ogkalu(&ci, &cm)?;
            imageops::replace(&mut result, &drawn, l.into(), t.into());
        }
        Ok(result)
    }

    /// Fixed-512 model (Liiesl / nano): native-res embed if the window fits, else aspect-preserving
    /// bicubic fit (P1f harness policy), symmetric pad, blend by mask.
    fn fixed512(&mut self, img: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
        let (cw, ch) = (img.width() as usize, img.height() as usize);
        let scaled = cw > FIXED || ch > FIXED;
        let (sw, sh) = if scaled {
            let s = FIXED as f64 / cw.max(ch) as f64;
            (
                ((cw as f64 * s).round() as usize).clamp(1, FIXED),
                ((ch as f64 * s).round() as usize).clamp(1, FIXED),
            )
        } else {
            (cw, ch)
        };
        let to_pil = |i: &RgbImage| {
            sumi_image::RgbImage::new(i.width() as usize, i.height() as usize, i.as_raw().clone())
        };
        let (srgb, smask): (Vec<u8>, Vec<u8>) = if scaled {
            let rgb = pil_resize(&to_pil(img), sw, sh, PilKernel::Bicubic).data;
            let mut m = vec![0u8; sw * sh];
            for y in 0..sh {
                let sy = (((y as f64 + 0.5) * ch as f64 / sh as f64) as usize).min(ch - 1);
                for x in 0..sw {
                    let sx = (((x as f64 + 0.5) * cw as f64 / sw as f64) as usize).min(cw - 1);
                    m[y * sw + x] = mask.as_raw()[sy * cw + sx];
                }
            }
            (rgb, m)
        } else {
            (img.as_raw().clone(), mask.as_raw().clone())
        };
        let n = FIXED * FIXED;
        let nano = self.kind == InpaintKind::Nano;
        // Liiesl: [rgb * keep, hole] in one tensor; nano: rgb (0..1) and hole_mask apart
        let mut input = vec![0f32; if nano { 3 * n } else { 4 * n }];
        let mut holes = vec![0f32; if nano { n } else { 0 }];
        for y in 0..FIXED {
            let sy = sym(y, sh);
            for x in 0..FIXED {
                let sx = sym(x, sw);
                let i = y * FIXED + x;
                let hole = smask[sy * sw + sx] != 0;
                let keep = if hole && !nano { 0.0 } else { 1.0 / 255.0 };
                for c in 0..3 {
                    input[c * n + i] = srgb[(sy * sw + sx) * 3 + c] as f32 * keep;
                }
                let h = if hole { 1.0 } else { 0.0 };
                if nano {
                    holes[i] = h;
                } else {
                    input[3 * n + i] = h;
                }
            }
        }
        let outs = if nano {
            let t = Tensor::from_array((vec![1usize, 3, FIXED, FIXED], input)).map_err(oe)?;
            let m = Tensor::from_array((vec![1usize, 1, FIXED, FIXED], holes)).map_err(oe)?;
            self.session
                .run_with_options(ort::inputs!["img" => t, "hole_mask" => m], self.int.opts())
                .map_err(oe)?
        } else {
            let t = Tensor::from_array((vec![1usize, 4, FIXED, FIXED], input)).map_err(oe)?;
            self.session
                .run_with_options(ort::inputs!["input" => t], self.int.opts())
                .map_err(oe)?
        };
        let (_, o) = outs[0].try_extract_tensor::<f32>().map_err(oe)?;
        let mut cut = vec![0u8; sw * sh * 3];
        for y in 0..sh {
            for x in 0..sw {
                for c in 0..3 {
                    cut[(y * sw + x) * 3 + c] =
                        (o[c * n + y * FIXED + x].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        let back = if scaled {
            pil_resize(
                &sumi_image::RgbImage::new(sw, sh, cut),
                cw,
                ch,
                PilKernel::Bicubic,
            )
            .data
        } else {
            cut
        };
        let mut out = img.clone();
        for (i, &mv) in mask.as_raw().iter().enumerate() {
            if mv != 0 {
                let (x, y) = ((i % cw) as u32, (i / cw) as u32);
                out.put_pixel(
                    x,
                    y,
                    image::Rgb([back[i * 3], back[i * 3 + 1], back[i * 3 + 2]]),
                );
            }
        }
        Ok(out)
    }

    fn window(&mut self, img: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
        match self.kind {
            InpaintKind::Ogkalu => self.koharu(img, mask),
            InpaintKind::Liiesl | InpaintKind::Nano => self.fixed512(img, mask),
        }
    }
}

/// Windowed run over `holes` with one model.
fn union_of(w: u32, h: u32, holes: &[Hole]) -> GrayImage {
    let mut union = GrayImage::new(w, h);
    for hole in holes {
        for (d, s) in union.iter_mut().zip(hole.mask.iter()) {
            *d |= *s;
        }
    }
    union
}

/// One model run: whole page (ogkalu only) or windowed.
fn run_model(
    model: &mut Model,
    mode: InpaintMode,
    img: &RgbImage,
    holes: &[Hole],
) -> Result<RgbImage> {
    if mode == InpaintMode::Whole && !model.kind.fixed() {
        let union = union_of(img.width(), img.height(), holes);
        return model.ogkalu(img, &union);
    }
    run_windows(model, img, holes)
}

fn run_windows(model: &mut Model, img: &RgbImage, holes: &[Hole]) -> Result<RgbImage> {
    let (w, h) = img.dimensions();
    let union = union_of(w, h, holes);
    let regions: Vec<Region> = holes
        .iter()
        .map(|h| Region {
            rect: h.rect,
            panel: h.panel,
        })
        .collect();
    let mut result = img.clone();
    for win in plan(&regions, w, h, WHOLE) {
        let r = win.rect;
        let (wx, wy) = (r.x.max(0) as u32, r.y.max(0) as u32);
        let (ww, wh) = (r.width.min(w - wx), r.height.min(h - wy));
        if ww == 0 || wh == 0 {
            continue;
        }
        let cut = imageops::crop_imm(&union, wx, wy, ww, wh).to_image();
        if cut.iter().all(|&v| v == 0) {
            continue;
        }
        let crop = imageops::crop_imm(img, wx, wy, ww, wh).to_image();
        let drawn = model.window(&crop, &cut)?;
        // paste only this window's own holes
        for &ri in &win.regions {
            let m = &holes[ri].mask;
            for y in 0..wh {
                for x in 0..ww {
                    if m.get_pixel(wx + x, wy + y).0[0] != 0 {
                        result.put_pixel(wx + x, wy + y, *drawn.get_pixel(x, y));
                    }
                }
            }
        }
    }
    Ok(result)
}

pub struct Inpainter {
    rt: Runtime,
    primary: Model,
    fallback_path: Option<PathBuf>,
    fallback: Option<Model>,
    gpu: bool,
    mem_mb: usize,
    mode: InpaintMode,
    /// set once the fallback model took over
    pub fell_back: bool,
}

impl Inpainter {
    pub fn load(
        rt: &Runtime,
        path: &Path,
        kind: InpaintKind,
        fallback: Option<PathBuf>,
        gpu: bool,
        mem_mb: usize,
    ) -> Result<Self> {
        let (session, device) = rt.heavy_session(path, gpu, mem_mb)?;
        Ok(Self {
            rt: rt.clone(),
            primary: Model {
                int: rt.interrupt.clone(),
                session,
                kind,
                device,
                buckets: false,
            },
            fallback_path: fallback,
            fallback: None,
            gpu,
            mem_mb,
            mode: InpaintMode::Windows,
            fell_back: false,
        })
    }

    pub fn device(&self) -> Device {
        self.primary.device
    }

    pub fn set_mode(&mut self, mode: InpaintMode) {
        self.mode = mode;
        self.primary.buckets = mode == InpaintMode::Buckets;
    }

    pub fn model_name(&self) -> &'static str {
        match (self.fell_back, self.primary.kind) {
            (true, _) => "lama-liiesl-int8",
            (false, InpaintKind::Liiesl) => "lama-liiesl-int8",
            (false, InpaintKind::Nano) => "hayai-inpaint-nano",
            (false, InpaintKind::Ogkalu) => "lama-ogkalu",
        }
    }

    /// Pre-warm at the shapes real pages use: each bucket (Buckets) or one page-sized run.
    pub fn warm(&mut self, page: &RgbImage) -> Result<()> {
        let (w, h) = page.dimensions();
        let mut mask = GrayImage::new(w, h);
        let (mx, my) = (w / 2, h / 4);
        for y in my..(my + 64).min(h) {
            for x in mx..(mx + 32).min(w) {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        if self.mode == InpaintMode::Buckets && self.primary.kind == InpaintKind::Ogkalu {
            for b in BUCKETS {
                let (bw, bh) = ((b as u32).min(w), (b as u32).min(h));
                let img = imageops::crop_imm(page, 0, 0, bw, bh).to_image();
                let m = imageops::crop_imm(&mask, 0, 0, bw, bh).to_image();
                self.primary.ogkalu(&img, &m)?;
            }
            return Ok(());
        }
        let hole = Hole {
            mask,
            rect: Rect {
                x: mx as i32,
                y: my as i32,
                width: 32,
                height: 64,
            },
            panel: None,
            lettering: 0,
        };
        self.inpaint(page, std::slice::from_ref(&hole)).map(|_| ())
    }

    /// Clean plate for `holes`. On a primary failure, loads the Liiesl fallback and retries.
    pub fn inpaint(&mut self, img: &RgbImage, holes: &[Hole]) -> Result<RgbImage> {
        if holes.is_empty() {
            return Ok(img.clone());
        }
        if !self.fell_back {
            match run_model(&mut self.primary, self.mode, img, holes) {
                Ok(out) => return Ok(out),
                // a cancel interrupted the call: not a model failure, keep the primary
                Err(e) if self.rt.interrupt.fired() => return Err(e),
                Err(e) => {
                    let Some(p) = self.fallback_path.clone() else {
                        return Err(e);
                    };
                    tracing::warn!(
                        error = %format!("{e:#}"),
                        fallback = %p.display(),
                        "inpaint failed; switching to the fallback model"
                    );
                    let (session, device) = self
                        .rt
                        .heavy_session(&p, self.gpu, self.mem_mb)
                        .context("loading inpaint fallback")?;
                    self.fallback = Some(Model {
                        int: self.rt.interrupt.clone(),
                        session,
                        kind: InpaintKind::Liiesl,
                        device,
                        buckets: false,
                    });
                    self.fell_back = true;
                }
            }
        }
        match self.fallback.as_mut() {
            Some(m) => run_windows(m, img, holes),
            None => bail!("inpaint fallback not loaded"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_index_repeats_edge() {
        assert_eq!(
            (0..8).map(|i| sym(i, 3)).collect::<Vec<_>>(),
            [0, 1, 2, 2, 1, 0, 0, 1]
        );
    }

    #[test]
    fn crop_box_shifts_inside_page() {
        assert_eq!(
            crop_box(1000, 1000, [10, 10, 20, 20], 128),
            [0, 0, 266, 266]
        );
    }

    #[test]
    fn contour_boxes_split_blobs() {
        let mut m = GrayImage::new(40, 20);
        for (x, y) in [(2, 2), (3, 3), (30, 10)] {
            m.put_pixel(x, y, Luma([255]));
        }
        // diagonal neighbours are one 8-connected blob (as in Koharu's lama processor)
        let mut b = boxes_from_mask(&m);
        b.sort();
        assert_eq!(b, [[2, 2, 4, 4], [30, 10, 31, 11]]);
    }
}
