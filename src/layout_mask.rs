//! Glyph-level text masks from Koharu Layout HighRes (RF-DETR Seg 2XL, 1920 px input).
//!
//! Predicts instance masks for four classes — text, onomatopoeia, bubble, panel — so the
//! inpaint mask can erase only glyph pixels (dilated) instead of whole rectangles, and the
//! SFX stage can tell onomatopoeia from dialogue / bubbles.
//!
//! ONNX: erdeneetemp/koharu-layout-highres-onnx (Apache-2.0)
//!   input  "input"  [1,3,1920,1920] float32 RGB; page resized so the long side is 1920,
//!          placed top-left on a white 1920x1920 canvas, ImageNet-normalised
//!   output "dets"   [1,300,4] cxcywh normalised (unused)
//!          "labels" [1,300,5] logits: text, onomatopoeia, bubble, panel, unused
//!          "masks"  [1,300,480,480] mask logits over the whole input (inside where > 0)
//!   post: sigmoid class logits, top 160 query/class pairs, thresholds
//!         text 0.25 / ono 0.30 / bubble 0.50 / panel 0.40

use std::path::PathBuf;

use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;

use crate::image_util::{PilKernel, RgbImage, pil_resize};
use crate::mask::{BitMask, py_round};
use crate::runtime::{self, Device, DevicePref, Stage, oe};

const SIZE: usize = 1920;
const MASK_SIDE: usize = 480;
const NQ: usize = 300;
const TOPK: usize = 160;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const THRESHOLDS: [f32; 4] = [0.25, 0.30, 0.50, 0.40];
const CLASS_TEXT: usize = 0;
const CLASS_ONO: usize = 1;
const CLASS_BUBBLE: usize = 2;
const CLASS_PANEL: usize = 3;

pub fn default_model() -> PathBuf {
    runtime::project_root()
        .join("models")
        .join("koharu-layout")
        .join("model.onnx")
}

#[derive(Debug, Clone)]
pub struct LayoutMasks {
    pub text: BitMask,
    pub ono: BitMask,
    pub bubble: BitMask,
    pub panel: BitMask,
    /// text | onomatopoeia — the pixels to erase for a translated block.
    pub glyph: BitMask,
}

pub struct KoharuLayout {
    session: Session,
    pub device: Device,
}

impl KoharuLayout {
    pub fn available() -> bool {
        default_model().is_file()
    }

    pub fn new(pref: DevicePref) -> Result<Self> {
        let loaded = runtime::make_session(default_model(), Stage::Mask, pref, 8)?;
        Ok(Self {
            session: loaded.session,
            device: loaded.device,
        })
    }

    pub fn predict(&mut self, img: &RgbImage) -> Result<LayoutMasks> {
        let (h, w) = (img.h, img.w);
        let sc = SIZE as f64 / h.max(w) as f64;
        let nh = py_round(h as f64 * sc).max(1) as usize;
        let nw = py_round(w as f64 * sc).max(1) as usize;
        let resized = pil_resize(img, nw, nh, PilKernel::Bilinear);

        // CHW float32 canvas: resized page top-left, white elsewhere, ImageNet normalised
        let plane = SIZE * SIZE;
        let mut chw = vec![0f32; 3 * plane];
        for c in 0..3 {
            let fill = (1.0 - MEAN[c]) / STD[c];
            chw[c * plane..(c + 1) * plane].fill(fill);
        }
        for y in 0..nh {
            for x in 0..nw {
                let p = &resized.data[(y * nw + x) * 3..(y * nw + x) * 3 + 3];
                let d = y * SIZE + x;
                for c in 0..3 {
                    chw[c * plane + d] = (p[c] as f32 / 255.0 - MEAN[c]) / STD[c];
                }
            }
        }
        let input = Tensor::from_array((vec![1usize, 3, SIZE, SIZE], chw)).map_err(oe)?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => input])
            .map_err(oe)?;
        let (_, labels) = outputs[1].try_extract_tensor::<f32>().map_err(oe)?;
        let (_, masks) = outputs[2].try_extract_tensor::<f32>().map_err(oe)?;

        // sigmoid class probabilities for the first 4 classes
        let mut probs = vec![0f32; NQ * 4];
        for q in 0..NQ {
            for c in 0..4 {
                let v = labels[q * 5 + c];
                probs[q * 4 + c] = 1.0 / (1.0 + (-v).exp());
            }
        }
        // top 160 query/class pairs by probability
        let mut idx: Vec<usize> = (0..NQ * 4).collect();
        idx.select_nth_unstable_by(TOPK - 1, |&a, &b| probs[b].total_cmp(&probs[a]));
        idx.truncate(TOPK);
        let mut queries: [Vec<usize>; 4] = Default::default();
        for i in idx {
            let q = i / 4;
            let c = i % 4;
            if probs[i] >= THRESHOLDS[c] {
                queries[c].push(q);
            }
        }

        let mask_at = |qs: &[usize]| -> BitMask {
            if qs.is_empty() {
                return BitMask::new_false(w, h);
            }
            // union (elementwise max) of the selected query masks (480x480)
            let mut logits = vec![f32::NEG_INFINITY; MASK_SIDE * MASK_SIDE];
            for &q in qs {
                let row = &masks[q * MASK_SIDE * MASK_SIDE..(q + 1) * MASK_SIDE * MASK_SIDE];
                for (dst, &v) in logits.iter_mut().zip(row) {
                    if v > *dst {
                        *dst = v;
                    }
                }
            }
            // cv2.resize(480 -> 1920, INTER_LINEAR), crop [:nh, :nw]
            let (cropped, cw, ch) =
                resize_bilinear_region(&logits, MASK_SIDE, MASK_SIDE, SIZE, SIZE, nw, nh);
            // cv2.resize((cw, ch) -> (w, h), INTER_LINEAR) then > 0
            let page = resize_bilinear(&cropped, cw, ch, w, h);
            BitMask {
                w,
                h,
                data: page.into_iter().map(|v| v > 0.0).collect(),
            }
        };

        let text = mask_at(&queries[CLASS_TEXT]);
        let ono = mask_at(&queries[CLASS_ONO]);
        let bubble = mask_at(&queries[CLASS_BUBBLE]);
        let panel = mask_at(&queries[CLASS_PANEL]);
        let mut glyph = text.clone();
        for (g, o) in glyph.data.iter_mut().zip(&ono.data) {
            *g |= *o;
        }
        Ok(LayoutMasks {
            text,
            ono,
            bubble,
            panel,
            glyph,
        })
    }
}

/// OpenCV `cv2.resize(..., INTER_LINEAR)` mapping: `src = (dst + 0.5) * scale - 0.5`,
/// bilinear sampling with border clamping (no antialiasing on downscale).
/// `dw`,`dh` are the full destination size; only the region `[0, cw) x [0, ch)` is computed.
fn resize_bilinear_region(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    cw: usize,
    ch: usize,
) -> (Vec<f32>, usize, usize) {
    let mut out = vec![0f32; cw * ch];
    let scale_x = sw as f64 / dw as f64;
    let scale_y = sh as f64 / dh as f64;
    let max_x = sw as isize - 1;
    let max_y = sh as isize - 1;
    for y in 0..ch {
        let fy = (y as f64 + 0.5) * scale_y - 0.5;
        let y0f = fy.floor();
        let wy = fy - y0f;
        let y0 = (y0f as isize).clamp(0, max_y) as usize;
        let y1 = (y0f as isize + 1).clamp(0, max_y) as usize;
        for x in 0..cw {
            let fx = (x as f64 + 0.5) * scale_x - 0.5;
            let x0f = fx.floor();
            let wx = fx - x0f;
            let x0 = (x0f as isize).clamp(0, max_x) as usize;
            let x1 = (x0f as isize + 1).clamp(0, max_x) as usize;
            let a = src[y0 * sw + x0] as f64;
            let b = src[y0 * sw + x1] as f64;
            let c = src[y1 * sw + x0] as f64;
            let d = src[y1 * sw + x1] as f64;
            let top = a + (b - a) * wx;
            let bot = c + (d - c) * wx;
            out[y * cw + x] = (top + (bot - top) * wy) as f32;
        }
    }
    (out, cw, ch)
}

fn resize_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    resize_bilinear_region(src, sw, sh, dw, dh, dw, dh).0
}

#[cfg(test)]
mod tests {
    use super::resize_bilinear;

    #[test]
    fn bilinear_identity_and_constant() {
        let src: Vec<f32> = (0..16).map(|v| v as f32).collect();
        assert_eq!(resize_bilinear(&src, 4, 4, 4, 4), src);
        let c = vec![2.5f32; 9];
        let out = resize_bilinear(&c, 3, 3, 7, 5);
        assert!(out.iter().all(|&v| (v - 2.5).abs() < 1e-5));
    }
}
