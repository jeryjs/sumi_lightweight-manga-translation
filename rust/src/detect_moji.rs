//! Stage 1b — SFX-aware text-region detector: Moji Detect RF-DETR.
//!
//! Model: adambarbato/moji-detect-rfdetr (RF-DETR Large, Apache-2.0).
//! Classes: 0 bubble, 1 box (captions), 2 diegetic (signs/screens), 3 free, 4 sfx.
//! Input [1,3,704,704] float32 RGB, direct-square bilinear resize, /255, ImageNet mean/std.
//! Outputs: "dets" [1,300,4] cxcywh normalised; "labels" [1,300,6] raw logits (first 5 classes).
//! Post: per-class thresholds, class-agnostic NMS @0.60. Mirrors `pipeline/detect_moji.py`.

use std::path::PathBuf;

use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;
use serde_json::Value;

use crate::image_util::{PilKernel, RgbImage, pil_resize};
use crate::runtime::{self, Device, DevicePref, Stage, oe};

pub const CLS_BUBBLE: i32 = 0;
pub const CLS_BOX: i32 = 1;
pub const CLS_DIEGETIC: i32 = 2;
pub const CLS_FREE: i32 = 3;
pub const CLS_SFX: i32 = 4;

/// recommended preset from config.json
pub const RECOMMENDED_THRESHOLDS: [f32; 5] = [0.25; 5];

#[derive(Debug, Clone, Copy)]
pub struct MojiBox {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub label: i32,
    pub score: f32,
}

impl MojiBox {
    #[inline]
    pub fn bbox(&self) -> [i32; 4] {
        [self.x1, self.y1, self.x2, self.y2]
    }
    #[inline]
    pub fn w(&self) -> i32 {
        self.x2 - self.x1
    }
    #[inline]
    pub fn h(&self) -> i32 {
        self.y2 - self.y1
    }
}

fn default_dir() -> PathBuf {
    runtime::project_root().join("models").join("moji-detect")
}

/// Greedy class-agnostic NMS on xyxy pixel boxes.
fn nms(boxes: &[[f32; 4]], scores: &[f32], iou_thr: f32) -> Vec<usize> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let areas: Vec<f32> = boxes
        .iter()
        .map(|b| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0))
        .collect();
    let mut keep = Vec::new();
    while !order.is_empty() {
        let i = order[0];
        keep.push(i);
        if order.len() == 1 {
            break;
        }
        let mut rest = Vec::with_capacity(order.len() - 1);
        for &j in &order[1..] {
            let xx1 = boxes[i][0].max(boxes[j][0]);
            let yy1 = boxes[i][1].max(boxes[j][1]);
            let xx2 = boxes[i][2].min(boxes[j][2]);
            let yy2 = boxes[i][3].min(boxes[j][3]);
            let inter = (xx2 - xx1).max(0.0) * (yy2 - yy1).max(0.0);
            let iou = inter / (areas[i] + areas[j] - inter).max(1e-6);
            if iou <= iou_thr {
                rest.push(j);
            }
        }
        order = rest;
    }
    keep
}

pub struct MojiDetector {
    session: Session,
    pub device: Device,
    /// (width, height) of the square model input
    size: (usize, usize),
    mean: [f32; 3],
    std: [f32; 3],
    nms_iou: f32,
}

impl MojiDetector {
    pub fn new(pref: DevicePref) -> Result<Self> {
        let d = default_dir();
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(d.join("config.json"))?)?;
        let isz = cfg["preprocessing"]["input_size"]
            .as_array()
            .map(|a| {
                a.iter()
                    .take(2)
                    .map(|v| v.as_u64().unwrap_or(704) as usize)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| vec![704, 704]);
        let size = (isz[0], isz[1]);
        let read3 = |key: &str, default: [f32; 3]| -> [f32; 3] {
            let mut out = default;
            if let Some(a) = cfg["preprocessing"][key].as_array() {
                for (i, v) in a.iter().take(3).enumerate() {
                    out[i] = v.as_f64().unwrap_or(default[i] as f64) as f32;
                }
            }
            out
        };
        let mean = read3("mean", [0.485, 0.456, 0.406]);
        let std = read3("std", [0.229, 0.224, 0.225]);
        let nms_iou = cfg["postprocessing"]["presets"]["recommended"]["nms_iou"]
            .as_f64()
            .unwrap_or(0.60) as f32;
        let loaded = runtime::make_session(d.join("model.onnx"), Stage::Detect, pref, 4)?;
        Ok(Self {
            session: loaded.session,
            device: loaded.device,
            size,
            mean,
            std,
            nms_iou,
        })
    }

    /// Detections in original pixel coords. `conf` overrides the sfx-class threshold only.
    pub fn detect(&mut self, img: &RgbImage, conf: Option<f32>) -> Result<Vec<MojiBox>> {
        let mut thr = RECOMMENDED_THRESHOLDS;
        if let Some(c) = conf {
            thr[CLS_SFX as usize] = c;
        }
        let (w, h) = (img.w as f32, img.h as f32);
        let (iw, ih) = self.size;
        let resized = pil_resize(img, iw, ih, PilKernel::Bilinear);
        let plane = iw * ih;
        let mut x = vec![0f32; 3 * plane];
        for i in 0..plane {
            let p = &resized.data[i * 3..i * 3 + 3];
            for c in 0..3 {
                x[c * plane + i] = (p[c] as f32 / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        let t = Tensor::from_array((vec![1usize, 3, ih, iw], x)).map_err(oe)?;
        let outputs = self.session.run(ort::inputs!["input" => t]).map_err(oe)?;
        let (_, dets) = outputs[0].try_extract_tensor::<f32>().map_err(oe)?;
        let (_, logits) = outputs[1].try_extract_tensor::<f32>().map_err(oe)?;
        let n = dets.len() / 4;

        let mut cand_boxes: Vec<[f32; 4]> = Vec::new();
        let mut cand_scores: Vec<f32> = Vec::new();
        let mut cand_labels: Vec<i32> = Vec::new();
        for i in 0..n {
            let (cx, cy, bw, bh) = (
                dets[i * 4],
                dets[i * 4 + 1],
                dets[i * 4 + 2],
                dets[i * 4 + 3],
            );
            for c in 0..5usize {
                let l = logits[i * 6 + c];
                let s = 1.0f32 / (1.0 + (-l).exp());
                if s < thr[c] {
                    continue;
                }
                let mut x1 = (cx - bw / 2.0) * w;
                let mut y1 = (cy - bh / 2.0) * h;
                let mut x2 = (cx + bw / 2.0) * w;
                let mut y2 = (cy + bh / 2.0) * h;
                x1 = x1.max(0.0);
                y1 = y1.max(0.0);
                x2 = x2.min(w);
                y2 = y2.min(h);
                if x2 - x1 < 2.0 || y2 - y1 < 2.0 {
                    continue;
                }
                cand_boxes.push([x1, y1, x2, y2]);
                cand_scores.push(s);
                cand_labels.push(c as i32);
            }
        }
        if cand_boxes.is_empty() {
            return Ok(Vec::new());
        }
        let keep = nms(&cand_boxes, &cand_scores, self.nms_iou);
        let mut out = Vec::with_capacity(keep.len());
        for i in keep {
            let b = cand_boxes[i];
            out.push(MojiBox {
                x1: b[0].round() as i32,
                y1: b[1].round() as i32,
                x2: b[2].round() as i32,
                y2: b[3].round() as i32,
                label: cand_labels[i],
                score: cand_scores[i],
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::nms;

    #[test]
    fn nms_keeps_highest_and_drops_overlap() {
        let boxes = vec![
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],
            [50.0, 50.0, 60.0, 60.0],
        ];
        let scores = vec![0.6, 0.9, 0.5];
        let keep = nms(&boxes, &scores, 0.6);
        assert_eq!(keep, vec![1, 2]);
    }
}
