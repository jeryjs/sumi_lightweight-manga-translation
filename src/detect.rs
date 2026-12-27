//! Stage 1 — text + speech-bubble detection.
//!
//! Model: ogkalu/comic-text-and-bubble-detector (RT-DETR-v2, ONNX int8).
//! Classes: 0 = speech bubble, 1 = text inside bubble, 2 = free text.
//! Input 640x640 RGB float32 [0..1]; outputs labels[N] (int64), boxes[N,4] (x1,y1,x2,y2
//! in original pixel coords, float), scores[N].

use std::path::PathBuf;

use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;

use crate::image_util::{PilKernel, RgbImage, pil_resize};
use crate::runtime::{self, Device, DevicePref, Stage, oe};

pub const LABEL_BUBBLE: i32 = 0;
pub const LABEL_TEXT_BUBBLE: i32 = 1;
pub const LABEL_TEXT_FREE: i32 = 2;

#[derive(Debug, Clone, Copy)]
pub struct DetBox {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub label: i32,
    pub score: f32,
}

impl DetBox {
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

pub fn default_model() -> PathBuf {
    runtime::project_root()
        .join("models")
        .join("detector")
        .join("detector-v4-s_int8.onnx")
}

pub struct Detector {
    session: Session,
    pub device: Device,
}

impl Detector {
    pub fn new(pref: DevicePref) -> Result<Self> {
        let loaded = runtime::make_session(default_model(), Stage::Detect, pref, 4)?;
        Ok(Self {
            session: loaded.session,
            device: loaded.device,
        })
    }

    pub fn detect(&mut self, img: &RgbImage, conf: f32) -> Result<Vec<DetBox>> {
        let (w, h) = (img.w as i64, img.h as i64);
        let rw = 640usize;
        let rh = 640usize;
        let resized = pil_resize(img, rw, rh, PilKernel::Bilinear);
        let plane = rw * rh;
        let mut nchw = vec![0f32; 3 * plane];
        for i in 0..plane {
            let p = &resized.data[i * 3..i * 3 + 3];
            nchw[i] = p[0] as f32 / 255.0;
            nchw[plane + i] = p[1] as f32 / 255.0;
            nchw[2 * plane + i] = p[2] as f32 / 255.0;
        }
        let images = Tensor::from_array(([1usize, 3, rh, rw], nchw)).map_err(oe)?;
        let sizes = Tensor::from_array(([1usize, 2usize], vec![w, h])).map_err(oe)?;
        let outputs = self
            .session
            .run(ort::inputs!["images" => images, "orig_target_sizes" => sizes])
            .map_err(oe)?;

        let (_, labels) = outputs[0].try_extract_tensor::<i64>().map_err(oe)?;
        let (_, boxes) = outputs[1].try_extract_tensor::<f32>().map_err(oe)?;
        let (_, scores) = outputs[2].try_extract_tensor::<f32>().map_err(oe)?;
        let n = labels.len().min(scores.len());
        let mut out = Vec::new();
        let (wi, hi) = (img.w as i32, img.h as i32);
        for i in 0..n {
            let score = scores[i];
            if score < conf {
                continue;
            }
            let b = &boxes[i * 4..i * 4 + 4];
            let x1 = (b[0] as i32).clamp(0, wi);
            let y1 = (b[1] as i32).clamp(0, hi);
            let x2 = (b[2] as i32).clamp(0, wi);
            let y2 = (b[3] as i32).clamp(0, hi);
            if x2 - x1 < 2 || y2 - y1 < 2 {
                continue;
            }
            out.push(DetBox {
                x1,
                y1,
                x2,
                y2,
                label: labels[i] as i32,
                score,
            });
        }
        Ok(out)
    }
}
