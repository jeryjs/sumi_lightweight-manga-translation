//! OCR stage: muscgab/manga-ocr-charspot-v2 (base default, small for CPU tier) ONNX,
//! single-file backend (boxes/scores/ids/order). Preprocess + decode ported from the P1f
//! harness (Pillow bicubic two-pass resize, median-border pad to a 16-px grid).

use std::path::Path;

use anyhow::{Context, Result};
use image::RgbImage;
use ort::session::Session;
use ort::value::Tensor;
use sumi_image::{PilKernel, pil_resize};

use crate::runtime::{Device, Runtime, oe};

const CELL: usize = 16;

fn pad_grid(h: usize, w: usize, budget: usize) -> (f64, usize, usize) {
    let (mut lo, mut hi) = (1e-4f64, 1000.0f64);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        let gh = (h as f64 * mid / 14.0).ceil();
        let gw = (w as f64 * mid / 14.0).ceil();
        if gh * gw <= budget as f64 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s = lo * CELL as f64 / 14.0;
    let gh = (h as f64 * lo / 14.0).ceil() as usize;
    let gw = (w as f64 * lo / 14.0).ceil() as usize;
    (s, gh, gw)
}

fn median_u8(v: &mut [u8]) -> u8 {
    v.sort_unstable();
    let n = v.len();
    match n {
        0 => 0,
        _ if n % 2 == 1 => v[n / 2],
        _ => ((v[n / 2 - 1] as f64 + v[n / 2] as f64) / 2.0) as u8,
    }
}

/// Crop -> (CHW raw 0..255, H, W).
pub fn preprocess(img: &RgbImage, budget: usize) -> (Vec<f32>, usize, usize) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let (s, gh, gw) = pad_grid(h, w, budget);
    let rw = ((w as f64 * s).round_ties_even() as i64)
        .min((gw * CELL) as i64)
        .max(1) as usize;
    let rh = ((h as f64 * s).round_ties_even() as i64)
        .min((gh * CELL) as i64)
        .max(1) as usize;
    let src = sumi_image::RgbImage::new(w, h, img.as_raw().clone());
    let cur = pil_resize(&src, rw, h, PilKernel::Bicubic);
    let small = pil_resize(&cur, rw, rh, PilKernel::Bicubic).data;
    let mut ch: [Vec<u8>; 3] = Default::default();
    let mut push = |i: usize| {
        for (c, v) in ch.iter_mut().enumerate() {
            v.push(small[i * 3 + c]);
        }
    };
    for x in 0..rw {
        push(x);
        push((rh - 1) * rw + x);
    }
    for y in 0..rh {
        push(y * rw);
        push(y * rw + rw - 1);
    }
    let med = [
        median_u8(&mut ch[0]),
        median_u8(&mut ch[1]),
        median_u8(&mut ch[2]),
    ];
    let (oh, ow) = (gh * CELL, gw * CELL);
    let plane = oh * ow;
    let mut data = vec![0f32; 3 * plane];
    for y in 0..oh {
        for x in 0..ow {
            let px = if y < rh && x < rw {
                let i = (y * rw + x) * 3;
                [small[i], small[i + 1], small[i + 2]]
            } else {
                med
            };
            for c in 0..3 {
                data[c * plane + y * ow + x] = px[c] as f32;
            }
        }
    }
    (data, oh, ow)
}

struct Vocab {
    out: Vec<String>,
    rej: i64,
    marks: Vec<i64>,
    budget: usize,
}

fn load_vocab(dir: &Path) -> Result<Vocab> {
    let cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("config.json")).context("charspot config.json")?,
    )?;
    let v: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("vocab.json")).context("charspot vocab.json")?,
    )?;
    let mut out: Vec<String> = v["characters"]
        .as_array()
        .context("vocab characters")?
        .iter()
        .map(|x| x.as_str().unwrap_or("").to_string())
        .collect();
    let n_cls = cfg["n_cls"].as_u64().unwrap_or(6818) as usize;
    out.resize(out.len().max(n_cls), String::new());
    let p = ['!', '?'];
    for a in p {
        for b in p {
            out.push(format!("{a}{b}"));
        }
    }
    for a in p {
        for b in p {
            for c in p {
                out.push(format!("{a}{b}{c}"));
            }
        }
    }
    Ok(Vocab {
        out,
        rej: cfg["rej_id"].as_i64().unwrap_or(6830),
        marks: cfg["mark_ids"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
            .unwrap_or_default(),
        budget: cfg["input"]["budget_cells"].as_u64().unwrap_or(256) as usize,
    })
}

fn decode(boxes: &[f32], ids: &[i64], order: &[i64], v: &Vocab) -> String {
    let mut text = String::new();
    let mut prev: Option<usize> = None;
    for &k in order {
        let k = k as usize;
        let cid = ids[k];
        if cid == v.rej {
            continue;
        }
        let same = prev.is_some_and(|p| boxes[k * 4..k * 4 + 4] == boxes[p * 4..p * 4 + 4]);
        if !(v.marks.contains(&cid) && same) {
            prev = Some(k);
        }
        if let Some(c) = v.out.get(cid as usize) {
            text.push_str(c);
        }
    }
    text
}

pub struct Charspot {
    session: Session,
    int: std::sync::Arc<crate::runtime::Interrupt>,
    vocab: Vocab,
    pub device: Device,
}

impl Charspot {
    /// `dir` holds model.onnx, config.json, vocab.json.
    pub fn load(rt: &Runtime, dir: &Path, gpu: bool, mem_mb: usize) -> Result<Self> {
        let vocab = load_vocab(dir)?;
        let (session, device) = rt.session(&dir.join("model.onnx"), gpu, mem_mb)?;
        Ok(Self {
            int: rt.interrupt.clone(),
            session,
            vocab,
            device,
        })
    }

    pub fn read(&mut self, crop: &RgbImage) -> Result<String> {
        if crop.width() == 0 || crop.height() == 0 {
            return Ok(String::new());
        }
        let (data, oh, ow) = preprocess(crop, self.vocab.budget);
        let input = Tensor::from_array((vec![1usize, 3, oh, ow], data)).map_err(oe)?;
        let outs = self
            .session
            .run_with_options(ort::inputs!["img" => input], self.int.opts())
            .map_err(oe)?;
        let (_, boxes) = outs[0].try_extract_tensor::<f32>().map_err(oe)?;
        let (_, ids) = outs[2].try_extract_tensor::<i64>().map_err(oe)?;
        let (_, order) = outs[3].try_extract_tensor::<i64>().map_err(oe)?;
        Ok(decode(boxes, ids, order, &self.vocab))
    }
}
