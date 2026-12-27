//! Stage 2 — manga OCR (Japanese), dialogue.
//!
//! Model: ogkalu/manga-ocr-onnx (int8 encoder + decoder exported from manga-ocr-base).
//! One encoder pass per batch of crops; then a greedy decoder loop (max 150 tokens) where
//! finished rows drop out of the active batch (no wasted work on the longest bubble) and the
//! logits are read at each row's own last real token (not the padded end).
//! Confidence = geometric mean of token probabilities.

use std::path::PathBuf;

use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;

use crate::image_util::{PilKernel, RgbImage, pil_resize};
use crate::runtime::{self, Device, DevicePref, Stage, oe};

const IMG: usize = 224;
const PLANE: usize = IMG * IMG;
const SEQ: usize = 197;
const HIDDEN: usize = 768;
const DEC_VOCAB: usize = 6144;
const BOS: i64 = 2;
const EOS: i64 = 3;
const MAX_LEN: usize = 150;
const MAX_STEPS: usize = 160;

#[derive(Debug, Clone)]
pub struct OcrOut {
    pub text: String,
    pub conf: f32,
}

pub struct MangaOcr {
    enc: Session,
    dec: Session,
    pub device: Device,
    vocab: Vec<String>,
    batch_size: usize,
}

fn model_dir() -> PathBuf {
    runtime::project_root().join("models").join("ocr-manga")
}

impl MangaOcr {
    pub fn new(pref: DevicePref) -> Result<Self> {
        let dir = model_dir();
        let enc = runtime::make_session(dir.join("encoder_model_int8.onnx"), Stage::Ocr, pref, 8)?;
        let dec = runtime::make_session(dir.join("decoder_model_int8.onnx"), Stage::Ocr, pref, 8)?;
        let vocab_text = std::fs::read_to_string(dir.join("vocab.txt"))?;
        let vocab: Vec<String> = vocab_text.lines().map(str::to_string).collect();
        Ok(Self {
            enc: enc.session,
            dec: dec.session,
            device: enc.device,
            vocab,
            batch_size: 32,
        })
    }

    /// Pillow-compatible preprocessing: L -> RGB -> 224x224 bilinear, (x/255 - 0.5)/0.5, CHW.
    fn prep(crop: &RgbImage) -> Vec<f32> {
        if crop.w == 0 || crop.h == 0 {
            return vec![0.0; 3 * PLANE];
        }
        let gray = crop.to_gray();
        let mut rgb = Vec::with_capacity(gray.len() * 3);
        for g in gray {
            rgb.extend_from_slice(&[g, g, g]);
        }
        let src = RgbImage::new(crop.w, crop.h, rgb);
        let r = pil_resize(&src, IMG, IMG, PilKernel::Bilinear);
        let mut out = vec![0.0f32; 3 * PLANE];
        for i in 0..PLANE {
            let v = (r.data[i * 3] as f32 / 255.0 - 0.5) / 0.5;
            out[i] = v;
            out[PLANE + i] = v;
            out[2 * PLANE + i] = v;
        }
        out
    }

    pub fn recognize_batch(&mut self, crops: &[RgbImage]) -> Result<Vec<OcrOut>> {
        let mut out = Vec::with_capacity(crops.len());
        for chunk in crops.chunks(self.batch_size) {
            out.extend(self.run_batch(chunk)?);
        }
        Ok(out)
    }

    fn run_batch(&mut self, crops: &[RgbImage]) -> Result<Vec<OcrOut>> {
        let n = crops.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut images = Vec::with_capacity(n * 3 * PLANE);
        for c in crops {
            images.extend(Self::prep(c));
        }
        let img_t = Tensor::from_array((vec![n, 3, IMG, IMG], images)).map_err(oe)?;
        let hidden: Vec<f32> = {
            let out = self
                .enc
                .run(ort::inputs!["pixel_values" => img_t])
                .map_err(oe)?;
            out[0].try_extract_tensor::<f32>().map_err(oe)?.1.to_vec()
        };

        let mut tokens: Vec<Vec<i64>> = vec![vec![BOS]; n];
        let mut logps: Vec<Vec<f64>> = vec![Vec::new(); n];
        let mut active: Vec<usize> = (0..n).collect();

        for _ in 0..MAX_STEPS {
            if active.is_empty() {
                break;
            }
            let max_len = active.iter().map(|&i| tokens[i].len()).max().unwrap_or(0);
            let a = active.len();
            let mut dec_in = vec![EOS; a * max_len];
            for (r, &i) in active.iter().enumerate() {
                let len = tokens[i].len();
                dec_in[r * max_len..r * max_len + len].copy_from_slice(&tokens[i]);
            }
            let mut hs = Vec::with_capacity(a * SEQ * HIDDEN);
            for &i in &active {
                hs.extend_from_slice(&hidden[i * SEQ * HIDDEN..(i + 1) * SEQ * HIDDEN]);
            }
            let ids_t = Tensor::from_array((vec![a, max_len], dec_in)).map_err(oe)?;
            let hs_t = Tensor::from_array((vec![a, SEQ, HIDDEN], hs)).map_err(oe)?;
            let out = self
                .dec
                .run(ort::inputs!["input_ids" => ids_t, "encoder_hidden_states" => hs_t])
                .map_err(oe)?;
            let (_, logits) = out[0].try_extract_tensor::<f32>().map_err(oe)?;

            let mut still: Vec<usize> = Vec::new();
            for (r, &i) in active.iter().enumerate() {
                let last = tokens[i].len() - 1;
                let off = (r * max_len + last) * DEC_VOCAB;
                let row = &logits[off..off + DEC_VOCAB];
                // argmax + softmax probability of the winner (float64 like numpy)
                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (j, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best = j;
                    }
                }
                let mut sum = 0.0f64;
                for &v in row {
                    sum += ((v - best_v) as f64).exp();
                }
                let p_best = 1.0 / sum;
                let next = best as i64;
                tokens[i].push(next);
                if next == EOS || tokens[i].len() >= MAX_LEN {
                    continue;
                }
                logps[i].push((p_best + 1e-12).ln());
                still.push(i);
            }
            active = still;
        }

        Ok(tokens
            .iter()
            .zip(&logps)
            .map(|(ids, lp)| {
                let conf = if lp.is_empty() {
                    1.0
                } else {
                    (lp.iter().sum::<f64>() / lp.len() as f64).exp() as f32
                };
                OcrOut {
                    text: self.decode(ids),
                    conf,
                }
            })
            .collect())
    }

    fn decode(&self, ids: &[i64]) -> String {
        let mut s = String::new();
        for &tid in ids {
            if tid < 5 {
                continue;
            }
            if (tid as usize) < self.vocab.len() {
                s.push_str(&self.vocab[tid as usize]);
            }
        }
        postprocess(&s)
    }
}

/// `"".join(text.split())`, ellipsis normalisation, `[・.]{2,}` -> dots, full-width -> ASCII.
pub fn postprocess(text: &str) -> String {
    let joined: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let replaced = joined.replace('…', "...");
    let chars: Vec<char> = replaced.chars().collect();
    let mut out = String::with_capacity(replaced.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '・' || c == '.' {
            let start = i;
            while i < chars.len() && (chars[i] == '・' || chars[i] == '.') {
                i += 1;
            }
            let run = i - start;
            if run >= 2 {
                out.extend(std::iter::repeat_n('.', run));
            } else {
                out.push(c);
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    // jaconv.h2z(ascii=True, digit=True): half-width ASCII -> full-width, space -> U+3000
    out.chars()
        .map(|c| match c as u32 {
            u @ 0x21..=0x7E => char::from_u32(u + 0xFEE0).unwrap_or(c),
            0x20 => '\u{3000}',
            _ => c,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::postprocess;

    #[test]
    fn postprocess_matches_reference_rules() {
        assert_eq!(postprocess("もう あかん…"), "もうあかん．．．");
        assert_eq!(postprocess("あ・・い"), "あ．．い");
        // full-width input is kept; half-width ASCII is widened (like jaconv.h2z)
        assert_eq!(postprocess("ＡＢＣ１２３！"), "ＡＢＣ１２３！");
        assert_eq!(postprocess("え。"), "え。");
        assert_eq!(postprocess("ﾊｱ!?3~A"), "ﾊｱ！？３～Ａ");
    }
}
