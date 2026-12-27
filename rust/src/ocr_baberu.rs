//! Stage 2b — SFX-capable manga OCR: Baberu OCR (genshiai-daichi/baberu-ocr, Apache-2.0).
//!
//! 115M char-level model (DINOv2 vision + 6-layer decoder) trained on Manga109 incl. 37k
//! sound effects; reads ja / zh / en. ONNX: vision_int4 + decoder_prefill_int8 +
//! decoder_step_int8. Greedy decode with repetition penalty 1.2 and run caps (12 content
//! chars, 16 symbols), following the model's shipped `onnx_infer.py` / `ocr_baberu.py`.

use std::collections::HashSet;
use std::path::PathBuf;

use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use unicode_general_category::{GeneralCategory, get_general_category};

use crate::image_util::{PilKernel, RgbImage, pil_resize};
use crate::runtime::{self, Device, DevicePref, Stage, oe};

const IMG: usize = 224;
const PLANE: usize = IMG * IMG;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const NL: usize = 6; // decoder layers (12 KV tensors)
const BOS: i64 = 1;
const EOS: i64 = 2;

fn model_dir() -> PathBuf {
    runtime::project_root().join("models").join("baberu-ocr")
}

struct Vocab {
    /// id -> text (ids 0..3 are special and map to "")
    id2ch: Vec<String>,
    /// ids that are letters / digits in the original charset (for run capping)
    content: Vec<bool>,
}

fn is_content_char(ch: char) -> bool {
    if matches!(ch, 'ー' | 'ｰ' | '〜' | '~') {
        return false;
    }
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

impl Vocab {
    fn load(path: &std::path::Path) -> Result<Self> {
        let charset: Vec<String> = serde_json::from_str(
            &std::fs::read_to_string(path)
                .with_context(|| format!("reading {}", path.display()))?,
        )
        .context("parsing baberu vocab.json")?;
        let mut id2ch = vec![String::new(); charset.len() + 4];
        let mut content = vec![false; charset.len() + 4];
        for (i, ch) in charset.iter().enumerate() {
            let id = i + 4;
            id2ch[id] = ch.clone();
            let mut chars = ch.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                content[id] = is_content_char(c);
            }
        }
        Ok(Self { id2ch, content })
    }

    fn decode(&self, ids: &[i64]) -> String {
        let mut s = String::new();
        for &id in ids {
            if id >= 4
                && let Some(piece) = self.id2ch.get(id as usize)
            {
                s.push_str(piece);
            }
        }
        s
    }
}

pub struct BaberuOcr {
    vis: Session,
    pre: Session,
    stp: Session,
    pub device: Device,
    vocab: Vocab,
}

impl BaberuOcr {
    pub fn new(pref: DevicePref) -> Result<Self> {
        let d = model_dir();
        let onnx = d.join("onnx");
        let vis = runtime::make_session(onnx.join("vision_int4.onnx"), Stage::Ocr, pref, 8)?;
        let pre =
            runtime::make_session(onnx.join("decoder_prefill_int8.onnx"), Stage::Ocr, pref, 8)?;
        let stp = runtime::make_session(onnx.join("decoder_step_int8.onnx"), Stage::Ocr, pref, 8)?;
        let vocab = Vocab::load(&d.join("tokenizer").join("vocab.json"))?;
        Ok(Self {
            device: vis.device,
            vis: vis.session,
            pre: pre.session,
            stp: stp.session,
            vocab,
        })
    }

    /// BICUBIC 224x224 resize, ImageNet normalisation, NCHW.
    fn prep(crop: &RgbImage) -> Vec<f32> {
        let r = pil_resize(crop, IMG, IMG, PilKernel::Bicubic);
        let mut x = vec![0f32; 3 * PLANE];
        for i in 0..PLANE {
            let p = &r.data[i * 3..i * 3 + 3];
            for c in 0..3 {
                x[c * PLANE + i] = (p[c] as f32 / 255.0 - MEAN[c]) / STD[c];
            }
        }
        x
    }

    pub fn recognize_batch(&mut self, crops: &[RgbImage]) -> Result<Vec<String>> {
        let mut out = Vec::with_capacity(crops.len());
        for c in crops {
            out.push(self.recognize(c)?);
        }
        Ok(out)
    }

    pub fn recognize(&mut self, crop: &RgbImage) -> Result<String> {
        const MAX_NEW_TOKENS: usize = 256;
        const REPETITION_PENALTY: f64 = 1.2;
        const MAX_CONTENT_RUN: usize = 12;
        const MAX_SYMBOL_RUN: usize = 16;

        let x = Self::prep(crop);
        let pix_t = Tensor::from_array((vec![1usize, 3, IMG, IMG], x)).map_err(oe)?;
        let (vis_data, vis_dims) = {
            let out = self
                .vis
                .run(ort::inputs!["pixel_values" => pix_t])
                .map_err(oe)?;
            let (sh, data) = out[0].try_extract_tensor::<f32>().map_err(oe)?;
            (
                data.to_vec(),
                sh.iter().map(|&d| d as usize).collect::<Vec<_>>(),
            )
        };
        let vis_seq = vis_dims[1];
        let embed_dim = vis_dims[2];

        // prefill
        let (mut logits, mut present, mut pdims) = {
            let vis_t = Tensor::from_array((vis_dims.clone(), vis_data)).map_err(oe)?;
            let bos_t = Tensor::from_array((vec![1usize, 1usize], vec![BOS])).map_err(oe)?;
            let out = self
                .pre
                .run(ort::inputs!["vision_embeds" => vis_t, "input_ids" => bos_t])
                .map_err(oe)?;
            let (sh, data) = out[0].try_extract_tensor::<f32>().map_err(oe)?;
            let v = sh[2] as usize;
            let seq_len = sh[1] as usize;
            // last position row
            let logits: Vec<f64> = data[(seq_len - 1) * v..seq_len * v]
                .iter()
                .map(|&x| x as f64)
                .collect();
            let mut present = Vec::with_capacity(2 * NL);
            for k in 1..(1 + 2 * NL) {
                present.push(out[k].try_extract_tensor::<f32>().map_err(oe)?.1.to_vec());
            }
            let pdims: Vec<usize> = out[1]
                .try_extract_tensor::<f32>()
                .map_err(oe)?
                .0
                .iter()
                .map(|&d| d as usize)
                .collect();
            (logits, present, pdims)
        };
        debug_assert_eq!(embed_dim, 512);

        let mut seq: Vec<i64> = vec![BOS];
        let mut toks: Vec<i64> = Vec::new();

        for step in 0..MAX_NEW_TOKENS {
            let pos: i64 = vis_seq as i64 + 1 + step as i64;
            if REPETITION_PENALTY != 1.0 {
                let mut seen: HashSet<i64> = HashSet::new();
                for &tid in &seq {
                    if seen.insert(tid) {
                        let s = logits[tid as usize];
                        logits[tid as usize] = if s < 0.0 {
                            s * REPETITION_PENALTY
                        } else {
                            s / REPETITION_PENALTY
                        };
                    }
                }
            }
            let last = toks.last().copied().unwrap_or(0);
            let cap = if last >= 4
                && self
                    .vocab
                    .content
                    .get(last as usize)
                    .copied()
                    .unwrap_or(false)
            {
                MAX_CONTENT_RUN
            } else if last > 3 {
                MAX_SYMBOL_RUN
            } else {
                0
            };
            if cap > 0 {
                let mut run = 0usize;
                for &t in toks.iter().rev() {
                    if t == last {
                        run += 1;
                    } else {
                        break;
                    }
                }
                if run >= cap {
                    logits[last as usize] = f64::NEG_INFINITY;
                }
            }
            let mut nxt = 0usize;
            let mut best = f64::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best {
                    best = v;
                    nxt = i;
                }
            }
            let nxt = nxt as i64;
            if nxt == EOS {
                break;
            }
            toks.push(nxt);
            seq.push(nxt);
            if toks.len() >= MAX_NEW_TOKENS {
                break;
            }
            // decoder step with the KV cache from the previous pass
            let ids_t = Tensor::from_array((vec![1usize, 1usize], vec![nxt])).map_err(oe)?;
            let pos_t = Tensor::from_array((vec![1usize, 1usize], vec![pos])).map_err(oe)?;
            let mut it = present.into_iter();
            let mut next_out = {
                let pk0 = it.next().unwrap();
                let pk1 = it.next().unwrap();
                let pk2 = it.next().unwrap();
                let pk3 = it.next().unwrap();
                let pk4 = it.next().unwrap();
                let pk5 = it.next().unwrap();
                let pv0 = it.next().unwrap();
                let pv1 = it.next().unwrap();
                let pv2 = it.next().unwrap();
                let pv3 = it.next().unwrap();
                let pv4 = it.next().unwrap();
                let pv5 = it.next().unwrap();
                let mk = |data: Vec<f32>| -> Result<ort::value::Tensor<f32>> {
                    Tensor::from_array((pdims.clone(), data)).map_err(oe)
                };
                let inputs = ort::inputs![
                    "input_ids" => ids_t, "position_ids" => pos_t,
                    "past_k0" => mk(pk0)?, "past_k1" => mk(pk1)?, "past_k2" => mk(pk2)?,
                    "past_k3" => mk(pk3)?, "past_k4" => mk(pk4)?, "past_k5" => mk(pk5)?,
                    "past_v0" => mk(pv0)?, "past_v1" => mk(pv1)?, "past_v2" => mk(pv2)?,
                    "past_v3" => mk(pv3)?, "past_v4" => mk(pv4)?, "past_v5" => mk(pv5)?,
                ];
                let out = self.stp.run(inputs).map_err(oe)?;
                let (sh, data) = out[0].try_extract_tensor::<f32>().map_err(oe)?;
                let v = sh[2] as usize;
                let logits: Vec<f64> = data[..v].iter().map(|&x| x as f64).collect();
                let mut present = Vec::with_capacity(2 * NL);
                for k in 1..(1 + 2 * NL) {
                    present.push(out[k].try_extract_tensor::<f32>().map_err(oe)?.1.to_vec());
                }
                pdims = out[1]
                    .try_extract_tensor::<f32>()
                    .map_err(oe)?
                    .0
                    .iter()
                    .map(|&d| d as usize)
                    .collect();
                (logits, present)
            };
            logits = next_out.0;
            present = std::mem::take(&mut next_out.1);
        }
        Ok(self.vocab.decode(&toks))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_char_classes() {
        assert!(is_content_char('あ'));
        assert!(is_content_char('A'));
        assert!(is_content_char('7'));
        assert!(!is_content_char('ー'));
        assert!(!is_content_char('!'));
        assert!(!is_content_char('。'));
    }
}
