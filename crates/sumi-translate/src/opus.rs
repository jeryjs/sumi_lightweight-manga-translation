//! Local Chinese -> English translator: Helsinki-NLP Opus-MT zh-en (Marian, int8 ONNX export
//! by Xenova). All lines of a page are batched; greedy decoding with the merged decoder's
//! KV cache.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, TensorRef};
use tokenizers::{EncodeOptions, Tokenizer};
use unicode_normalization::UnicodeNormalization;

use sumi_runtime::runtime::{self, Device, DevicePref, Stage, oe};

const PAD: i64 = 65000;
const EOS: i64 = 0;
const UNK: i64 = 1;
const HEADS: usize = 8;
const DH: usize = 64;
const MAX_SRC: usize = 256;
const MAX_NEW: usize = 160;

pub fn model_dir(models: &Path) -> PathBuf {
    models.join("opus-zh-en")
}

type Kv = (Vec<usize>, Vec<f32>);

pub struct OpusTranslator {
    enc: Session,
    dec: Session,
    pub device: Device,
    tok: Tokenizer,
    pieces: Vec<String>,
    layers: usize,
    in_names: Vec<String>,
}

impl OpusTranslator {
    /// Load from `<models>/opus-zh-en`.
    pub fn new(models: &Path, pref: DevicePref) -> Result<Self> {
        let d = model_dir(models);
        let tj = d.join("tokenizer.json");
        anyhow::ensure!(
            tj.is_file(),
            "Chinese translator missing ({}); run: sumi download-models zh-translate",
            d.display()
        );
        let mut raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tj)?)?;
        // the Precompiled (NFKC-style) normalizer needs a tokenizers feature that conflicts with
        // other deps; drop it here and NFKC-normalise the input in encode() instead
        raw["normalizer"] = serde_json::Value::Null;
        let tok = tokenizers::from_str(&raw.to_string())
            .map_err(oe)
            .context("loading opus tokenizer.json")?;
        let pieces: Vec<String> = raw["model"]["vocab"]
            .as_array()
            .context("tokenizer.json has no vocab")?
            .iter()
            .map(|e| e[0].as_str().unwrap_or("").to_string())
            .collect();
        let onnx = d.join("onnx");
        let enc = runtime::make_session(
            onnx.join("encoder_model_quantized.onnx"),
            Stage::Translate,
            pref,
            4,
        )?;
        let dec = runtime::make_session(
            onnx.join("decoder_model_merged_quantized.onnx"),
            Stage::Translate,
            pref,
            4,
        )?;
        let layers = dec
            .session
            .inputs()
            .iter()
            .filter(|i| i.name().ends_with(".decoder.key"))
            .count();
        let in_names = (0..layers)
            .flat_map(|l| {
                [
                    "decoder.key",
                    "decoder.value",
                    "encoder.key",
                    "encoder.value",
                ]
                .map(|k| format!("past_key_values.{l}.{k}"))
            })
            .collect();
        Ok(Self {
            device: enc.device,
            enc: enc.session,
            dec: dec.session,
            tok,
            pieces,
            layers,
            in_names,
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<i64>> {
        let encs = self
            .tok
            .encode(
                text.nfkc().collect::<String>().as_str(),
                &EncodeOptions::default(),
            )
            .wait()
            .map_err(oe)?;
        let mut ids: Vec<i64> = encs
            .first()
            .map(|e| e.ids().iter().map(|&v| v as i64).collect())
            .unwrap_or_default();
        if ids.last() != Some(&EOS) {
            ids.push(EOS);
        }
        if ids.len() > MAX_SRC {
            ids.truncate(MAX_SRC - 1);
            ids.push(EOS);
        }
        Ok(ids)
    }

    fn detok(&self, ids: &[i64]) -> String {
        let s: String = ids
            .iter()
            .filter(|&&i| i != EOS && i != PAD && i != UNK)
            .filter_map(|&i| self.pieces.get(i as usize))
            .map(String::as_str)
            .collect();
        s.replace('\u{2581}', " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Translate the lines of a page (empty lines stay empty).
    pub fn translate_page(&mut self, lines: &[String]) -> Result<Vec<String>> {
        let mut out = vec![String::new(); lines.len()];
        let keep: Vec<usize> = (0..lines.len())
            .filter(|&i| !lines[i].trim().is_empty())
            .collect();
        if keep.is_empty() {
            return Ok(out);
        }
        let srcs: Vec<Vec<i64>> = keep
            .iter()
            .map(|&i| self.encode(lines[i].trim()))
            .collect::<Result<_>>()?;
        let b = srcs.len();
        let l = srcs.iter().map(Vec::len).max().unwrap_or(1);
        let (mut ids, mut mask) = (Vec::with_capacity(b * l), Vec::with_capacity(b * l));
        for s in &srcs {
            ids.extend_from_slice(s);
            ids.extend(std::iter::repeat_n(PAD, l - s.len()));
            mask.extend(std::iter::repeat_n(1i64, s.len()));
            mask.extend(std::iter::repeat_n(0i64, l - s.len()));
        }
        let hidden: Kv = {
            let ids_t = Tensor::from_array((vec![b, l], ids)).map_err(oe)?;
            let mask_t = Tensor::from_array((vec![b, l], mask.clone())).map_err(oe)?;
            let o = self
                .enc
                .run(ort::inputs!["input_ids" => ids_t, "attention_mask" => mask_t])
                .map_err(oe)?;
            let (sh, d) = o[0].try_extract_tensor::<f32>().map_err(oe)?;
            (sh.iter().map(|&x| x as usize).collect(), d.to_vec())
        };

        let empty = || (vec![b, HEADS, 0, DH], Vec::new());
        let mut dec_kv: Vec<Kv> = (0..2 * self.layers).map(|_| empty()).collect();
        let mut enc_kv: Vec<Kv> = (0..2 * self.layers).map(|_| empty()).collect();
        let mut toks = vec![PAD; b];
        let mut generated: Vec<Vec<i64>> = vec![Vec::new(); b];
        let mut done = vec![false; b];
        for step in 0..MAX_NEW {
            let (next, new_dec, new_enc) = {
                let tok_t = Tensor::from_array((vec![b, 1usize], toks.clone())).map_err(oe)?;
                let cache_t = Tensor::from_array((vec![1usize], vec![step > 0])).map_err(oe)?;
                let mask_t =
                    TensorRef::from_array_view((vec![b, l], mask.as_slice())).map_err(oe)?;
                let hid_t = TensorRef::from_array_view((hidden.0.as_slice(), hidden.1.as_slice()))
                    .map_err(oe)?;
                let mut inputs: Vec<(&str, SessionInputValue<'_>)> = vec![
                    ("input_ids", tok_t.into()),
                    ("encoder_attention_mask", mask_t.into()),
                    ("encoder_hidden_states", hid_t.into()),
                    ("use_cache_branch", cache_t.into()),
                ];
                for lyr in 0..self.layers {
                    for (k, kv) in [
                        &dec_kv[2 * lyr],
                        &dec_kv[2 * lyr + 1],
                        &enc_kv[2 * lyr],
                        &enc_kv[2 * lyr + 1],
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let tr = TensorRef::from_array_view((kv.0.as_slice(), kv.1.as_slice()))
                            .map_err(oe)?;
                        inputs.push((self.in_names[4 * lyr + k].as_str(), tr.into()));
                    }
                }
                let o = self.dec.run(inputs).map_err(oe)?;
                let (lsh, logits) = o[0].try_extract_tensor::<f32>().map_err(oe)?;
                let (t, v) = (lsh[1] as usize, lsh[2] as usize);
                let mut next = Vec::with_capacity(b);
                for r in 0..b {
                    if done[r] {
                        next.push(PAD);
                        continue;
                    }
                    let row = &logits[(r * t + t - 1) * v..(r * t + t) * v];
                    let mut best = (EOS, f32::MIN);
                    for (i, &x) in row.iter().enumerate() {
                        if i as i64 != PAD && x > best.1 {
                            best = (i as i64, x);
                        }
                    }
                    next.push(best.0);
                }
                let grab = |idx: usize| -> Result<Kv> {
                    let (sh, d) = o[idx].try_extract_tensor::<f32>().map_err(oe)?;
                    Ok((sh.iter().map(|&x| x as usize).collect(), d.to_vec()))
                };
                let mut nd = Vec::with_capacity(2 * self.layers);
                let mut ne = Vec::new();
                for lyr in 0..self.layers {
                    nd.push(grab(1 + 4 * lyr)?);
                    nd.push(grab(2 + 4 * lyr)?);
                    if step == 0 {
                        ne.push(grab(3 + 4 * lyr)?);
                        ne.push(grab(4 + 4 * lyr)?);
                    }
                }
                (next, nd, ne)
            };
            dec_kv = new_dec;
            if step == 0 {
                enc_kv = new_enc;
            }
            for r in 0..b {
                if done[r] {
                    continue;
                }
                if next[r] == EOS {
                    done[r] = true;
                } else {
                    generated[r].push(next[r]);
                }
            }
            toks = next
                .iter()
                .zip(&done)
                .map(|(&n, &d)| if d { PAD } else { n })
                .collect();
            if done.iter().all(|&d| d) {
                break;
            }
        }
        for (k, &i) in keep.iter().enumerate() {
            out[i] = self.detok(&generated[k]);
        }
        Ok(out)
    }
}
