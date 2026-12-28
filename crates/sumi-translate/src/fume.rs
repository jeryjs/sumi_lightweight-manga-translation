//! Local JP->EN translator: fumetotranslate-manga-ja-translator (int8 encoder/decoder ONNX).
//!
//! The model translates a whole page as context: source lines are concatenated into 256-token
//! windows (BOS + line + SEP ... + EOS) carrying a segment id per line and a relative-position
//! matrix per target line; each line is decoded with beam search (beam 4) and a 4-layer
//! decoder with a self-KV cache. The decoder emits logits for all 16000 vocab tokens; the
//! winning hypothesis is detokenised with the model's SentencePiece decoder.
//!
//! Adapted from the model's shipped `run.py` reference implementation.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ort::session::Session;
use ort::session::SessionInputValue;
use ort::value::{Tensor, TensorRef};
use tokenizers::{EncodeOptions, Tokenizer};

use crate::spm::SpmDecoder;
use sumi_runtime::runtime::{self, Device, DevicePref, Stage, oe};

struct EncOut {
    mem_bias: Vec<f32>,
    mem_dims: Vec<usize>,
    cross: Vec<(Vec<usize>, Vec<f32>)>, // k0,v0,k1,v1,...
}

pub struct FumeTranslator {
    enc: Session,
    dec: Session,
    pub device: Device,
    tok: Tokenizer,
    spm: SpmDecoder,
    dec_layers: usize,
    dec_heads: usize,
    dh: usize,
    sep_id: i64,
    bos_id: i64,
    eos_id: i64,
    bos_src: i64,
    eos_src: i64,
    rel_max: i64,
    max_body: usize,
    budget: usize,
    beam: usize,
    max_len: usize,
    cross_names: Vec<String>,
    self_names: Vec<String>,
}

fn model_dir(models: &Path) -> PathBuf {
    let base = models.join("fume-translate");
    if base.join("int8").exists() {
        base.join("int8")
    } else {
        base
    }
}

/// Windows of consecutive lines that fit the encoder token budget (page mode).
/// Each window is `(lo, hi, tlo, thi)`: the encoder context `[lo, hi)` and the target
/// lines `[tlo, thi)` translated against it.
pub fn windows(lens: &[usize], budget: usize) -> Vec<(usize, usize, usize, usize)> {
    let n = lens.len();
    if n == 0 {
        return Vec::new();
    }
    let cost: Vec<usize> = lens.iter().map(|&x| x + 1).collect();
    if cost.iter().sum::<usize>() < budget {
        return vec![(0, n, 0, n)];
    }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let mut j = i;
        let mut c = 0usize;
        while j < n && (j == i || c + cost[j] <= budget / 2) {
            c += cost[j];
            j += 1;
        }
        let mut lo = i;
        let mut hi = j;
        let mut tot = c + 1;
        let mut grew = true;
        while grew {
            grew = false;
            if hi < n && tot + cost[hi] <= budget {
                tot += cost[hi];
                hi += 1;
                grew = true;
            }
            if lo > 0 && tot + cost[lo - 1] <= budget {
                tot += cost[lo - 1];
                lo -= 1;
                grew = true;
            }
        }
        out.push((lo, hi, i, j));
        i = j;
    }
    out
}

impl FumeTranslator {
    /// Load from `<models>/fume-translate` (its `int8/` subfolder when present).
    pub fn new(models: &Path, pref: DevicePref) -> Result<Self> {
        let d = model_dir(models);
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(d.join("meta.json"))
                .with_context(|| format!("reading {}", d.join("meta.json").display()))?,
        )?;
        let cfg = &meta["config"];
        let dec_layers = cfg["dec_layers"].as_u64().unwrap_or(4) as usize;
        let dec_heads = cfg["dec_heads"].as_u64().unwrap_or(12) as usize;
        let dec_dim = cfg["dec_dim"].as_u64().unwrap_or(768) as usize;
        let dh = dec_dim / dec_heads.max(1);
        let sep_id = cfg["sep_id"].as_i64().unwrap_or(4);
        let bos_id = cfg["bos_id"].as_i64().unwrap_or(1);
        let eos_id = cfg["eos_id"].as_i64().unwrap_or(2);
        let rel_max = cfg["rel_max"].as_i64().unwrap_or(5);
        let max_src = meta["max_src"].as_u64().unwrap_or(128) as usize;
        let budget = meta["page"]["window_tokens"].as_u64().unwrap_or(256) as usize;
        let beam = meta["decoding"]["beam"].as_u64().unwrap_or(4) as usize;
        let max_len = meta["decoding"]["max_len"].as_u64().unwrap_or(128) as usize;

        let tok = tokenizers::from_file(d.join("tokenizer").join("tokenizer.json"))
            .map_err(oe)
            .context("loading fume tokenizer.json")?;
        let spm = SpmDecoder::load(d.join("tokenizer").join("decoder-spm.model"))?;
        let enc = runtime::make_session(d.join("encoder.int8.onnx"), Stage::Translate, pref, 4)?;
        let dec = runtime::make_session(d.join("decoder.int8.onnx"), Stage::Translate, pref, 4)?;

        let mut me = Self {
            device: enc.device,
            enc: enc.session,
            dec: dec.session,
            tok,
            spm,
            dec_layers,
            dec_heads,
            dh,
            sep_id,
            bos_id,
            eos_id,
            bos_src: 1,
            eos_src: 2,
            rel_max,
            max_body: max_src.saturating_sub(2),
            budget,
            beam,
            max_len,
            cross_names: Vec::new(),
            self_names: Vec::new(),
        };
        me.cross_names = (0..dec_layers)
            .flat_map(|i| [format!("cross_k{i}"), format!("cross_v{i}")])
            .collect();
        me.self_names = (0..dec_layers)
            .flat_map(|i| [format!("self_k{i}"), format!("self_v{i}")])
            .collect();

        let probe = me.encode_text("あ", true)?;
        if let (Some(&first), Some(&last)) = (probe.first(), probe.last()) {
            me.bos_src = first;
            me.eos_src = last;
        }
        Ok(me)
    }

    fn encode_text(&self, text: &str, add_special: bool) -> Result<Vec<i64>> {
        let opts = if add_special {
            EncodeOptions::default()
        } else {
            EncodeOptions::no_specials()
        };
        let encs = self.tok.encode(text, &opts).wait().map_err(oe)?;
        Ok(encs
            .first()
            .map(|e| e.ids().iter().map(|&v| v as i64).collect())
            .unwrap_or_default())
    }

    /// [`Self::translate_page`] with the previous page's source lines as encoder context
    /// (P1g/D19: +7.4pp on the check set). Context lines are taken nearest-first while the
    /// current page plus context fit one window; they are encoded but never decoded. When no
    /// context fits, this is exactly `translate_page`.
    pub fn translate_page_ctx(
        &mut self,
        lines: &[String],
        context: &[String],
    ) -> Result<Vec<String>> {
        let keep: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.trim().is_empty())
            .map(|(i, _)| i)
            .collect();
        if keep.is_empty() || context.is_empty() {
            return self.translate_page(lines);
        }
        let mut cur: Vec<Vec<i64>> = Vec::with_capacity(keep.len());
        for &i in &keep {
            let mut ids = self.encode_text(&lines[i], false)?;
            ids.truncate(self.max_body);
            cur.push(ids);
        }
        let cost_cur = 1 + cur.iter().map(|b| b.len() + 1).sum::<usize>();
        if cost_cur > self.budget {
            return self.translate_page(lines);
        }
        let mut room = self.budget - cost_cur;
        let mut ctx: Vec<Vec<i64>> = Vec::new();
        for s in context.iter().rev().filter(|s| !s.trim().is_empty()) {
            let mut ids = self.encode_text(s, false)?;
            ids.truncate(self.max_body);
            if ids.is_empty() || ids.len() + 1 > room {
                break;
            }
            room -= ids.len() + 1;
            ctx.push(ids);
        }
        if ctx.is_empty() {
            return self.translate_page(lines);
        }
        ctx.reverse();
        let base = ctx.len();
        let body: Vec<Vec<i64>> = ctx.into_iter().chain(cur).collect();
        let hi = body.len();
        let mut src: Vec<i64> = vec![self.bos_src];
        let mut seg: Vec<i64> = vec![0];
        for (j, b) in body.iter().enumerate() {
            src.extend_from_slice(b);
            src.push(if j < hi - 1 {
                self.sep_id
            } else {
                self.eos_src
            });
            seg.extend(std::iter::repeat_n(j as i64, b.len() + 1));
        }
        if let Some(last) = seg.last_mut() {
            *last = (hi - 1) as i64;
        }
        let seq_len = src.len();
        let ids_t = Tensor::from_array((vec![1usize, seq_len], src)).map_err(oe)?;
        let mask_t =
            Tensor::from_array((vec![1usize, seq_len], vec![1i64; seq_len])).map_err(oe)?;
        let enc = {
            let enc_out = self
                .enc
                .run(ort::inputs!["input_ids" => ids_t, "attention_mask" => mask_t])
                .map_err(oe)?;
            let (mem_shape, mem_slice) = enc_out[0].try_extract_tensor::<f32>().map_err(oe)?;
            let mut cross = Vec::with_capacity(2 * self.dec_layers);
            for k in 1..(1 + 2 * self.dec_layers) {
                let (sh, data) = enc_out[k].try_extract_tensor::<f32>().map_err(oe)?;
                cross.push((
                    sh.iter().map(|&d| d as usize).collect::<Vec<usize>>(),
                    data.to_vec(),
                ));
            }
            EncOut {
                mem_bias: mem_slice.to_vec(),
                mem_dims: mem_shape.iter().map(|&d| d as usize).collect(),
                cross,
            }
        };
        let rels: Vec<Vec<i64>> = (base..hi)
            .map(|t| {
                seg.iter()
                    .map(|&s| (s - t as i64).clamp(-self.rel_max, self.rel_max) + self.rel_max)
                    .collect()
            })
            .collect();
        let hyps = self.beam(&enc, &rels)?;
        let mut out = vec![String::new(); lines.len()];
        for (k, hyp) in hyps.iter().enumerate() {
            out[keep[k]] = self.spm.decode(hyp);
        }
        Ok(out)
    }

    /// Translate all lines of a page in reading order (page context), returning English lines.
    pub fn translate_page(&mut self, lines: &[String]) -> Result<Vec<String>> {
        let mut out = vec![String::new(); lines.len()];
        let keep: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.trim().is_empty())
            .map(|(i, _)| i)
            .collect();
        if keep.is_empty() {
            return Ok(out);
        }
        let mut body: Vec<Vec<i64>> = Vec::with_capacity(keep.len());
        for &i in &keep {
            let mut ids = self.encode_text(&lines[i], false)?;
            ids.truncate(self.max_body);
            body.push(ids);
        }
        let lens: Vec<usize> = body.iter().map(Vec::len).collect();
        for (lo, hi, tlo, thi) in windows(&lens, self.budget) {
            // build source window: BOS, line tokens + SEP/EOS, with segment ids
            let mut src: Vec<i64> = vec![self.bos_src];
            let mut seg: Vec<i64> = vec![0];
            for (j, b) in body.iter().enumerate().take(hi).skip(lo) {
                src.extend_from_slice(b);
                src.push(if j < hi - 1 {
                    self.sep_id
                } else {
                    self.eos_src
                });
                seg.extend(std::iter::repeat_n((j - lo) as i64, b.len() + 1));
            }
            if let Some(last) = seg.last_mut() {
                *last = (hi - 1 - lo) as i64;
            }
            let seq_len = src.len();
            let ids_t = Tensor::from_array((vec![1usize, seq_len], src)).map_err(oe)?;
            let mask_t =
                Tensor::from_array((vec![1usize, seq_len], vec![1i64; seq_len])).map_err(oe)?;
            let enc = {
                let enc_out = self
                    .enc
                    .run(ort::inputs!["input_ids" => ids_t, "attention_mask" => mask_t])
                    .map_err(oe)?;
                let (mem_shape, mem_slice) = enc_out[0].try_extract_tensor::<f32>().map_err(oe)?;
                let mem_bias: Vec<f32> = mem_slice.to_vec();
                let mem_dims: Vec<usize> = mem_shape.iter().map(|&d| d as usize).collect();
                let mut cross = Vec::with_capacity(2 * self.dec_layers);
                for k in 1..(1 + 2 * self.dec_layers) {
                    let (sh, data) = enc_out[k].try_extract_tensor::<f32>().map_err(oe)?;
                    cross.push((
                        sh.iter().map(|&d| d as usize).collect::<Vec<usize>>(),
                        data.to_vec(),
                    ));
                }
                EncOut {
                    mem_bias,
                    mem_dims,
                    cross,
                }
            };
            let mut rels: Vec<Vec<i64>> = Vec::with_capacity(thi - tlo);
            for t in tlo..thi {
                let shift = (t - lo) as i64;
                rels.push(
                    seg.iter()
                        .map(|&s| (s - shift).clamp(-self.rel_max, self.rel_max) + self.rel_max)
                        .collect(),
                );
            }
            let hyps = self.beam(&enc, &rels)?;
            for (k, hyp) in hyps.iter().enumerate() {
                out[keep[tlo + k]] = self.spm.decode(hyp);
            }
        }
        Ok(out)
    }

    fn beam(&mut self, enc: &EncOut, rels: &[Vec<i64>]) -> Result<Vec<Vec<i64>>> {
        let n = rels.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let k = self.beam;
        let max_len = self.max_len;
        let alpha = 1.0f64;
        let eos = self.eos_id;
        let layers = self.dec_layers;
        let heads = self.dec_heads;
        let dh = self.dh;
        let tlen = rels[0].len();

        let mut seqs: Vec<Vec<Vec<i64>>> = vec![vec![Vec::new()]; n];
        let mut scores: Vec<Vec<f64>> = vec![vec![0.0]; n];
        let mut finished: Vec<Vec<(f64, Vec<i64>)>> = vec![Vec::new(); n];
        let mut alive: Vec<usize> = (0..n).collect();
        let mut past: Vec<Vec<f32>> = vec![Vec::new(); 2 * layers];
        let mut past_t: usize = 0;
        let mut toks: Vec<i64> = vec![self.bos_id; n];
        let mut rel_rows: Vec<i64> = Vec::with_capacity(n * tlen);
        for r in rels {
            rel_rows.extend_from_slice(r);
        }

        for t in 0..max_len {
            let rows = toks.len();
            let token_t = Tensor::from_array((vec![rows, 1usize], toks.clone())).map_err(oe)?;
            let pos_t = Tensor::from_array((vec![1usize], vec![t as i64])).map_err(oe)?;
            let rel_t = Tensor::from_array((vec![rows, tlen], rel_rows.clone())).map_err(oe)?;

            let mut inputs: Vec<(&str, SessionInputValue<'_>)> =
                Vec::with_capacity(4 + 2 * 2 * layers + 2 * layers);
            inputs.push(("token", token_t.into()));
            inputs.push(("pos", pos_t.into()));
            inputs.push(("rel", rel_t.into()));
            let bias_t =
                TensorRef::from_array_view((enc.mem_dims.as_slice(), enc.mem_bias.as_slice()))
                    .map_err(oe)?;
            inputs.push(("mem_bias", bias_t.into()));
            for j in 0..2 * layers {
                let (dims, data) = &enc.cross[j];
                let tr =
                    TensorRef::from_array_view((dims.as_slice(), data.as_slice())).map_err(oe)?;
                inputs.push((self.cross_names[j].as_str(), tr.into()));
            }
            for j in 0..2 * layers {
                let tr =
                    TensorRef::from_array_view((vec![rows, heads, past_t, dh], past[j].as_slice()))
                        .map_err(oe)?;
                inputs.push((self.self_names[j].as_str(), tr.into()));
            }

            let out = self.dec.run(inputs).map_err(oe)?;
            let (lshape, logits) = out[0].try_extract_tensor::<f32>().map_err(oe)?;
            let vocab = lshape[1] as usize;

            let mut gather: Vec<usize> = Vec::new();
            let mut new_alive: Vec<usize> = Vec::new();
            let mut new_toks: Vec<i64> = Vec::new();
            let mut new_rel: Vec<i64> = Vec::new();
            let mut off = 0usize;
            let t_pen = ((t + 1) as f64).powf(alpha);
            for &li in &alive {
                let nb = seqs[li].len();
                let mut cand: Vec<(f64, u32)> = Vec::with_capacity(nb * vocab);
                for bb in 0..nb {
                    let row = &logits[(off + bb) * vocab..(off + bb + 1) * vocab];
                    let maxv = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                    let mut sum = 0.0f64;
                    for &v in row {
                        sum += ((v - maxv) as f64).exp();
                    }
                    let lse = sum.ln();
                    let sbase = scores[li][bb];
                    for (v, &x) in row.iter().enumerate() {
                        let lp = (x - maxv) as f64 - lse;
                        cand.push((sbase + lp, (bb * vocab + v) as u32));
                    }
                }
                let k2 = (2 * k).min(cand.len());
                if k2 < cand.len() {
                    cand.select_nth_unstable_by(k2 - 1, |a, b| b.0.total_cmp(&a.0));
                }
                cand[..k2].sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

                let mut ns: Vec<Vec<i64>> = Vec::with_capacity(k);
                let mut nsc: Vec<f64> = Vec::with_capacity(k);
                let mut src: Vec<usize> = Vec::with_capacity(k);
                for &(sc, ci) in &cand[..k2] {
                    let ci = ci as usize;
                    let bb = ci / vocab;
                    let tk = (ci % vocab) as i64;
                    if tk == eos {
                        let len_pen = ((seqs[li][bb].len() + 1).max(1) as f64).powf(alpha);
                        finished[li].push((sc / len_pen, seqs[li][bb].clone()));
                    } else {
                        let mut s = seqs[li][bb].clone();
                        s.push(tk);
                        ns.push(s);
                        nsc.push(sc);
                        src.push(off + bb);
                    }
                    if ns.len() == k {
                        break;
                    }
                }
                let max_fin = finished[li]
                    .iter()
                    .map(|f| f.0)
                    .fold(f64::NEG_INFINITY, f64::max);
                let max_nsc = nsc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let done = ns.is_empty() || (finished[li].len() >= k && max_fin >= max_nsc / t_pen);
                seqs[li] = ns;
                scores[li] = nsc;
                if !done {
                    new_alive.push(li);
                    gather.extend(src.iter().copied());
                    for s in &seqs[li] {
                        if let Some(&last) = s.last() {
                            new_toks.push(last);
                        }
                    }
                    for _ in 0..seqs[li].len() {
                        new_rel.extend_from_slice(&rels[li]);
                    }
                }
                off += nb;
            }
            alive = new_alive;
            if alive.is_empty() {
                break;
            }
            let t1 = past_t + 1;
            let stride = heads * t1 * dh;
            let mut new_past: Vec<Vec<f32>> = Vec::with_capacity(2 * layers);
            for j in 0..2 * layers {
                let (_, data) = out[1 + j].try_extract_tensor::<f32>().map_err(oe)?;
                let mut v = Vec::with_capacity(gather.len() * stride);
                for &g in &gather {
                    v.extend_from_slice(&data[g * stride..(g + 1) * stride]);
                }
                new_past.push(v);
            }
            past = new_past;
            past_t = t1;
            toks = new_toks;
            rel_rows = new_rel;
        }

        let mut res = Vec::with_capacity(n);
        for li in 0..n {
            if finished[li].is_empty() {
                let best_idx = scores[li]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let seq = seqs[li].get(best_idx).cloned().unwrap_or_default();
                res.push(seq);
            } else {
                let best = finished[li]
                    .iter()
                    .max_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap();
                res.push(best.1.clone());
            }
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::windows;

    #[test]
    fn windows_match_reference() {
        // fits in one window
        assert_eq!(windows(&[10, 20], 256), vec![(0, 2, 0, 2)]);
        // many lines: every line is a target exactly once, windows cover the page
        let lens = vec![60usize; 8];
        let w = windows(&lens, 256);
        let mut covered = Vec::new();
        for &(lo, hi, tlo, thi) in &w {
            assert!(lo <= tlo && thi <= hi);
            covered.extend(tlo..thi);
            let cost: usize = 1 + (lo..hi).map(|j| lens[j] + 1).sum::<usize>();
            assert!(cost <= 256, "window too big: {cost}");
        }
        assert_eq!(covered, (0..8).collect::<Vec<_>>());
    }
}
