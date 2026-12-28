//! Minimal SentencePiece model decoder for the Fume translator's `decoder-spm.model`.
//!
//! Only what decoding needs is parsed from the protobuf: the piece list (piece text, type),
//! the unknown surface, and the two normalizer flags that affect detokenisation
//! (`add_dummy_prefix`, `remove_extra_whitespaces`). The algorithm mirrors
//! `SentencePieceProcessor::Decode` (sentencepiece_processor.cc):
//!   * control / unused pieces are invisible
//!   * the first space symbol is swallowed at the beginning of the sequence (BOS ws) while
//!     the output is still empty
//!   * `<unk>` emits the unknown surface (" ⁇ ")
//!   * consecutive byte pieces are decoded as UTF-8, structurally invalid bytes become U+FFFD

use std::path::Path;

use anyhow::{Context, Result, bail};

const KIND_NORMAL: u8 = 1;
const KIND_UNKNOWN: u8 = 2;
const KIND_CONTROL: u8 = 3;
const KIND_USER_DEFINED: u8 = 4;
const KIND_UNUSED: u8 = 5;
const KIND_BYTE: u8 = 6;

const SPACE_SYMBOL: char = '▁';

pub struct SpmDecoder {
    pieces: Vec<String>,
    kinds: Vec<u8>,
    byte_of: Vec<Option<u8>>,
    unk_id: usize,
    unk_surface: String,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
}

enum Wire<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    F32,
    F64,
}

fn read_varint(mut b: &[u8]) -> Result<(u64, &[u8])> {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        let Some((&c, rest)) = b.split_first() else {
            bail!("truncated varint");
        };
        v |= ((c & 0x7f) as u64) << shift;
        b = rest;
        if c & 0x80 == 0 {
            return Ok((v, b));
        }
        shift += 7;
        if shift >= 64 {
            bail!("varint too long");
        }
    }
}

fn parse_fields(mut b: &[u8]) -> Result<Vec<(u32, Wire<'_>)>> {
    let mut out = Vec::new();
    while !b.is_empty() {
        let (key, rest) = read_varint(b)?;
        b = rest;
        let field = (key >> 3) as u32;
        let wire = match key & 7 {
            0 => {
                let (v, rest) = read_varint(b)?;
                b = rest;
                Wire::Varint(v)
            }
            1 => {
                if b.len() < 8 {
                    bail!("truncated fixed64");
                }
                b = &b[8..];
                Wire::F64
            }
            2 => {
                let (len, rest) = read_varint(b)?;
                let len = len as usize;
                if rest.len() < len {
                    bail!("truncated length-delimited field");
                }
                let bytes = &rest[..len];
                b = &rest[len..];
                Wire::Bytes(bytes)
            }
            5 => {
                if b.len() < 4 {
                    bail!("truncated fixed32");
                }
                b = &b[4..];
                Wire::F32
            }
            other => bail!("unsupported protobuf wire type {other}"),
        };
        out.push((field, wire));
    }
    Ok(out)
}

fn as_str(b: &[u8]) -> Result<&str> {
    std::str::from_utf8(b).context("non-UTF-8 string in sentencepiece model")
}

impl SpmDecoder {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let data = std::fs::read(path.as_ref())
            .with_context(|| format!("reading {}", path.as_ref().display()))?;
        let fields = parse_fields(&data)?;

        let mut pieces: Vec<String> = Vec::new();
        let mut kinds: Vec<u8> = Vec::new();
        let mut unk_surface = " ⁇ ".to_string();
        let mut add_dummy_prefix = true;
        let mut remove_extra_whitespaces = true;

        for (field, wire) in &fields {
            match (field, wire) {
                (1, Wire::Bytes(msg)) => {
                    let mut piece = String::new();
                    let mut kind = KIND_NORMAL;
                    for (f, w) in parse_fields(msg)? {
                        match (f, w) {
                            (1, Wire::Bytes(s)) => piece = as_str(s)?.to_string(),
                            (3, Wire::Varint(t)) => kind = t as u8,
                            _ => {}
                        }
                    }
                    pieces.push(piece);
                    kinds.push(kind);
                }
                (2, Wire::Bytes(msg)) => {
                    // TrainerSpec: field 44 = unk_surface (default " ⁇ ")
                    for (f, w) in parse_fields(msg)? {
                        if let (44, Wire::Bytes(s)) = (f, w) {
                            unk_surface = as_str(s)?.to_string();
                        }
                    }
                }
                (3, Wire::Bytes(msg)) => {
                    // NormalizerSpec: 3 add_dummy_prefix, 4 remove_extra_whitespaces (both default true)
                    for (f, w) in parse_fields(msg)? {
                        if let Wire::Varint(v) = w {
                            match f {
                                3 => add_dummy_prefix = v != 0,
                                4 => remove_extra_whitespaces = v != 0,
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if pieces.is_empty() {
            bail!("sentencepiece model has no pieces");
        }

        let mut byte_of = Vec::with_capacity(pieces.len());
        for (p, &k) in pieces.iter().zip(&kinds) {
            let b = if k == KIND_BYTE {
                p.strip_prefix("<0x")
                    .and_then(|s| s.strip_suffix('>'))
                    .and_then(|h| u8::from_str_radix(h, 16).ok())
            } else {
                None
            };
            byte_of.push(b);
        }
        let unk_id = kinds.iter().position(|&k| k == KIND_UNKNOWN).unwrap_or(0);

        Ok(Self {
            pieces,
            kinds,
            byte_of,
            unk_id,
            unk_surface,
            add_dummy_prefix,
            remove_extra_whitespaces,
        })
    }

    pub fn piece(&self, id: usize) -> Option<&str> {
        self.pieces.get(id).map(String::as_str)
    }

    pub fn is_byte(&self, id: usize) -> bool {
        self.kinds.get(id).copied() == Some(KIND_BYTE)
    }

    /// Decode token ids to text (SentencePiece detokenisation).
    pub fn decode(&self, ids: &[i64]) -> String {
        let mut out = String::new();
        let mut is_bos_ws = true;
        let mut bos_ws_seen = false;
        let mut i = 0usize;
        while i < ids.len() {
            let id = ids[i];
            let valid = id >= 0 && (id as usize) < self.pieces.len();
            if valid && self.kinds[id as usize] == KIND_BYTE {
                let start = i;
                while i < ids.len()
                    && ids[i] >= 0
                    && (ids[i] as usize) < self.pieces.len()
                    && self.kinds[ids[i] as usize] == KIND_BYTE
                {
                    i += 1;
                }
                self.decode_byte_run(&ids[start..i], &mut out);
                continue;
            }
            if bos_ws_seen || !out.is_empty() {
                is_bos_ws = false;
            }
            if valid {
                let idx = id as usize;
                let kind = self.kinds[idx];
                if kind == KIND_CONTROL || kind == KIND_UNUSED {
                    bos_ws_seen = false;
                } else if kind == KIND_UNKNOWN || idx == self.unk_id && kind == KIND_UNKNOWN {
                    out.push_str(&self.unk_surface);
                    bos_ws_seen = false;
                } else {
                    let mut piece = self.pieces[idx].as_str();
                    let mut has_bos_ws = false;
                    if is_bos_ws && (self.add_dummy_prefix || self.remove_extra_whitespaces) {
                        if let Some(rest) = piece.strip_prefix(SPACE_SYMBOL) {
                            piece = rest;
                            has_bos_ws = true;
                        }
                        if self.remove_extra_whitespaces {
                            has_bos_ws = false;
                        }
                    }
                    if let Some(rest) = piece.strip_prefix(SPACE_SYMBOL) {
                        out.push(' ');
                        piece = rest;
                    }
                    if kind == KIND_USER_DEFINED || kind == KIND_NORMAL {
                        if piece.contains(SPACE_SYMBOL) {
                            out.push_str(&piece.replace(SPACE_SYMBOL, " "));
                        } else {
                            out.push_str(piece);
                        }
                    } else {
                        out.push_str(piece);
                    }
                    bos_ws_seen = has_bos_ws;
                }
            }
            i += 1;
        }
        out
    }

    fn decode_byte_run(&self, ids: &[i64], out: &mut String) {
        let mut bytes = Vec::with_capacity(ids.len());
        for &id in ids {
            if let Some(b) = self.byte_of.get(id as usize).copied().flatten() {
                bytes.push(b);
            }
        }
        let mut off = 0usize;
        while off < bytes.len() {
            match std::str::from_utf8(&bytes[off..]) {
                Ok(s) => {
                    out.push_str(s);
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        if let Ok(s) = std::str::from_utf8(&bytes[off..off + valid]) {
                            out.push_str(s);
                        }
                        off += valid;
                    } else {
                        out.push('\u{FFFD}');
                        off += 1;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_decoder() -> SpmDecoder {
        // tiny synthetic vocab:
        // 0 <pad> ctrl, 1 <s> ctrl, 2 </s> ctrl, 3 <unk>, 4..=6 byte 0xE6 0x9C 0xA5,
        // 7 "▁", 8 "▁She", 9 "▁have", 10 "▁t"
        let pieces = vec![
            "<pad>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
            "<unk>".to_string(),
            "<0xE6>".to_string(),
            "<0x9C>".to_string(),
            "<0xA5>".to_string(),
            "▁".to_string(),
            "▁She".to_string(),
            "▁have".to_string(),
            "▁t".to_string(),
        ];
        let kinds = vec![
            KIND_CONTROL,
            KIND_CONTROL,
            KIND_CONTROL,
            KIND_UNKNOWN,
            KIND_BYTE,
            KIND_BYTE,
            KIND_BYTE,
            KIND_NORMAL,
            KIND_NORMAL,
            KIND_NORMAL,
            KIND_NORMAL,
        ];
        let byte_of = vec![
            None,
            None,
            None,
            None,
            Some(0xE6),
            Some(0x9C),
            Some(0xA5),
            None,
            None,
            None,
            None,
        ];
        SpmDecoder {
            pieces,
            kinds,
            byte_of,
            unk_id: 3,
            unk_surface: " ⁇ ".to_string(),
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
        }
    }

    #[test]
    fn matches_sentencepiece_decode_semantics() {
        let d = test_decoder();
        assert_eq!(d.decode(&[7, 8, 9]), "She have");
        assert_eq!(d.decode(&[8, 7, 7, 9]), "She   have");
        assert_eq!(d.decode(&[7, 7, 8]), "She");
        assert_eq!(d.decode(&[7, 7]), "");
        assert_eq!(d.decode(&[8, 9]), "She have");
        assert_eq!(d.decode(&[1, 8, 2]), "She");
        assert_eq!(d.decode(&[7, 3]), " ⁇ ");
        assert_eq!(d.decode(&[3]), " ⁇ ");
        assert_eq!(d.decode(&[8, 3, 9]), "She ⁇  have");
        // bytes: valid UTF-8 -> '朥' (0xE6 0x9C 0xA5), invalid/truncated -> replacement chars
        assert_eq!(d.decode(&[7, 4, 5, 6]), "朥");
        assert_eq!(d.decode(&[7, 4, 5]), "\u{FFFD}\u{FFFD}");
        assert_eq!(d.decode(&[8, 7, 7]), "She  ");
    }
}
