"""Stage 2b — SFX-capable manga OCR: Baberu OCR (genshiai-daichi/baberu-ocr).

115M char-level model (DINOv2 vision + 6-layer decoder), Apache-2.0, trained on
Manga109 human labels incl. 37k sound effects. Reads ja / zh / en. On JMangaBench_Read:
SFX exact 74.2% (manga-ocr: 36.3%), handwriting 67.3% (manga-ocr: 48.3%).

ONNX build used here: vision_int4.onnx (52 MB) + decoder_prefill_int8.onnx (35 MB)
+ decoder_step_int8.onnx (35 MB) — onnxruntime + numpy + pillow only.

The decode logic follows the model's shipped `onnx_infer.py`: greedy, repetition
penalty 1.2, run caps of 12 for a repeated letter/kana/kanji and 16 for a symbol.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "models" / "baberu-ocr"

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_PAST = [f"past_k{i}" for i in range(6)] + [f"past_v{i}" for i in range(6)]


def _preprocess(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize((224, 224), Image.BICUBIC)
    x = (np.asarray(img, np.float32) / 255.0 - _MEAN) / _STD
    return x.transpose(2, 0, 1)[None]  # [1,3,224,224]


class _Vocab:
    def __init__(self, vocab_json: Path):
        charset = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
        self.id2ch = {0: "", 1: "", 2: "", 3: ""}
        for i, ch in enumerate(charset):
            self.id2ch[i + 4] = ch
        self.bos, self.eos = 1, 2
        self.vocab_size = len(charset) + 4
        self.content_ids = {
            i + 4 for i, ch in enumerate(charset)
            if len(ch) == 1 and ch not in "ーｰ〜~" and unicodedata.category(ch)[0] in "LN"
        }

    def decode(self, ids) -> str:
        return "".join(self.id2ch.get(i, "") for i in ids if i >= 4)


class BaberuOCR:
    def __init__(self, model_dir: str | Path = DEFAULT_DIR, threads: int = 4):
        d = Path(model_dir)
        onnx_dir = d / "onnx"
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        mk = lambda p: ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        self.vis = mk(onnx_dir / "vision_int4.onnx")
        self.pre = mk(onnx_dir / "decoder_prefill_int8.onnx")
        self.stp = mk(onnx_dir / "decoder_step_int8.onnx")
        self.vocab = _Vocab(d / "tokenizer" / "vocab.json")

    def recognize_batch(self, crops: list[Image.Image]) -> list[str]:
        return [self.recognize(c) for c in crops]

    def recognize(self, image: Image.Image, max_new_tokens: int = 256,
                  repetition_penalty: float = 1.2, max_content_run: int = 12,
                  max_symbol_run: int = 16) -> str:
        v = self.vocab
        vis = self.vis.run(["vision_embeds"], {"pixel_values": _preprocess(image)})[0]
        out = self.pre.run(None, {"vision_embeds": vis, "input_ids": np.array([[v.bos]], np.int64)})
        logits, present = out[0][0, -1].astype(np.float64), out[1:]
        seq, toks, pos = [v.bos], [], vis.shape[1] + 1
        for _ in range(max_new_tokens):
            if repetition_penalty != 1.0:
                for tid in set(seq):
                    s = logits[tid]
                    logits[tid] = s * repetition_penalty if s < 0 else s / repetition_penalty
            last = toks[-1] if toks else 0
            cap = max_content_run if last in v.content_ids else max_symbol_run if last > 3 else 0
            if cap:
                run = 0
                for t in reversed(toks):
                    if t == last:
                        run += 1
                    else:
                        break
                if run >= cap:
                    logits[last] = -np.inf
            nxt = int(np.argmax(logits))
            if nxt == v.eos:
                break
            toks.append(nxt)
            seq.append(nxt)
            if len(toks) >= max_new_tokens:
                break
            feed = {"input_ids": np.array([[nxt]], np.int64),
                    "position_ids": np.array([[pos]], np.int64)}
            feed.update({nm: t for nm, t in zip(_PAST, present)})
            out = self.stp.run(None, feed)
            logits, present = out[0][0, -1].astype(np.float64), out[1:]
            pos += 1
        return v.decode(toks)
