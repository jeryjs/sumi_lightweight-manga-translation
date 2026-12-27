"""Stage 2 — manga OCR (Japanese).

Model: ogkalu/manga-ocr-onnx (int8 encoder/decoder exported from manga-ocr-base).
The wrapper follows the same encoder/greedy-decoder logic used by comic-translate's
MangaOCRONNX (Apache-2.0), cleaned up and trimmed for lab use.
"""
from __future__ import annotations

import re
from pathlib import Path

import jaconv
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "models" / "ocr-manga"


class MangaOCR:
    def __init__(self, model_dir: str | Path = DEFAULT_DIR, threads: int = 4, batch_size: int = 8):
        d = Path(model_dir)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.enc = ort.InferenceSession(str(d / "encoder_model_int8.onnx"), so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(d / "decoder_model_int8.onnx"), so, providers=["CPUExecutionProvider"])
        self.vocab = (d / "vocab.txt").read_text(encoding="utf-8").splitlines()
        self.batch_size = batch_size

    # ----- preprocessing -------------------------------------------------
    def _prep(self, crop: Image.Image) -> np.ndarray:
        img = crop.convert("L").convert("RGB").resize((224, 224), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return arr.transpose(2, 0, 1).astype(np.float32)

    # ----- batched greedy decode ----------------------------------------
    def recognize_batch(self, crops: list[Image.Image]) -> list[str]:
        if not crops:
            return []
        out: list[str] = []
        for i in range(0, len(crops), self.batch_size):
            out.extend(self._run(crops[i : i + self.batch_size]))
        return out

    def _run(self, crops: list[Image.Image]) -> list[str]:
        images = np.stack([self._prep(c) for c in crops])  # (N,3,224,224)
        hidden = self.enc.run(None, {"pixel_values": images})[0]
        n = images.shape[0]
        tokens: list[list[int]] = [[2] for _ in range(n)]  # 2 = start
        done = [False] * n
        for _ in range(160):
            max_len = max(len(t) for t in tokens)
            dec_in = np.full((n, max_len), 3, dtype=np.int64)
            for b, t in enumerate(tokens):
                dec_in[b, : len(t)] = t
            logits = self.dec.run(None, {"input_ids": dec_in, "encoder_hidden_states": hidden})[0]
            all_done = True
            for b in range(n):
                if done[b]:
                    tokens[b].append(3)
                    continue
                nxt = int(np.argmax(logits[b, -1, :]))
                tokens[b].append(nxt)
                if nxt == 3 or len(tokens[b]) >= 150:
                    done[b] = True
                else:
                    all_done = False
            if all_done:
                break
        return [self._postprocess(self._decode(t)) for t in tokens]

    def _decode(self, ids: list[int]) -> str:
        s = ""
        for tid in ids:
            if tid < 5:
                continue
            if tid < len(self.vocab):
                s += self.vocab[tid]
        return s

    @staticmethod
    def _postprocess(text: str) -> str:
        text = "".join(text.split())
        text = text.replace("…", "...")
        text = re.sub("[・.]{2,}", lambda m: "." * (m.end() - m.start()), text)
        text = jaconv.h2z(text, ascii=True, digit=True)
        return text
