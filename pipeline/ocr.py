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

from .ort_utils import make_session, session_device

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "models" / "ocr-manga"


class MangaOCR:
    def __init__(self, model_dir: str | Path = DEFAULT_DIR, threads: int = 8, batch_size: int = 32,
                 device: str | None = None):
        d = Path(model_dir)
        self.enc = make_session(d / "encoder_model_int8.onnx", device=device, threads=threads, stage="ocr")
        self.dec = make_session(d / "decoder_model_int8.onnx", device=device, threads=threads, stage="ocr")
        self.device = session_device(self.enc)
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
        """OCR a batch of crops. Sets self.last_conf: geometric-mean token prob per crop."""
        self.last_conf: list[float] = []
        if not crops:
            return []
        out: list[str] = []
        conf: list[float] = []
        for i in range(0, len(crops), self.batch_size):
            t, c = self._run(crops[i : i + self.batch_size])
            out.extend(t)
            conf.extend(c)
        self.last_conf = conf
        return out

    def _run(self, crops: list[Image.Image]) -> tuple[list[str], list[float]]:
        images = np.stack([self._prep(c) for c in crops])  # (N,3,224,224)
        hidden = self.enc.run(None, {"pixel_values": images})[0]
        n = images.shape[0]
        tokens: list[list[int]] = [[2] for _ in range(n)]  # 2 = start
        logps: list[list[float]] = [[] for _ in range(n)]
        active = list(range(n))
        for _ in range(160):
            if not active:
                break
            max_len = max(len(tokens[i]) for i in active)
            dec_in = np.full((len(active), max_len), 3, dtype=np.int64)
            for r, i in enumerate(active):
                dec_in[r, : len(tokens[i])] = tokens[i]
            # only carry the rows that are still decoding: finished bubbles would
            # otherwise keep being processed for every remaining step of the longest one
            logits = self.dec.run(
                None, {"input_ids": dec_in, "encoder_hidden_states": hidden[active]}
            )[0]
            still: list[int] = []
            for r, i in enumerate(active):
                # read the logits at THIS row's last real token, not at the padded end
                row = logits[r, len(tokens[i]) - 1, :].astype(np.float64)
                row = row - row.max()
                p = np.exp(row)
                p /= p.sum()
                nxt = int(p.argmax())
                tokens[i].append(nxt)
                if nxt == 3 or len(tokens[i]) >= 150:
                    continue
                logps[i].append(float(np.log(p[nxt] + 1e-12)))
                still.append(i)
            active = still
        confs = [float(np.exp(np.mean(lp))) if lp else 1.0 for lp in logps]
        return [self._postprocess(self._decode(t)) for t in tokens], confs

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
