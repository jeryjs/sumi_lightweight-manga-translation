"""Glyph-level text masks (Koharu Layout HighRes, RF-DETR Seg 2XL, 1920 px) for
detail-preserving text removal.

Why: erasing with filled rectangles (one per text block) also destroys artwork behind
free text / SFX (flower petals, hair lines...). This model predicts instance masks for
four classes — text, onomatopoeia, bubble, panel — so the inpaint mask can be the glyph
pixels (dilated a couple of px) instead of a big box.

ONNX: erdeneetemp/koharu-layout-highres-onnx (Apache-2.0, weights from
mayocream/koharu-layout-highres, 175 MB):
  input  "input"  [1,3,1920,1920] float32 RGB, page resized so long side = 1920,
         placed at the top-left of a white 1920x1920 square, then ImageNet-normalised
  output "dets"   [1,300,4] cxcywh normalised
         "labels" [1,300,5] raw class logits: text, onomatopoeia, bubble, panel, unused
         "masks"  [1,300,480,480] mask logits over the whole input (inside where > 0)
  post   sigmoid class logits, top 160 query/class pairs, thresholds
         text 0.25 / onomatopoeia 0.30 / bubble 0.50 / panel 0.40
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .ort_utils import make_session, session_device

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "koharu-layout" / "model.onnx"

CLASS_TEXT, CLASS_ONO, CLASS_BUBBLE, CLASS_PANEL = 0, 1, 2, 3
THRESHOLDS = {CLASS_TEXT: 0.25, CLASS_ONO: 0.30, CLASS_BUBBLE: 0.50, CLASS_PANEL: 0.40}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class KoharuLayout:
    SIZE = 1920

    @classmethod
    def available(cls, model_path: str | Path = DEFAULT_MODEL) -> bool:
        return Path(model_path).is_file()

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, threads: int = 8,
                 device: str | None = None):
        # stage "mask" -> in auto mode this runs on CUDA when available
        self.sess = make_session(model_path, device=device, threads=threads, stage="mask")
        self.device = session_device(self.sess)

    def predict(self, img_rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Return page-sized bool masks: 'text', 'ono', 'bubble', 'panel' and 'glyph' (text|ono)."""
        h, w = img_rgb.shape[:2]
        size = self.SIZE
        sc = size / max(h, w)
        nh, nw = int(round(h * sc)), int(round(w * sc))
        resized = np.asarray(Image.fromarray(img_rgb).resize((nw, nh), Image.BILINEAR), np.float32)
        canvas = np.full((size, size, 3), 255.0, np.float32)
        canvas[:nh, :nw] = resized
        x = ((canvas / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)

        _, labels, masks = self.sess.run(None, {"input": x})
        probs = labels[0][:, :4].astype(np.float32)
        probs = 1.0 / (1.0 + np.exp(-probs))                   # (300, 4)
        flat = probs.ravel()
        top = np.argsort(-flat)[:160]                           # top query/class pairs
        nq, nc = probs.shape
        per_class: dict[int, list[int]] = {c: [] for c in range(4)}
        for idx in top:
            q, c = divmod(int(idx), nc)
            if probs[q, c] >= THRESHOLDS[c]:
                per_class[c].append(q)

        def _mask(queries: list[int]) -> np.ndarray:
            if not queries:
                return np.zeros((h, w), dtype=bool)
            logits = masks[0][queries].max(axis=0)              # union of mask logits (480x480)
            big = cv2.resize(logits, (size, size), interpolation=cv2.INTER_LINEAR)[:nh, :nw]
            page = cv2.resize(big, (w, h), interpolation=cv2.INTER_LINEAR)
            return page > 0.0

        out = {name: _mask(per_class[c]) for c, name in
               ((CLASS_TEXT, "text"), (CLASS_ONO, "ono"), (CLASS_BUBBLE, "bubble"), (CLASS_PANEL, "panel"))}
        out["glyph"] = out["text"] | out["ono"]
        return out
