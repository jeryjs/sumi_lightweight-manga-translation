"""Stage 4 — text removal (inpainting) with the manga fine-tuned LaMa ONNX model.

Model: ogkalu/lama-manga-onnx-dynamic (206 MB, arbitrary H/W, RGB float 0..1, mask 0/1).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .ort_utils import make_session, session_device

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "inpaint-lama" / "lama-manga-dynamic.onnx"


class LaMaInpainter:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL, threads: int = 4,
                 device: str | None = None):
        self.sess = make_session(model_path, device=device, threads=threads, stage="inpaint")
        self.device = session_device(self.sess)

    def inpaint(self, img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """img_rgb: uint8 HxWx3; mask: HxW (nonzero = erase). Returns uint8 HxWx3 RGB."""
        h, w = img_rgb.shape[:2]
        ph = (-h) % 8
        pw = (-w) % 8
        if ph or pw:
            img_p = np.pad(img_rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            mask_p = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
        else:
            img_p, mask_p = img_rgb, mask
        x = img_p.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        m = (mask_p[None, None] > 0).astype(np.float32)
        out = self.sess.run(None, {"image": x, "mask": m})[0][0].transpose(1, 2, 0)
        res = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return res[:h, :w]
