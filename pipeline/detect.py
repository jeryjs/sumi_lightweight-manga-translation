"""Stage 1 — text + speech-bubble detection.

Model: ogkalu/comic-text-and-bubble-detector (RT-DETR-v2 r50vd, ONNX int8).
Classes: 0 = speech bubble, 1 = text inside bubble, 2 = free text (outside bubbles).
Input 640x640 RGB float32 [0..1]; outputs labels[N], boxes[N,4] (x1,y1,x2,y2 in
original pixel coords), scores[N].
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "detector" / "detector-v4-s_int8.onnx"

LABEL_BUBBLE = 0
LABEL_TEXT_BUBBLE = 1
LABEL_TEXT_FREE = 2


@dataclass
class DetBox:
    x1: int
    y1: int
    x2: int
    y2: int
    label: int
    score: float

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1


class Detector:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL, threads: int = 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(model_path), so, providers=["CPUExecutionProvider"]
        )

    def detect(self, img_rgb: np.ndarray, conf: float = 0.30) -> list[DetBox]:
        """img_rgb: uint8 HxWx3 RGB."""
        h, w = img_rgb.shape[:2]
        pil = Image.fromarray(img_rgb).resize((640, 640), Image.BILINEAR)
        arr = (np.asarray(pil, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
        outs = self.sess.run(
            None,
            {
                "images": arr,
                "orig_target_sizes": np.array([[w, h]], dtype=np.int64),
            },
        )
        labels, boxes, scores = outs[0], outs[1], outs[2]
        if labels.ndim == 2 and labels.shape[0] == 1:
            labels = labels[0]
        if scores.ndim == 2 and scores.shape[0] == 1:
            scores = scores[0]
        if boxes.ndim == 3 and boxes.shape[0] == 1:
            boxes = boxes[0]

        out: list[DetBox] = []
        for lab, box, scr in zip(labels, boxes, scores):
            if float(scr) < conf:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            x1 = max(0, min(w, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h, y1))
            y2 = max(0, min(h, y2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            out.append(DetBox(x1, y1, x2, y2, int(lab), float(scr)))
        return out
