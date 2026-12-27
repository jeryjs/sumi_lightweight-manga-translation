"""Stage 1b — SFX-aware text-region detector: Moji Detect RF-DETR.

Model: adambarbato/moji-detect-rfdetr (RF-DETR Large, 33.6M params, Apache-2.0).
Classes: 0 bubble, 1 box (captions / framed), 2 diegetic (signs, screens),
         3 free (borderless dialogue, titles, handwritten marginalia), 4 sfx (stylised
         sound effects / onomatopoeia).

Contract (from config.json shipped with the model):
  input  "input"  [1,3,704,704] float32 RGB, direct-square bilinear resize, /255,
         ImageNet mean/std
  output "dets"   [1,300,4] cxcywh normalised
         "labels" [1,300,6] raw logits -> sigmoid; idx 0..4 = classes above, 5 = unused
  post   per-class thresholds (recommended preset: 0.25 each), class-agnostic NMS @0.60

Why: the ogkalu RT-DETR-v2 detector has no SFX class and misses small handwritten
onomatopoeia; Moji was trained to cover free text and stylised SFX explicitly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "models" / "moji-detect"

CLS_BUBBLE = 0
CLS_BOX = 1
CLS_DIEGETIC = 2
CLS_FREE = 3
CLS_SFX = 4
CLASS_NAMES = {0: "bubble", 1: "box", 2: "diegetic", 3: "free", 4: "sfx"}

# recommended preset from config.json
RECOMMENDED_THRESHOLDS = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}
HIGH_PRECISION_THRESHOLDS = {0: 0.28, 1: 0.25, 2: 0.38, 3: 0.35, 4: 0.32}


@dataclass
class MojiBox:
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


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy class-agnostic NMS on xyxy pixel boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thr]
    return keep


class MojiDetector:
    def __init__(self, model_dir: str | Path = DEFAULT_DIR, threads: int = 4):
        d = Path(model_dir)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.size = tuple(cfg["preprocessing"]["input_size"])  # (704, 704)
        self.mean = np.array(cfg["preprocessing"]["mean"], np.float32)
        self.std = np.array(cfg["preprocessing"]["std"], np.float32)
        self.nms_iou = float(cfg["postprocessing"]["presets"]["recommended"]["nms_iou"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(d / "model.onnx"), so, providers=["CPUExecutionProvider"]
        )
        self.in_name = self.sess.get_inputs()[0].name

    def _prep(self, img_rgb: np.ndarray) -> np.ndarray:
        W, H = self.size  # 704x704
        pil = Image.fromarray(img_rgb).resize((W, H), Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return arr.transpose(2, 0, 1)[None].astype(np.float32)

    def detect(self, img_rgb: np.ndarray, thresholds: dict | None = None,
               conf: float | None = None) -> list[MojiBox]:
        """Return detections in original pixel coords. `conf` overrides the sfx threshold only,
        all other classes keep the recommended per-class thresholds; `thresholds` overrides any."""
        h, w = img_rgb.shape[:2]
        thr = dict(RECOMMENDED_THRESHOLDS)
        if thresholds:
            thr.update(thresholds)
        if conf is not None:
            thr[CLS_SFX] = float(conf)
        x = self._prep(img_rgb)
        outs = self.sess.run(None, {self.in_name: x})
        dets, logits = outs[0][0], outs[1][0]
        probs = 1.0 / (1.0 + np.exp(-logits[:, :5]))

        cand_boxes: list[list[float]] = []
        cand_scores: list[float] = []
        cand_labels: list[int] = []
        for i in range(dets.shape[0]):
            for c in range(5):
                s = float(probs[i, c])
                if s < thr[c]:
                    continue
                cx, cy, bw, bh = dets[i]
                x1 = (cx - bw / 2) * w
                y1 = (cy - bh / 2) * h
                x2 = (cx + bw / 2) * w
                y2 = (cy + bh / 2) * h
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(float(w), x2), min(float(h), y2)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                cand_boxes.append([x1, y1, x2, y2])
                cand_scores.append(s)
                cand_labels.append(c)
        if not cand_boxes:
            return []
        boxes = np.array(cand_boxes, np.float32)
        scores = np.array(cand_scores, np.float32)
        keep = _nms(boxes, scores, self.nms_iou)
        out: list[MojiBox] = []
        for i in keep:
            x1, y1, x2, y2 = [int(round(v)) for v in boxes[i]]
            out.append(MojiBox(x1, y1, x2, y2, cand_labels[i], float(scores[i])))
        return out
