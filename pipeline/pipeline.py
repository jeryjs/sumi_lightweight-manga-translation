"""End-to-end local manga translation pipeline (light, ONNX, CPU-first).

detect (RT-DETR-v2 ONNX) -> OCR (manga-ocr ONNX) -> translate (local Fume translator or any
OpenAI-compatible endpoint) -> inpaint text mask (LaMa-manga ONNX) -> typeset (our engine).
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .detect import (DetBox, Detector, LABEL_BUBBLE, LABEL_TEXT_BUBBLE, LABEL_TEXT_FREE)
from .detect_moji import CLS_SFX, MojiDetector
from .inpaint import LaMaInpainter
from .layout_mask import KoharuLayout
from .ocr import MangaOCR
from .ocr_baberu import BaberuOCR
from .sfx import SFX_FONT, lookup_sfx, typeset_sfx
from .translate import make_translator
from .typeset import typeset_block

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FONT = str(ROOT / "assets" / "fonts" / "anime_ace.ttf")


@dataclass
class Block:
    boxes: list[tuple[int, int, int, int]]      # text boxes that make up this block
    union: tuple[int, int, int, int]            # union bbox of those text boxes
    bubble: tuple[int, int, int, int] | None    # bubble bbox if inside one
    kind: str                                   # 'bubble' | 'free' | 'sfx'
    text: str = ""
    translation: str = ""
    ocr_conf: float = 1.0

    @property
    def reading_xy(self):
        x1, y1, x2, y2 = self.union
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _union(boxes):
    return (
        min(b[0] for b in boxes), min(b[1] for b in boxes),
        max(b[2] for b in boxes), max(b[3] for b in boxes),
    )


def _close(a, b) -> bool:
    """Should two free-text boxes be treated as one block?"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    aw, ah, bw, bh = max(1, ax2 - ax1), max(1, ay2 - ay1), max(1, bx2 - bx1), max(1, by2 - by1)
    gx = max(0, max(ax1, bx1) - min(ax2, bx2))
    gy = max(0, max(ay1, by1) - min(ay2, by2))
    ox = max(0, min(ax2, bx2) - max(ax1, bx1))
    oy = max(0, min(ay2, by2) - max(ay1, by1))
    v_overlap = oy / max(1, min(ah, bh))
    h_overlap = ox / max(1, min(aw, bw))
    # side-by-side vertical columns
    if gx <= 0.6 * min(aw, bw) and v_overlap >= 0.5:
        return True
    # stacked horizontal lines
    if gy <= 0.5 * min(ah, bh) and h_overlap >= 0.5:
        return True
    return False


def build_blocks(boxes: list[DetBox]) -> list[Block]:
    bubbles = [b for b in boxes if b.label == LABEL_BUBBLE]
    texts = [b for b in boxes if b.label in (LABEL_TEXT_BUBBLE, LABEL_TEXT_FREE)]

    groups: dict[int, list[tuple[int, int, int, int]]] = {}
    free: list[tuple[int, int, int, int]] = []
    for t in texts:
        cx, cy = (t.x1 + t.x2) / 2.0, (t.y1 + t.y2) / 2.0
        cand = [i for i, b in enumerate(bubbles) if b.x1 - 2 <= cx <= b.x2 + 2 and b.y1 - 2 <= cy <= b.y2 + 2]
        if cand:
            i = min(cand, key=lambda k: bubbles[k].w * bubbles[k].h)
            groups.setdefault(i, []).append(t.box)
        else:
            free.append(t.box)

    blocks: list[Block] = []
    for i, tbs in groups.items():
        b = bubbles[i]
        blocks.append(Block(boxes=tbs, union=_union(tbs), bubble=b.box, kind="bubble"))

    # cluster free boxes iteratively
    clusters: list[list[tuple[int, int, int, int]]] = [[b] for b in free]
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            ui = _union(clusters[i])
            for j in range(i + 1, len(clusters)):
                if _close(ui, _union(clusters[j])):
                    clusters[i] += clusters[j]
                    clusters.pop(j)
                    changed = True
                    break
            if changed:
                break
    for c in clusters:
        blocks.append(Block(boxes=c, union=_union(c), bubble=None, kind="free"))
    return blocks


def reading_order(blocks: list[Block]) -> list[Block]:
    """Manga order: top-to-bottom, right-to-left, rows detected by vertical centre."""
    if not blocks:
        return blocks
    mh = statistics.median([b.union[3] - b.union[1] for b in blocks])
    ordered = sorted(blocks, key=lambda b: (b.reading_xy[1], -b.union[0]))
    out: list[Block] = []
    row: list[Block] = []
    row_y = None
    for b in ordered:
        cy = b.reading_xy[1]
        if row and row_y is not None and cy - row_y > mh * 0.6:
            out.extend(sorted(row, key=lambda x: -x.union[0]))
            row, row_y = [], None
        if not row:
            row_y = cy
        row.append(b)
    out.extend(sorted(row, key=lambda x: -x.union[0]))
    return out


def has_japanese(text: str) -> bool:
    return any(
        "\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9fff" or "\u3000" <= c <= "\u303f"
        for c in text
    )


def build_mask(h: int, w: int, blocks: list[Block], pad_ratio: float = 0.06, dilate_iters: int = 2,
               glyph_mask: np.ndarray | None = None) -> np.ndarray:
    """Inpaint mask for every translated block.

    With `glyph_mask` (Koharu text|onomatopoeia pixel mask) only the glyph pixels inside each
    translated block are erased — the artwork behind free text / SFX (flowers, hair, tones)
    survives. Blocks where the glyph mask has no usable pixels fall back to padded rectangles.
    """
    mask = np.zeros((h, w), np.uint8)
    for b in blocks:
        if not b.translation:
            continue
        if glyph_mask is not None:
            x1 = min(bx[0] for bx in b.boxes)
            y1 = min(bx[1] for bx in b.boxes)
            x2 = max(bx[2] for bx in b.boxes)
            y2 = max(bx[3] for bx in b.boxes)
            p = max(3, int(round(pad_ratio * max(x2 - x1, y2 - y1))))
            rx1, ry1 = max(0, x1 - p), max(0, y1 - p)
            rx2, ry2 = min(w, x2 + p), min(h, y2 + p)
            sub = glyph_mask[ry1:ry2, rx1:rx2] > 0
            if int(sub.sum()) >= 8:
                view = mask[ry1:ry2, rx1:rx2]
                view[sub] = 255
                continue
        for (x1, y1, x2, y2) in b.boxes:
            p = max(3, int(round(pad_ratio * max(x2 - x1, y2 - y1))))
            x1, y1 = max(0, x1 - p), max(0, y1 - p)
            x2, y2 = min(w, x2 + p), min(h, y2 + p)
            mask[y1:y2, x1:x2] = 255
    if dilate_iters:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, k, iterations=dilate_iters)
    return mask


def draw_debug_boxes(img_rgb: np.ndarray, boxes: list[DetBox], blocks: list[Block]) -> Image.Image:
    im = Image.fromarray(img_rgb.copy())
    d = ImageDraw.Draw(im)
    for b in boxes:
        color = {LABEL_BUBBLE: (0, 120, 255), LABEL_TEXT_BUBBLE: (255, 0, 0), LABEL_TEXT_FREE: (0, 180, 0)}.get(b.label, (128, 128, 128))
        d.rectangle(b.box, outline=color, width=2)
    for i, blk in enumerate(blocks):
        d.rectangle(blk.union, outline=(255, 0, 255), width=2)
        d.text((blk.union[0] + 2, max(0, blk.union[1] - 12)), f"#{i}", fill=(255, 0, 255))
    return im


def process_page(
    img_path: str | Path,
    out_dir: str | Path,
    *,
    debug: bool = True,
    backend: str = "local",
    font_path: str = DEFAULT_FONT,
    conf: float = 0.30,
    uppercase: bool = True,
    detector: Detector | None = None,
    ocr: MangaOCR | None = None,
    inpainter: LaMaInpainter | None = None,
    translator=None,
    device: str | None = None,
    min_ocr_conf: float = 0.5,
    sfx: bool = True,
    sfx_font: str = SFX_FONT,
    sfx_conf: float = 0.25,
    moji: MojiDetector | None = None,
    sfx_ocr: BaberuOCR | None = None,
    layout_mask: bool = True,
    layout: KoharuLayout | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = Path(img_path)
    stem = img_path.stem
    timings: dict[str, float] = {}

    img_pil = Image.open(img_path).convert("RGB")
    img_rgb = np.asarray(img_pil)
    h, w = img_rgb.shape[:2]

    detector = detector or Detector(device=device)
    t0 = time.time()
    boxes = detector.detect(img_rgb, conf=conf)
    timings["detect"] = time.time() - t0

    blocks = reading_order(build_blocks(boxes))

    ocr = ocr or MangaOCR(device=device)
    t0 = time.time()
    crops = []
    for b in blocks:
        x1, y1, x2, y2 = b.union
        x1, y1 = max(0, x1 - 4), max(0, y1 - 4)
        x2, y2 = min(w, x2 + 4), min(h, y2 + 4)
        crops.append(img_pil.crop((x1, y1, x2, y2)))
    texts = ocr.recognize_batch(crops) if crops else []
    confs = getattr(ocr, "last_conf", None) or [1.0] * len(texts)
    timings["ocr"] = time.time() - t0

    for b, t, c in zip(blocks, texts, confs):
        b.text = (t or "").strip()
        b.ocr_conf = round(float(c), 3)
        # ignore non-Japanese regions (logos, numbers, already-Latin text) and
        # low-confidence reads (manga-ocr hallucinates Japanese on cover art / logos)
        if not has_japanese(b.text) or c < min_ocr_conf:
            b.text = ""

    to_translate = [b for b in blocks if b.text]
    t0 = time.time()
    if to_translate:
        translator = translator or make_translator(backend, device=device)
        en = translator.translate_page([b.text for b in to_translate])
        for b, e in zip(to_translate, en):
            b.translation = (e or "").strip()
    timings["translate"] = time.time() - t0

    # ---- glyph-level layout masks (Koharu): used for SFX filtering AND the inpaint mask
    lm = None
    if layout_mask or sfx:
        if layout is None and KoharuLayout.available():
            layout = KoharuLayout(device=device)
        if layout is not None:
            t0 = time.time()
            try:
                lm = layout.predict(img_rgb)
            except Exception:
                lm = None
            timings["mask_model"] = time.time() - t0
    glyph = lm["glyph"] if (layout_mask and lm is not None) else None

    # ---- SFX (onomatopoeia): Moji `sfx` class + Baberu OCR + SFX lexicon / LLM translation
    sfx_blocks: list[Block] = []
    if sfx:
        t0 = time.time()
        moji = moji or MojiDetector(device=device)
        mo = moji.detect(img_rgb, conf=sfx_conf)
        dialogue_rects = [b.union for b in blocks] + [b.bubble for b in blocks if b.bubble]
        cands: list[tuple[int, int, int, int]] = []
        for mb in mo:
            if mb.label != CLS_SFX:
                continue
            box = mb.box
            x1, y1, x2, y2 = box
            area = max(1, mb.w * mb.h)
            if lm is not None:
                # Koharu separates text/onomatopoeia/bubble pixels: skip anything that is
                # dialogue (text or inside a bubble), keep free-floating SFX (even one that
                # sits in a bubble's bounding rectangle corner, like ひそ).
                sub_text = float(lm["text"][y1:y2, x1:x2].mean()) if area else 0.0
                sub_bub = float(lm["bubble"][y1:y2, x1:x2].mean()) if area else 0.0
                if sub_text > 0.05 or sub_bub > 0.5:
                    continue
            else:
                covered = False
                for ob in dialogue_rects:
                    ox = max(0, min(x2, ob[2]) - max(x1, ob[0]))
                    oy = max(0, min(y2, ob[3]) - max(y1, ob[1]))
                    if ox * oy > 0.35 * area:
                        covered = True
                        break
                if covered:
                    continue
            cands.append(box)
        if cands:
            sfx_ocr = sfx_ocr or BaberuOCR(device=device)
            crops = [img_pil.crop((max(0, x1 - 4), max(0, y1 - 4), min(w, x2 + 4), min(h, y2 + 4)))
                     for (x1, y1, x2, y2) in cands]
            sfx_texts = sfx_ocr.recognize_batch(crops)
        else:
            sfx_texts = []
        for box, t in zip(cands, sfx_texts):
            t = (t or "").strip()
            if has_japanese(t):
                sfx_blocks.append(Block(boxes=[box], union=box, bubble=None, kind="sfx", text=t))
        if sfx_blocks and translator is None and backend == "openai":
            translator = make_translator(backend, device=device)
        llm = None
        if sfx_blocks and translator is not None and hasattr(translator, "translate_sfx"):
            try:
                llm = translator.translate_sfx([b.text for b in sfx_blocks])
            except Exception:
                llm = None
        for i, b in enumerate(sfx_blocks):
            t = (llm[i] if llm and i < len(llm) and llm[i] else "").strip()
            if not t:
                t = lookup_sfx(b.text) or ""
            b.translation = t
        sfx_blocks = [b for b in sfx_blocks if b.translation]
        blocks = blocks + sfx_blocks
        timings["sfx"] = time.time() - t0

    mask = build_mask(h, w, blocks, glyph_mask=glyph, dilate_iters=3 if glyph is not None else 2)
    inpainter = inpainter or LaMaInpainter(device=device)
    t0 = time.time()
    clean = inpainter.inpaint(img_rgb, mask)
    timings["inpaint"] = time.time() - t0

    final = Image.fromarray(clean)
    t0 = time.time()

    def _overlap(a, b):
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

    for b in blocks:
        if not b.translation:
            continue
        if b.kind == "sfx":
            b.fit = typeset_sfx(final, b.union, b.translation, sfx_font, uppercase=uppercase)
            continue
        # original glyph size (px): median of the short side of the constituent text boxes
        glyph = statistics.median([min(x2 - x1, y2 - y1) for (x1, y1, x2, y2) in b.boxes])
        max_size = max(6, int(round(glyph * 1.10)))
        others = [ob.bubble or ob.union for ob in blocks if ob is not b]

        def free_rect(rect):
            return not any(_overlap(rect, o) for o in others)

        if b.bubble:
            bx1, by1, bx2, by2 = b.bubble
            bw, bh = bx2 - bx1, by2 - by1
            # horizontal English needs width: reflow tall narrow vertical bubbles
            # (ImageTrans-style aspect rule), but never spill into a neighbour block
            if bh > bw * 1.5:
                want = min(w, max(bw, int(bh * 0.68)))
                cx = (bx1 + bx2) // 2
                chosen, cand = bw, want
                while cand > bw:
                    nx1 = max(0, cx - cand // 2)
                    nx2 = min(w, nx1 + cand)
                    if free_rect((nx1, by1, nx2, by2)):
                        chosen = cand
                        break
                    cand -= 4
                if chosen > bw:
                    bx1 = max(0, cx - chosen // 2)
                    bx2 = min(w, bx1 + chosen)
                    bw = bx2 - bx1
            insx, insy = 0.05, 0.07
            box = (
                int(bx1 + insx * bw), int(by1 + insy * bh),
                int(bx2 - insx * bw), int(by2 - insy * bh),
            )
        else:
            x1, y1, x2, y2 = b.union
            bw0, bh0 = x2 - x1, y2 - y1
            if bh0 > bw0 * 1.5:
                want = min(w, int(bh0 * 0.68))
                cx = (x1 + x2) // 2
                chosen, cand = bw0, want
                while cand > bw0:
                    nx1 = max(0, cx - cand // 2)
                    nx2 = min(w, nx1 + cand)
                    if free_rect((nx1, y1, nx2, y2)):
                        chosen = cand
                        break
                    cand -= 4
                if chosen > bw0:
                    x1 = max(0, cx - chosen // 2)
                    x2 = min(w, x1 + chosen)
            pad = max(2, int(0.04 * min(x2 - x1, y2 - y1)))
            box = (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))
        # keep dialogue text out of SFX lettering boxes
        for ob in blocks:
            if ob.kind != "sfx":
                continue
            sr = ob.union
            if box[0] < sr[2] and sr[0] < box[2] and box[1] < sr[3] and sr[1] < box[3]:
                if (box[1] + box[3]) / 2.0 < (sr[1] + sr[3]) / 2.0 and sr[1] - box[1] >= 10:
                    box = (box[0], box[1], box[2], sr[1] - 1)
                elif box[3] - sr[3] >= 10:
                    box = (box[0], sr[3] + 1, box[2], box[3])
        b.fit = typeset_block(final, box, b.translation, font_path, uppercase=uppercase, max_size=max_size)
    timings["typeset"] = time.time() - t0

    final_path = out_dir / f"{stem}-translated.png"
    final.save(final_path)
    if debug:
        draw_debug_boxes(img_rgb, boxes, blocks).save(out_dir / f"{stem}-01-detect.png")
        Image.fromarray(mask).save(out_dir / f"{stem}-02-mask.png")
        Image.fromarray(clean).save(out_dir / f"{stem}-03-clean.png")

    info = {
        "input": str(img_path),
        "output": str(final_path),
        "size": [w, h],
        "devices": {
            "detect": getattr(detector, "device", "cpu"),
            "ocr": getattr(ocr, "device", "cpu"),
            "inpaint": getattr(inpainter, "device", "cpu"),
            "translate": getattr(translator, "device", "api") if translator is not None else None,
            "layout": getattr(layout, "device", None) if glyph is not None else None,
            "moji": getattr(moji, "device", None),
            "sfx_ocr": getattr(sfx_ocr, "device", None),
        },
        "timings_s": {k: round(v, 2) for k, v in timings.items()},
        "blocks": [
            {
                "kind": b.kind,
                "union": list(b.union),
                "bubble": list(b.bubble) if b.bubble else None,
                "text": b.text,
                "ocr_conf": getattr(b, "ocr_conf", 1.0),
                "translation": b.translation,
                "fit": getattr(b, "fit", None),
            }
            for b in blocks
        ],
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info
