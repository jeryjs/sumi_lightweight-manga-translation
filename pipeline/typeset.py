"""Stage 5 — our own typesetting / lettering engine.

The point: never split a word (no "CHARA- / CTER", PanelToon's bug). Instead binary-search
the largest font size whose greedy word-wrap fits the box, draw centred with a comic font,
and pick ink colour from the cleaned background.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_FONTS = None


def wrap_words(text: str, font: ImageFont.FreeTypeFont, max_width: float) -> list[str] | None:
    """Greedy word wrap. Returns None if a single word cannot fit in max_width."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = w if not cur else cur + " " + w
        if font.getlength(trial) <= max_width:
            cur = trial
        else:
            if not cur:
                return None  # the word itself is wider than the box
            lines.append(cur)
            cur = w
            if font.getlength(w) > max_width:
                return None
    if cur:
        lines.append(cur)
    return lines


def fit_text(text: str, box_w: float, box_h: float, font_path: str,
             min_size: int = 5, max_size: int = 140, line_spacing: float = 1.08):
    """Largest font size (binary search) whose wrapped text fits box_w x box_h."""
    lo, hi = min_size, max_size
    best = None
    while lo <= hi:
        size = (lo + hi) // 2
        font = ImageFont.truetype(font_path, size)
        lines = wrap_words(text, font, box_w)
        if lines is None:
            hi = size - 1
            continue
        lh = size * line_spacing
        if lh * len(lines) <= box_h:
            best = (size, font, lines, lh)
            lo = size + 1
        else:
            hi = size - 1
    return best


def _ink_for_region(img: Image.Image, box: tuple[int, int, int, int]):
    """Pick ink colour (+ optional stroke) from the (already cleaned) background inside the box."""
    x1, y1, x2, y2 = box
    crop = np.asarray(img.crop((x1, y1, x2, y2)).convert("L"), dtype=np.float32)
    if crop.size == 0:
        return (0, 0, 0), None, 0
    mean = float(crop.mean())
    std = float(crop.std())
    if mean > 140:
        if std < 45:
            return (0, 0, 0), None, 0          # clean light background: plain black ink
        return (0, 0, 0), (255, 255, 255), 1    # busy light art: black ink + white stroke
    return (255, 255, 255), (0, 0, 0), 1        # dark / art background: white ink + black stroke


def typeset_block(img: Image.Image, box: tuple[int, int, int, int], text: str, font_path: str,
                  uppercase: bool = True, line_spacing: float = 1.08,
                  min_size: int = 5, max_size: int = 140) -> dict:
    """Draw `text` centred inside `box` on PIL image `img`. Returns info dict."""
    x1, y1, x2, y2 = [int(v) for v in box]
    W, H = max(1, x2 - x1), max(1, y2 - y1)
    t = text.upper() if uppercase else text
    fit = fit_text(t, W, H, font_path, min_size=min_size, max_size=max_size, line_spacing=line_spacing)
    if fit is None:
        # smallest size fallback: draw as-is (will clip)
        size = min_size
        font = ImageFont.truetype(font_path, size)
        lines = wrap_words(t, font, W) or [t]
        lh = size * line_spacing
    else:
        size, font, lines, lh = fit
    fill, stroke, wants_stroke = _ink_for_region(img, (x1, y1, x2, y2))
    sw = max(1, int(round(size * 0.07))) if wants_stroke else 0
    draw = ImageDraw.Draw(img)
    cx = (x1 + x2) / 2.0
    total_h = lh * len(lines)
    y = (y1 + y2) / 2.0 - total_h / 2.0 + lh / 2.0
    for line in lines:
        draw.text((cx, y), line, font=font, fill=fill, anchor="mm",
                  stroke_width=sw, stroke_fill=stroke or fill)
        y += lh
    return {"font_size": size, "lines": lines}
