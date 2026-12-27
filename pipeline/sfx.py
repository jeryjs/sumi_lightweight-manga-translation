"""Stage 6 — SFX (onomatopoeia) handling: translation + in-place lettering.

The moat: painted SFX over artwork are not dialogue — they need
  1. their own detection class (Moji's `sfx`),
  2. an OCR that was trained on sound effects (Baberu OCR, 74% SFX exact vs manga-ocr 36%),
  3. SFX-specific translation: scanlators letter a SHORT English sound effect (THUMP!, WHOOSH,
     SIGH...) or leave a romanised one (DOKI). Dialogue MT (Fume) turns ドキッ into
     "It throbbed." — wrong register. So: curated lexicon + katakana/hiragana lookup with
     repetition handling; optional LLM (translate_sfx) when the openai backend is active.
  4. display-font lettering that replaces the original in place: bold comic display face
     (Bangers, OFL), auto-fit single line, rotation for vertical SFX, heavy outline chosen
     from the cleaned background (black fill + white stroke on light art, inverse on dark).

Only SFX that we can actually translate are erased; anything the lexicon doesn't know is
left untouched rather than replaced with a guess.
"""
from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import jaconv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SFX_FONT = str(ROOT / "assets" / "fonts" / "Bangers-Regular.ttf")

# ---------------------------------------------------------------------------
# Lexicon. Keys are normalised to hiragana (katakana is folded via jaconv.kata2hira).
# Trailing っ / ー / ん / punctuation are stripped for lookup, so "ドキッ！" hits "どき".
# ---------------------------------------------------------------------------
LEXICON: dict[str, str] = {
    # heartbeat / flinch / pain
    "どき": "THUMP", "どきどき": "BA-DUMP BA-DUMP", "どくん": "THROB", "どくどく": "POUND POUND",
    "びく": "FLINCH", "びくびく": "TREMBLE", "ぞく": "SHIVER", "ぞくぞく": "SHIVER",
    "ずき": "THROB", "ずきずき": "THROB THROB", "ちく": "PRICK", "がく": "JOLT", "がくん": "JOLT",
    "がーん": "SHOCK", "きゅん": "ACHE",
    # whoosh / movement
    "ぴゅー": "WHOOSH", "ぴゅーん": "WHOOSH", "ぴゅん": "WHOOSH", "ぴしゅー": "WHOOSH",
    "ぴしゅーん": "WHOOSH", "びゅー": "WHOOSH", "びゅーん": "WHOOSH", "ひゅー": "WHISTLE",
    "ひゅーん": "WHISTLE", "しゅっ": "SWISH", "さっ": "SWISH", "すっ": "SLIP", "だっ": "DASH",
    "ばっ": "WHOOSH", "ばばっ": "WHOOSH", "すた": "TAP", "すたすた": "TAP TAP",
    "とことこ": "TAP TAP", "どた": "STOMP", "どたばた": "STOMP", "ずー": "ROLL",
    "ずず": "SLIDE", "じり": "INCH", "ずり": "SHIFT", "ずるずる": "DRAG", "ぐるぐる": "SPIN SPIN",
    "ぐるり": "SPIN", "くるり": "TWIRL", "ふわ": "FLOAT", "ふわり": "FLOAT",
    # breath / sigh
    "はぁ": "SIGH...", "はあ": "SIGH...", "はー": "SIGH...", "はぁっ": "HAAH",
    "ぜー": "PANT", "ぜーはー": "PANT PANT", "ぜいぜい": "PANT PANT", "はーはー": "PANT PANT",
    "ふー": "PHEW", "ふぅ": "PHEW", "ほっ": "PHEW", "ほっと": "PHEW",
    # stealth / quiet
    "ひそ": "PSST", "ひそひそ": "PSST PSST", "こそこそ": "SNEAK", "こっそり": "SNEAK",
    "ぼそ": "MUTTER", "ぼそっ": "MUTTER", "ぶつぶつ": "MUTTER", "ごにょ": "MUTTER",
    # impact / touch
    "ばん": "BANG", "ばーん": "BANG", "どん": "BOOM", "どーん": "BOOM", "ずどん": "KA-BOOM",
    "ずどーん": "KA-BOOM", "どかん": "BAM", "どかーん": "BAM", "ずば": "SLASH",
    "ずばば": "SLASH", "がし": "GRAB", "がっ": "CLAMP", "ぐっ": "GRIP", "ぎゅ": "SQUEEZE",
    "ぎゅー": "SQUEEZE", "ばし": "SMACK", "ぱし": "SLAP", "ぱん": "POP", "ぽん": "POP",
    "ぽか": "BOP", "すぱ": "SWAT", "ごつ": "THUD", "ごっ": "THUD", "どす": "THUD",
    "ずし": "THUD", "どたん": "THUD", "ばたん": "SLAM", "とん": "TAP", "こつ": "TAP",
    "たん": "TAP", "かち": "CLICK", "かちかち": "CLICK CLICK", "がちゃ": "CLICK",
    "がちゃん": "CLANK", "かん": "CLANG", "かんかん": "CLANG CLANG",
    "がしゃ": "CLATTER", "がしゃん": "CLATTER", "がた": "CLATTER", "がたがた": "RATTLE",
    "がらがら": "RATTLE", "からから": "RATTLE", "からん": "CLINK", "ちりん": "DING",
    "ぴし": "SNAP", "びし": "SNAP", "ぴしぴし": "CRACK", "ばき": "CRACK", "ぼき": "SNAP",
    "ぐしゃ": "CRUNCH", "めり": "CRUNCH", "ぐに": "SQUISH", "ぷに": "SQUISH",
    "ぷにぷに": "SQUISH SQUISH", "むに": "SQUISH", "ぽたぽた": "DRIP DRIP", "ぽと": "DRIP",
    "ぽたり": "DRIP", "ざば": "SPLASH", "ざばん": "SPLASH", "ぱしゃ": "SPLASH",
    "ぱしゃぱしゃ": "SPLASH SPLASH", "ぼちゃん": "PLOP", "ぽちゃん": "PLOP",
    "ぶくぶく": "BUBBLE", "にょき": "SPROUT", "ずぼ": "THRUST", "にゅ": "SLIP",
    "ぬる": "SLIDE", "ぺた": "PAT", "ぺたぺた": "PAT PAT", "とす": "TOSS", "すとん": "PLOP",
    "ばさ": "FLUMP", "ばさばさ": "FLAP", "ぱた": "FLOP", "ぱたぱた": "FLUTTER",
    "ばたばた": "FLAP", "ばち": "ZAP", "びり": "ZAP", "びりびり": "ZAP ZAP",
    "ばちばち": "ZAP ZAP", "ぱち": "BLINK", "ぱちぱち": "CLAP CLAP", "ぱちくり": "BLINK",
    "しゅわ": "FIZZ", "しゅわしゅわ": "FIZZ", "もわ": "STEAM", "ぽかぽか": "WARM",
    "ほかほか": "STEAMY", "ひたひた": "SLAP SLAP", "ずる": "SLURP", "ちゅる": "SLURP",
    "ごそ": "RUSTLE", "ごそごそ": "RUSTLE", "さわさわ": "RUSTLE", "さらさら": "RUSTLE",
    "しゅる": "SHLIP", "しゅるる": "SHLIP", "ぐにゅ": "SQUISH",
    # eating / body
    "もぐ": "MUNCH", "もぐもぐ": "MUNCH MUNCH", "ぱく": "CHOMP", "ぱくぱく": "CHOMP",
    "がつ": "CHOMP", "がつがつ": "CHOMP CHOMP", "ごく": "GULP", "ごくり": "GULP",
    "ごくん": "GULP", "げほ": "COUGH", "ごほ": "COUGH", "くしゅん": "SNIFF",
    "めそめそ": "SOB", "しくしく": "SOB", "びえー": "WAIL",
    # mood / face
    "にや": "GRIN", "にやり": "GRIN", "にっぱ": "GRIN", "にこ": "SMILE", "にこにこ": "SMILE",
    "へへ": "HEH", "ふふ": "HEH", "ふん": "HUMPH", "ふつ": "HUFF", "ちっ": "TCH", "ちぇっ": "TCH",
    "おどおど": "JITTER", "きょろきょろ": "LOOK AROUND", "じろじろ": "STARE",
    "ちら": "GLANCE", "ちらり": "GLANCE", "じー": "STARE", "じっ": "STARE",
    "うずうず": "FIDGET", "そわそわ": "FIDGET", "うろうろ": "PACE", "ぺこ": "BOW",
    "ぺこり": "BOW", "ぷ": "PFFT", "ぷっ": "PFFT", "ぷー": "PFFT", "ぷく": "PUFF",
    "きら": "SPARKLE", "きらきら": "SPARKLE", "ぴか": "FLASH", "ぴかぴか": "SPARKLE",
    "ぴっ": "BEEP", "ぴぴ": "BEEP BEEP", "ぴこ": "DING", "ぴこーん": "DING",
    "しーん": "SILENCE", "しいん": "SILENCE", "ざわざわ": "MURMUR", "ざわ": "RUMBLE",
    "わいわい": "CHATTER", "ごごご": "RUMBLE", "ごろごろ": "RUMBLE", "ぐー": "GRRR",
    "にゃ": "MEOW", "にゃー": "MEOW", "わん": "WOOF", "わんわん": "WOOF WOOF",
    "ははは": "HAHAHA", "あはは": "AHAHA", "わはは": "WAHAHA", "くすくす": "GIGGLE",
    "げらげら": "GUFFAW", "ちゅっ": "SMOOCH", "ちゅー": "SMOOCH",
    "すくらっぷ": "SCRAP",
}

_PUNCT_STRIP = "！!？?。、.…‥・♡♥★☆♪〜~ーっんッン「」『』（）()　 "


def _normalise(text: str) -> str:
    """NFKC (half-width kana -> full-width, full-width punctuation -> ascii), katakana ->
    hiragana, drop spaces/punctuation/decoration, keep kana + kanji + ー."""
    t = jaconv.kata2hira(unicodedata.normalize("NFKC", text.strip()))
    out = []
    for ch in t:
        if "\u3040" <= ch <= "\u309f" or "\u4e00" <= ch <= "\u9fff" or ch == "ー":
            out.append(ch)
    return "".join(out)


def _variants(n: str):
    """Lookup candidates: exact, then progressively trimmed endings."""
    yield n
    for trim in ("っ", "ー", "ん", "っ", "ー", "ん", "っ"):
        if n.endswith(trim) and len(n) > 1:
            n = n[:-1]
            yield n
        else:
            break


def _lookup_norm(n: str, depth: int = 0) -> str | None:
    if not n:
        return None
    for v in _variants(n):
        if v in LEXICON:
            return LEXICON[v]
    # doubled SFX: ドキドキ, ピシューンヒシューン (rendaku: first char differs), わんわん
    if depth == 0 and len(n) >= 4 and len(n) % 2 == 0:
        half = len(n) // 2
        a, b = n[:half], n[half:]
        if a == b or (len(a) > 1 and a[1:] == b[1:]):
            base = _lookup_norm(a, depth + 1)
            if base:
                core = base.rstrip(".!…")
                return f"{core} {core}"
    return None


def lookup_sfx(text: str) -> str | None:
    """Return a lettered English SFX for a Japanese SFX string, or None if unknown."""
    n = _normalise(text)
    if not n:
        return None
    return _lookup_norm(n)


# ---------------------------------------------------------------------------
# Lettering
# ---------------------------------------------------------------------------
def _fit_lines(lines: list[str], avail_w: float, avail_h: float, font_path: str,
               min_size: int = 5, max_size: int = 150, spacing: float = 1.05):
    """Largest font size at which all `lines` fit (single or stacked)."""
    for size in range(int(max_size), min_size - 1, -1):
        font = ImageFont.truetype(font_path, size)
        widths, heights = [], []
        for ln in lines:
            l, t, r, b = font.getbbox(ln)
            widths.append(r - l)
            heights.append(b - t)
        lh = size * spacing
        total_h = lh * (len(lines) - 1) + max(heights)
        if max(widths) <= avail_w and total_h <= avail_h:
            return size, font, lh
    font = ImageFont.truetype(font_path, min_size)
    return min_size, font, min_size * spacing


def _split_two_lines(text: str) -> list[str] | None:
    """Split `text` into 2 balanced word lines (None if a single word)."""
    words = text.split()
    if len(words) < 2:
        return None
    best = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
    return [" ".join(words[:best]), " ".join(words[best:])]


def _ink_for(img: Image.Image, box) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Fill + outline colours from the cleaned background under the box."""
    x1, y1, x2, y2 = [int(v) for v in box]
    crop = np.asarray(img.crop((x1, y1, x2, y2)).convert("L"), dtype=np.float32)
    mean = float(crop.mean()) if crop.size else 255.0
    if mean > 128:
        return (0, 0, 0), (255, 255, 255)
    return (255, 255, 255), (0, 0, 0)


def typeset_sfx(img: Image.Image, box, text: str, font_path: str = SFX_FONT,
                uppercase: bool = True, allow_grow: float = 1.15) -> dict:
    """Draw `text` as an in-place SFX inside `box` (it was erased from the clean plate).

    Single line, fitted to the box (may grow by `allow_grow` since English SFX often run wider
    than the Japanese kana). Vertical boxes (h > 1.3 w) get the text rotated 90° clockwise so
    it reads top-to-bottom like the original. Heavy outline for legibility over art.
    Returns info dict.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    bx1, by1, bx2, by2 = x1, y1, x2, y2
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    t = text.upper() if uppercase else text
    vertical = bh > 1.30 * bw

    # available text area (with a little overflow allowance)
    aw, ah = bw * allow_grow, bh * allow_grow
    if vertical:
        # rotated: text width maps to box height, text height maps to box width
        avail_w, avail_h = ah, aw
    else:
        avail_w, avail_h = aw, ah

    stroke_ratio = 0.10
    # leave room for the outline
    eff_w = avail_w / 1.06
    eff_h = avail_h / 1.06
    # candidate layouts: one line, or two balanced lines if that buys a bigger font
    candidates = [[t]]
    two = _split_two_lines(t)
    if two:
        candidates.append(two)
    best = None
    for cand in candidates:
        s, f, lh_ = _fit_lines(cand, eff_w, eff_h, font_path)
        score = (s, -len(cand))          # bigger font wins; ties go to fewer lines
        if best is None or score > best[0]:
            best = (score, s, f, lh_, cand)
    _, size, font, lh_, lines = best
    sw = max(1, int(round(size * stroke_ratio)))

    fill, stroke_fill = _ink_for(img, (x1, y1, x2, y2))

    pad = sw + 4
    widths = [font.getbbox(ln)[2] - font.getbbox(ln)[0] for ln in lines]
    lw = int(max(widths) + 2 * pad)
    lh = int(lh_ * (len(lines) - 1) + size + 2 * pad)
    layer = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    y = lh / 2.0 - lh_ * (len(lines) - 1) / 2.0
    for ln in lines:
        d.text((lw / 2.0, y), ln, font=font, fill=fill + (255,), anchor="mm",
               stroke_width=sw, stroke_fill=stroke_fill + (255,))
        y += lh_
    if vertical:
        layer = layer.rotate(-90, expand=True)
    cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
    img.paste(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)), layer)
    return {
        "font_size": size,
        "lines": lines,
        "vertical": vertical,
        "stroke": sw,
        "fill": "#%02x%02x%02x" % fill,
        "stroke_fill": "#%02x%02x%02x" % stroke_fill,
        "sfx": True,
    }
