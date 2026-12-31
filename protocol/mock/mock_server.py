#!/usr/bin/env python3
"""Sumi protocol v1 reference mock server (stdlib only; Pillow optional).

Implements every endpoint of docs/PROTOCOL.md with a fake, timed pipeline:

    python protocol/mock/mock_server.py --port 5031 --token dev --delay 0.25

Prints `LISTENING http://HOST:PORT` once bound (port 0 = ephemeral).
Mock-only behaviour (fake content, flags, error injection) is listed in protocol/README.md.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import io
import json
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "schema"))
from minischema import Validator  # noqa: E402

try:
    from PIL import Image, ImageDraw

    HAVE_PIL = True
except ImportError:  # pragma: no cover - exercised with --no-pil
    HAVE_PIL = False

PROTOCOL = 1
SERVER = "sumi-mock 0.2.0"
ENGINE_VERSION = "mock-1"
# Run order (PROTOCOL.md "Stages"): translate before inpaint, so only translated blocks are erased.
STAGES = ["detect", "ocr", "translate", "inpaint", "letter", "sfx"]
# Requesting a stage adds its dependencies (PROTOCOL.md "Stages").
DEPS = {
    "detect": [], "ocr": ["detect"], "translate": ["ocr"], "inpaint": ["detect"],
    "letter": ["translate", "inpaint"], "sfx": ["translate", "inpaint"],
}
TERMINAL = ("done", "failed", "cancelled")
RETRYABLE = {
    "unauthorized": False, "bad_request": False, "not_found": False, "blob_missing": True,
    "hash_mismatch": True, "too_large": False, "unsupported_image": False, "fetch_forbidden": False,
    "fetch_bad_image": False, "fetch_timeout": True, "busy": True, "cancelled": True, "internal": True,
}
# PROTOCOL.md "Errors". cancelled and fetch_* only reach clients inside job state / SSE 'failed'.
HTTP_STATUS = {
    "unauthorized": 401, "bad_request": 400, "not_found": 404, "blob_missing": 409, "hash_mismatch": 400,
    "too_large": 413, "unsupported_image": 415, "fetch_forbidden": 502, "fetch_bad_image": 502,
    "fetch_timeout": 504, "busy": 503, "cancelled": 409, "internal": 500,
}
INLINE_MAX = 256 * 1024
SHA_RE_LEN = 64
HEX = set("0123456789abcdef")


def is_sha(s: str) -> bool:
    return len(s) == SHA_RE_LEN and set(s) <= HEX


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def stage_closure(given) -> list:
    """Requested stages plus their dependencies, in run order."""
    need, todo = set(), list(given)
    while todo:
        s = todo.pop()
        if s not in need:
            need.add(s)
            todo += DEPS[s]
    return [s for s in STAGES if s in need]


# ---------------------------------------------------------------- images (stdlib)

def png_bytes(w: int, h: int, rgb) -> bytes:
    stride = w * 3
    raw = b"".join(b"\x00" + bytes(rgb[y * stride:(y + 1) * stride]) for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


class Canvas:
    """RGB pixel buffer with solid fills; enough to fake plates and lettering."""

    def __init__(self, w: int, h: int, color=(128, 128, 128)):
        self.w, self.h = w, h
        self.px = bytearray(bytes(color) * (w * h))

    def fill(self, x, y, w, h, color):
        x0, y0, x1, y1 = max(0, x), max(0, y), min(self.w, x + w), min(self.h, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        row = bytes(color) * (x1 - x0)
        for yy in range(y0, y1):
            o = (yy * self.w + x0) * 3
            self.px[o:o + len(row)] = row

    def frame(self, x, y, w, h, color, t=3):
        self.fill(x, y, w, t, color)
        self.fill(x, y + h - t, w, t, color)
        self.fill(x, y, t, h, color)
        self.fill(x + w - t, y, t, h, color)

    def paste(self, other: "Canvas", x: int, y: int):
        for yy in range(other.h):
            ty = y + yy
            if not 0 <= ty < self.h:
                continue
            src = other.px[yy * other.w * 3:(yy + 1) * other.w * 3]
            n = min(other.w, self.w - x)
            if n <= 0:
                return
            o = (ty * self.w + x) * 3
            self.px[o:o + n * 3] = src[:n * 3]

    def png(self) -> bytes:
        return png_bytes(self.w, self.h, self.px)


def image_size(b: bytes):
    """(w, h) from PNG/GIF/WebP/JPEG headers, else None."""
    if b[:8] == b"\x89PNG\r\n\x1a\n" and b[12:16] == b"IHDR":
        return struct.unpack(">II", b[16:24])
    if b[:6] in (b"GIF87a", b"GIF89a"):
        return struct.unpack("<HH", b[6:10])
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        fmt = b[12:16]
        if fmt == b"VP8 " and len(b) >= 30:
            w, h = struct.unpack("<HH", b[26:30])
            return w & 0x3FFF, h & 0x3FFF
        if fmt == b"VP8L" and len(b) >= 25:
            bits = int.from_bytes(b[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if fmt == b"VP8X" and len(b) >= 30:
            return int.from_bytes(b[24:27], "little") + 1, int.from_bytes(b[27:30], "little") + 1
        return None
    if b[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(b):
            if b[i] != 0xFF:
                i += 1
                continue
            m = b[i + 1]
            if m == 0xFF:
                i += 1
                continue
            if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
                i += 2
                continue
            seg = struct.unpack(">H", b[i + 2:i + 4])[0]
            if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack(">HH", b[i + 5:i + 9])
                return w, h
            i += 2 + seg
    return None


def mime_of(b: bytes) -> str:
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if b[:2] == b"\xff\xd8":
        return "image/jpeg"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "image/webp"
    if b[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "application/octet-stream"


def encode(canvas: Canvas, fmt: str, quality: int) -> bytes:
    """Requested format with Pillow; PNG without it (documented fallback)."""
    if not HAVE_PIL or fmt == "png":
        return canvas.png()
    img = Image.frombytes("RGB", (canvas.w, canvas.h), bytes(canvas.px))
    out = io.BytesIO()
    img.save(out, format="JPEG" if fmt == "jpeg" else "WEBP", quality=quality)
    return out.getvalue()


# ---------------------------------------------------------------- fake page content

BLOCK_SPECS = [
    # kind, fx, fy, fw, fh, source, translation, fill, border
    ("dialogue", 0.62, 0.06, 0.28, 0.22, "こんにちは！", "Hello!", (205, 230, 255), (30, 60, 160)),
    ("caption", 0.06, 0.05, 0.30, 0.10, "そのころ…", "Meanwhile...", (255, 245, 200), (160, 120, 0)),
    ("sfx", 0.20, 0.62, 0.30, 0.18, "ドドド", "RUMBLE", (255, 205, 175), (200, 60, 0)),
]


def fake_blocks(w: int, h: int) -> list[dict]:
    out = []
    for i, (kind, fx, fy, fw, fh, *_rest) in enumerate(BLOCK_SPECS):
        x, y = int(w * fx), int(h * fy)
        bw, bh = max(8, int(w * fw)), max(8, int(h * fh))
        bw, bh = min(bw, w - x), min(bh, h - y)
        b = {"id": i, "kind": kind, "rect": [x, y, bw, bh]}
        if kind == "sfx":
            b["polygon"] = [[x, y + bh // 4], [x + bw, y], [x + bw, y + bh], [x, y + bh * 3 // 4]]
        out.append(b)
    return out


def patch_canvas(block: dict, layer: str) -> Canvas:
    _, _, w, h = block["rect"]
    spec = BLOCK_SPECS[block["id"] % len(BLOCK_SPECS)]
    if layer == "plate":
        return Canvas(w, h, (255, 255, 255))
    c = Canvas(w, h, spec[7])
    c.frame(0, 0, w, h, spec[8], t=max(1, min(4, w // 8, h // 8)))
    # a few "text lines"
    lines = max(1, min(4, h // 24))
    for n in range(lines):
        ly = (n + 1) * h // (lines + 1)
        c.fill(w // 6, ly, w * 2 // 3, max(1, h // 30), spec[8])
    return c


# ---------------------------------------------------------------- state

class ApiError(Exception):
    def __init__(self, code: str, message: str, stage=None, headers=None):
        super().__init__(message)
        self.code, self.message, self.stage, self.headers = code, message, stage, headers or {}


def error_obj(code: str, message: str, stage, request_id: str) -> dict:
    return {"code": code, "message": message, "stage": stage, "retryable": RETRYABLE[code], "request_id": request_id}


class Abort(Exception):
    pass


class Job:
    def __init__(self, job_id: str, image_sha, size, opts: dict):
        self.id, self.image_sha, self.opts = job_id, image_sha, opts
        self.size = list(size) if size else None
        self.position = None
        self.depth = None
        self.url = None          # server fetch: source URL (request headers are never stored)
        self.forward = None      # server fetch resolved to an already known image job
        self.force = False       # server fetch: force the image job once fetched
        self.watch_until = 0.0   # priority "stream" hint
        self.gen = 0
        self.seq_enqueued = 0
        self.refs = 0
        self.subscribers = 0
        self.reset("")

    def reset(self, request_id: str):
        self.gen += 1
        self.state, self.stage, self.queue_position = "queued", None, None
        self.blocks: list[dict] = []
        self.patches: list[dict] = []
        self.canvases: list[tuple[list, Canvas]] = []
        self.result = None
        self.error = None
        self.context_used = None
        self.partial = False     # done, but some lines were left untranslated: never reused
        self.events: list[tuple[str, dict]] = []
        self.request_id = request_id

    def view(self) -> dict:
        v = {
            "id": self.id, "state": self.state, "stage": self.stage, "queue_position": self.queue_position,
            "size": self.size, "result": self.result, "error": self.error,
        }
        if self.context_used is not None:
            v["context_used"] = self.context_used
        if self.partial:
            v["partial"] = True
        return v

    def done_data(self) -> dict:
        return {"result": self.result, "partial": True} if self.partial else {"result": self.result}

    def snapshot(self) -> dict:
        return {
            "state": self.state, "stage": self.stage, "queue_position": self.queue_position, "size": self.size,
            "blocks": json.loads(json.dumps(self.blocks)), "patches": list(self.patches),
        }


class Mock:
    def __init__(self, args):
        self.args = args
        self.cond = threading.Condition()
        self.blobs: dict[str, bytes] = {}
        self.jobs: dict[str, Job] = {}      # image job id -> job
        self.aliases: dict[str, Job] = {}   # server-fetch (URL) job id -> fetch job
        self.pending: list[Job] = []
        self.enqueue_counter = 0
        # cross-page index: (series, chapter_key, page) -> job id; (series, chapter_key) -> chapter
        self.page_index: dict[tuple, str] = {}
        self.chapters: dict[tuple, float] = {}
        self.validator = Validator.load()            # incoming requests: lenient (forward-compatible)
        self.strict = Validator.load(strict=True)    # --self-check of our own output: strict
        self.info = {
            "protocol": PROTOCOL,
            "server": SERVER,
            "device": args.device,
            "languages": {"source": ["ja", "zh", "ko", "en"], "target": ["en", "es", "fr", "de", "pt-BR", "id"]},
            "formats": ["webp", "jpeg", "png"],
            "stages": list(STAGES),
            "defaults": {"source_lang": "auto", "target_lang": "en", "format": "webp", "quality": 95,
                         "instructions": "", "vision": False},
            "server_fetch": not args.no_server_fetch,
            "context": {"default_depth": 1, "max_depth": 8, "kinds": list(args.context_kinds),
                        "lookahead": 0, "batch": 1, "wait_ms": 0},
            "models": {"ocr": ["charspot-v2-base*", "hayai-v2.7"], "inpaint": ["lama-ogkalu*", "lama-liiesl-int8"]},
            "max_upload_bytes": args.max_upload,
            "max_wait_s": args.wait_max,
            "max_inline_bytes": INLINE_MAX,
        }
        for _ in range(args.workers):
            threading.Thread(target=self.worker, daemon=True).start()

    # ---- self-check of outgoing payloads
    def check(self, value, definition: str):
        if self.args.self_check:
            errs = self.strict.errors(value, definition)
            if errs:
                print(f"SELF-CHECK {definition}: {errs[:3]}", file=sys.stderr, flush=True)

    # ---- lookup (call with self.cond held)
    @staticmethod
    def resolve(job: Job) -> Job:
        while job.forward is not None:
            job = job.forward
        return job

    def lookup(self, job_id: str):
        job = self.jobs.get(job_id) or self.aliases.get(job_id)
        return self.resolve(job) if job else None

    # ---- events (call with self.cond held)
    def emit(self, job: Job, name: str, data: dict):
        self.check({"event": name, "data": data}, "sse_event")
        job.events.append((name, data))
        self.cond.notify_all()

    @staticmethod
    def terminal_event(job: Job):
        if job.state == "done":
            return ("done", job.done_data())
        if job.state in ("failed", "cancelled"):
            return ("failed", {"error": job.error})
        return None

    def order_key(self, j: Job):
        watched = j.subscribers > 0 or j.watch_until > time.monotonic()
        return (0 if watched else 1, j.seq_enqueued)

    def requeue_positions(self):
        self.pending.sort(key=self.order_key)
        for i, j in enumerate(self.pending):
            if j.queue_position != i + 1:
                j.queue_position = i + 1
                self.emit(j, "stage", {"stage": j.stage, "queue_position": i + 1})

    def admit(self):
        if self.args.busy or len(self.pending) >= self.args.queue_max:
            raise ApiError("busy", "queue full", headers={"Retry-After": str(self.args.retry_after)})

    def enqueue(self, job: Job, request_id: str, reset: bool = True):
        """(Re)start a run. A job that is already waiting keeps its place in the queue."""
        if reset:
            job.reset(request_id)  # new gen: a running worker aborts, open streams re-snapshot
        if job not in self.pending:
            self.enqueue_counter += 1
            job.seq_enqueued = self.enqueue_counter
            self.pending.append(job)
        job.queue_position = None
        self.requeue_positions()
        self.cond.notify_all()

    # ---- worker
    def worker(self):
        while True:
            with self.cond:
                while not self.pending:
                    self.cond.wait()
                self.pending.sort(key=self.order_key)
                job = self.pending.pop(0)
                job.state, job.queue_position = "running", 0
                gen = job.gen
                self.requeue_positions()
                self.cond.notify_all()
            try:
                self.run(job, gen)
            except Abort:
                pass
            except ApiError as e:
                with self.cond:
                    if job.gen == gen and job.state not in TERMINAL:
                        self.fail(job, e.code, e.message, e.stage)
            except Exception as e:  # mock bug -> internal, like the real server
                with self.cond:
                    if job.gen == gen and job.state not in TERMINAL:
                        self.fail(job, "internal", f"{type(e).__name__}: {e}", job.stage)

    def fail(self, job: Job, code: str, message: str, stage, state: str = "failed"):
        job.state, job.queue_position = state, None
        job.error = error_obj(code, message, stage, job.request_id or uuid.uuid4().hex)
        if job in self.pending:
            self.pending.remove(job)
        self.emit(job, "failed", {"error": job.error})

    def pause(self, job: Job, gen: int, seconds: float):
        deadline = time.monotonic() + seconds
        with self.cond:
            while True:
                if job.gen != gen or job.state in TERMINAL:
                    raise Abort()
                left = deadline - time.monotonic()
                if left <= 0:
                    return
                self.cond.wait(left)

    def run(self, job: Job, gen: int):
        a = self.args
        stages = job.opts["stages"]
        w, h = job.size

        def live():
            if job.gen != gen or job.state in TERMINAL:
                raise Abort()

        def stage(name: str):
            # 'stage' is sent when the stage STARTS; the pause is its work
            with self.cond:
                live()
                if a.fail_stage == name:
                    raise ApiError(a.fail_code, f"injected failure at {name}", stage=name)
                job.stage = name
                self.emit(job, "stage", {"stage": name, "queue_position": 0})
            self.pause(job, gen, a.delay)

        def finish(mutate):
            # blocks go out as soon as a stage's result exists, before the next stage starts
            with self.cond:
                live()
                mutate()
                self.emit(job, "blocks", {"blocks": json.loads(json.dumps(job.blocks))})

        def detected():
            job.blocks = fake_blocks(w, h)

        def ocred():
            for b in job.blocks:
                b["source"] = BLOCK_SPECS[b["id"]][5]

        def translated_():
            job.context_used = self.context_for(job)
            for b in job.blocks:
                if "source" in b:
                    b["translation"] = BLOCK_SPECS[b["id"]][6]

        if "detect" in stages:
            stage("detect")
            finish(detected)
        if "ocr" in stages:
            stage("ocr")
            finish(ocred)
        if "translate" in stages:
            stage("translate")
            finish(translated_)

        translated = [b for b in job.blocks if "translation" in b]
        # without translate, inpaint erases every detected block (text-removal mode)
        erase = translated if "translate" in stages else list(job.blocks)

        def patch(block: dict, layer: str):
            self.pause(job, gen, a.patch_delay)
            c = patch_canvas(block, layer)
            data = encode(c, job.opts["format"], job.opts["quality"])
            blob = sha256(data)
            with self.cond:
                live()
                self.blobs[blob] = data
                p = {"seq": len(job.patches), "rect": list(block["rect"]), "layer": layer, "blob": blob}
                job.patches.append(p)
                job.canvases.append((block["rect"], c))
                self.emit(job, "patch", p)

        if "inpaint" in stages:
            stage("inpaint")
            for b in erase:
                if b["kind"] != "sfx" or "sfx" in stages:
                    patch(b, "plate")
        if "letter" in stages:
            stage("letter")
            for b in translated:
                if b["kind"] != "sfx":
                    patch(b, "text")
        if "sfx" in stages:
            stage("sfx")
            for b in translated:
                if b["kind"] == "sfx":
                    patch(b, "sfx")

        data = self.render_result(job)
        blob = sha256(data)
        with self.cond:
            live()
            self.blobs[blob] = data
            job.state, job.result, job.queue_position = "done", blob, None
            job.partial = bool(a.partial and "translate" in stages)
            self.emit(job, "done", job.done_data())

    def render_result(self, job: Job) -> bytes:
        fmt, q = job.opts["format"], job.opts["quality"]
        src = self.blobs.get(job.image_sha, b"")
        if HAVE_PIL:
            try:
                img = Image.open(io.BytesIO(src)).convert("RGB")
            except Exception:
                img = Image.new("RGB", tuple(job.size), (128, 128, 128))
            for rect, c in job.canvases:
                img.paste(Image.frombytes("RGB", (c.w, c.h), bytes(c.px)), (rect[0], rect[1]))
            if job.opts["debug_boxes"]:
                d = ImageDraw.Draw(img)
                for b in job.blocks:
                    x, y, bw, bh = b["rect"]
                    d.rectangle([x, y, x + bw - 1, y + bh - 1], outline=(255, 0, 255), width=3)
            out = io.BytesIO()
            if fmt == "png":
                img.save(out, format="PNG")
            else:
                img.save(out, format="JPEG" if fmt == "jpeg" else "WEBP", quality=q)
            return out.getvalue()
        canvas = Canvas(job.size[0], job.size[1])
        for rect, c in job.canvases:
            canvas.paste(c, rect[0], rect[1])
        if job.opts["debug_boxes"]:
            for b in job.blocks:
                canvas.frame(*b["rect"], (255, 0, 255))
        return canvas.png()

    # ---- cross-page context (PROTOCOL.md "Cross-page context"); call with cond held
    def index_position(self, job: Job, pos: dict):
        key = (pos["series"], pos["chapter_key"])
        self.chapters[key] = pos["chapter"]
        self.page_index[(pos["series"], pos["chapter_key"], pos["page"])] = job.id

    def previous_of(self, series: str, chapter: float, chapter_key: str, page: int):
        if page > 0:
            return chapter, chapter_key, page - 1
        if chapter < 0:
            return None
        lower = [(ch, k) for (s, k), ch in self.chapters.items() if s == series and 0 <= ch < chapter]
        if not lower:
            return None
        best = max(ch for ch, _ in lower)
        # several uploads of one chapter number: the one with the most indexed pages, then key order
        keys = sorted(k for ch, k in lower if ch == best)
        key = max(keys, key=lambda k: sum(1 for (s, kk, _p) in self.page_index if s == series and kk == k))
        pages = [p for (s, kk, p) in self.page_index if s == series and kk == key]
        return best, key, max(pages)

    def context_for(self, job: Job) -> list:
        pos = job.position
        cfg = self.info["context"]
        depth = job.depth if job.depth is not None else cfg["default_depth"]
        if not pos or depth <= 0:
            return []
        out, cur = [], (pos["chapter"], pos["chapter_key"], pos["page"])
        for _ in range(depth):
            cur = self.previous_of(pos["series"], *cur)
            if cur is None:
                break
            other = self.jobs.get(self.page_index.get((pos["series"], cur[1], cur[2]), ""))
            if other is None or other is job:
                continue
            if "translation" in cfg["kinds"] and any("translation" in b for b in other.blocks):
                kind = "translation"
            elif any("source" in b for b in other.blocks):
                kind = "source"
            else:
                continue  # never seen / not OCR'd yet -> skipped (context_wait_ms = 0: no waiting)
            out.append({"chapter": cur[0], "page": cur[2], "kind": kind})
        return out

    # ---- job creation
    def canonical_options(self, o: dict) -> dict:
        d = self.info["defaults"]
        given = o.get("stages")
        opts = {
            "source_lang": o.get("source_lang", d["source_lang"]),
            "target_lang": o.get("target_lang", d["target_lang"]),
            "stages": list(STAGES) if given is None else stage_closure(given),
            "format": o.get("format", d["format"]),
            "quality": o.get("quality", d["quality"]),
            "debug_boxes": bool(o.get("debug_boxes", False)),
            "instructions": o.get("instructions", d.get("instructions", "")),
            "vision": o.get("vision", d.get("vision", False)),
        }
        if opts["instructions"] is None:
            opts["instructions"] = d.get("instructions", "")
        if not isinstance(opts["instructions"], str):
            raise ApiError("bad_request", "options.instructions must be a string")
        opts["instructions"] = opts["instructions"].strip()
        if len(opts["instructions"]) > 2000:
            raise ApiError("bad_request", "options.instructions is longer than 2000 characters")
        if opts["vision"] is None:
            opts["vision"] = d.get("vision", False)
        if not isinstance(opts["vision"], bool):
            raise ApiError("bad_request", "options.vision must be a boolean")
        langs = self.info["languages"]
        if opts["source_lang"] != "auto" and opts["source_lang"] not in langs["source"]:
            raise ApiError("bad_request", f"unsupported source_lang {opts['source_lang']}")
        if opts["target_lang"] not in langs["target"]:
            raise ApiError("bad_request", f"unsupported target_lang {opts['target_lang']}")
        return opts

    @staticmethod
    def canon(opts: dict) -> str:
        return json.dumps(opts, sort_keys=True, separators=(",", ":"))

    def job_id(self, image_sha: str, opts: dict) -> str:
        return sha256(f"{image_sha}\n{self.canon(opts)}\n{ENGINE_VERSION}".encode())

    def url_job_id(self, url: str, opts: dict) -> str:
        return sha256(f"url\n{url}\n{self.canon(opts)}\n{ENGINE_VERSION}".encode())

    def fetch(self, url: str, headers: dict) -> bytes:
        a = self.args
        if a.fail_fetch:
            raise ApiError(f"fetch_{a.fail_fetch}", f"injected fetch failure ({a.fail_fetch})", stage="fetch")
        req = urllib.request.Request(url, headers=headers)  # headers used once, never stored/logged
        try:
            with urllib.request.urlopen(req, timeout=a.fetch_timeout) as r:
                data = r.read(a.max_upload + 1)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                raise ApiError("fetch_forbidden", f"source answered HTTP {e.code}", stage="fetch")
            raise ApiError("fetch_timeout", f"source answered HTTP {e.code} (transient)", stage="fetch")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ApiError("fetch_timeout", f"fetch failed: {getattr(e, 'reason', e)}", stage="fetch")
        if len(data) > a.max_upload:
            raise ApiError("too_large", "fetched image exceeds max_upload_bytes", stage="fetch")
        if image_size(data) is None:
            raise ApiError("fetch_bad_image", "fetched bytes are not a decodable image", stage="fetch")
        return data

    @staticmethod
    def apply_ctx(job: Job, ctx: dict):
        if "position" in ctx:
            job.position = ctx["position"]
        if "depth" in ctx:
            job.depth = ctx["depth"]

    def hold_priority(self, job: Job, stream: bool):
        if stream:
            job.watch_until = time.monotonic() + self.args.priority_hold
            self.requeue_positions()

    def create_job(self, body: dict, request_id: str):
        errs = self.validator.errors(body, "job_create_request")
        if errs:
            raise ApiError("bad_request", "; ".join(errs[:3]))
        if not self.info["server_fetch"] and "url" in body["image"]:
            raise ApiError("bad_request", "server_fetch is disabled on this server")
        opts = self.canonical_options(body.get("options", {}))
        ctx = body.get("context", {})
        depth = ctx.get("depth")
        if depth is not None and depth > self.info["context"]["max_depth"]:
            raise ApiError("bad_request", f"context.depth {depth} > max_depth")
        force = bool(body.get("force"))
        stream = body.get("priority") == "stream"
        if "url" in body["image"]:
            return self.create_url_job(body["image"], opts, ctx, force, stream, request_id)
        image_sha = body["image"]["sha256"]
        with self.cond:
            data = self.blobs.get(image_sha)
        if data is None:
            raise ApiError("blob_missing", f"blob {image_sha} not uploaded")
        size = image_size(data)
        if size is None or size[0] < 1 or size[1] < 1:
            raise ApiError("unsupported_image", "not a PNG/JPEG/WebP/GIF image")
        with self.cond:
            return self.post_job(self.job_id(image_sha, opts), image_sha, size, opts, ctx, force, stream, request_id)

    def post_job(self, job_id, image_sha, size, opts, ctx, force, stream, request_id):
        """POST on an image job (cond held). refs = POSTs of the current run; SSE streams don't count."""
        job = self.jobs.get(job_id)
        created = job is None
        if created:
            self.admit()
            job = Job(job_id, image_sha, size, opts)
            self.jobs[job_id] = job
            self.apply_ctx(job, ctx)
            self.enqueue(job, request_id)
            job.refs = 1
        else:
            self.apply_ctx(job, ctx)
            if job.state in ("failed", "cancelled") or ((force or job.partial) and job.state == "done"):
                self.admit()
                self.enqueue(job, request_id)
                job.refs = 1
            elif force:  # queued or running: restart now, other clients keep their refs
                if job not in self.pending:
                    self.admit()
                self.enqueue(job, request_id)
                job.refs += 1
            elif job.state != "done":
                job.refs += 1
        self.hold_priority(job, stream)
        if job.position:
            self.index_position(job, job.position)
        return (201 if created else 200), {"id": job.id, "state": job.state, "result": job.result}

    def create_url_job(self, image: dict, opts, ctx, force, stream, request_id):
        """Server fetch: answer at once with the URL job id; the fetch runs as the job's first stage."""
        url = image["url"]
        url_id = self.url_job_id(url, opts)
        with self.cond:
            fj = self.aliases.get(url_id)
            if fj is not None and (fj.image_sha is not None or fj.forward is not None):
                t = self.resolve(fj)  # already fetched: same as a POST by hash, no second download
                return self.post_job(t.id, t.image_sha, t.size, opts, ctx, force, stream, request_id)
            if fj is not None and fj.state not in TERMINAL:  # fetch in progress: join it
                fj.refs += 1
                fj.force = fj.force or force
                self.apply_ctx(fj, ctx)
                self.hold_priority(fj, stream)
                return 200, {"id": url_id, "state": fj.state, "result": None}
            self.admit()
            created = fj is None
            fj = Job(url_id, None, None, opts)
            fj.url, fj.force, fj.refs, fj.request_id = url, force, 1, request_id
            fj.state, fj.stage = "running", "fetch"
            self.apply_ctx(fj, ctx)
            if stream:
                fj.watch_until = time.monotonic() + self.args.priority_hold
            self.aliases[url_id] = fj
            self.emit(fj, "stage", {"stage": "fetch", "queue_position": None})
        threading.Thread(target=self.fetch_run, args=(fj, image.get("headers", {})), daemon=True).start()
        return (201 if created else 200), {"id": url_id, "state": "running", "result": None}

    def fetch_run(self, fj: Job, headers: dict):
        try:
            data = self.fetch(fj.url, headers)
        except ApiError as e:
            with self.cond:
                if fj.state not in TERMINAL:
                    self.fail(fj, e.code, e.message, "fetch")
            return
        size = image_size(data)
        image_sha = sha256(data)
        with self.cond:
            self.blobs.setdefault(image_sha, data)
            if fj.state in TERMINAL:  # cancelled while fetching
                return
            real = self.job_id(image_sha, fj.opts)
            target = self.jobs.get(real)
            if target is None:  # first sight of this image: the fetch job becomes the image job
                fj.id, fj.image_sha, fj.size, fj.state = real, image_sha, list(size), "queued"
                self.jobs[real] = fj
                self.enqueue(fj, fj.request_id, reset=False)  # keep events: open streams just continue
            else:  # image already known (upload or another URL): follow it
                fj.forward = target
                if target.state in ("failed", "cancelled") or ((fj.force or target.partial) and target.state == "done"):
                    self.enqueue(target, fj.request_id)
                    target.refs = fj.refs
                elif fj.force:
                    self.enqueue(target, fj.request_id)
                    target.refs += fj.refs
                elif target.state != "done":
                    target.refs += fj.refs
                if fj.position is not None:
                    target.position = fj.position
                if fj.depth is not None:
                    target.depth = fj.depth
                target.watch_until = max(target.watch_until, fj.watch_until)
                self.requeue_positions()
                self.cond.notify_all()
            job = self.resolve(fj)
            if job.position:
                self.index_position(job, job.position)

    def cancel(self, job: Job, request_id: str) -> dict:
        with self.cond:
            job = self.resolve(job)
            if job.state not in TERMINAL:
                job.refs = max(0, job.refs - 1)
                if job.refs == 0:
                    job.request_id = request_id
                    self.fail(job, "cancelled", "cancelled by client", job.stage, state="cancelled")
                    self.requeue_positions()
            return job.view()


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive by default
    server_version = "sumi-mock/0.2"
    mock: Mock

    def log_message(self, fmt, *args):
        if not self.mock.args.quiet:
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    # ---- helpers
    def send(self, status: int, body: bytes = b"", ctype: str | None = None, headers: dict | None = None):
        self.send_response(status)
        if ctype:
            self.send_header("Content-Type", ctype)
        self.send_header("X-Request-Id", self.request_id)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def send_json(self, status: int, obj, definition: str | None = None, headers=None):
        if definition:
            self.mock.check(obj, definition)
        self.send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", headers)

    def send_err(self, e: ApiError):
        err = error_obj(e.code, e.message, e.stage, self.request_id)
        self.send_json(HTTP_STATUS[e.code], err, "error", e.headers)

    def read_json(self) -> dict:
        n = self.content_length()
        if n > 1 << 20:
            raise ApiError("bad_request", "JSON body too large")
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ApiError("bad_request", f"invalid JSON: {e}")
        if not isinstance(body, dict):
            raise ApiError("bad_request", "body must be a JSON object")
        return body

    def content_length(self) -> int:
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise ApiError("bad_request", "chunked bodies are not supported; send Content-Length")
        try:
            return int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ApiError("bad_request", "bad Content-Length")

    def authorized(self) -> bool:
        got = self.headers.get("Authorization", "")
        want = f"Bearer {self.mock.args.token}"
        return hmac.compare_digest(got.encode(), want.encode())

    # ---- dispatch
    def handle_any(self):
        self.request_id = uuid.uuid4().hex
        try:
            if not self.authorized():
                # drain any body so keep-alive stays in sync
                if self.command in ("PUT", "POST"):
                    n = int(self.headers.get("Content-Length", "0") or 0)
                    if n <= self.mock.args.max_upload:
                        self.rfile.read(n)
                    else:
                        self.close_connection = True
                raise ApiError("unauthorized", "missing or wrong bearer token",
                               headers={"WWW-Authenticate": 'Bearer realm="sumi"'})
            url = urlsplit(self.path)
            parts = [p for p in url.path.split("/") if p]
            query = parse_qs(url.query)
            if parts[:1] != ["v1"]:
                raise ApiError("not_found", f"no route {url.path}")
            route = parts[1:]
            if route == ["info"] and self.command == "GET":
                return self.send_json(200, self.mock.info, "info")
            if len(route) == 2 and route[0] == "blobs" and self.command in ("HEAD", "PUT", "GET"):
                return self.blob(route[1])
            if route == ["jobs"] and self.command == "POST":
                status, resp = self.mock.create_job(self.read_json(), self.request_id)
                return self.send_json(status, resp, "job_create_response")
            if len(route) == 2 and route[0] == "jobs" and self.command in ("GET", "DELETE"):
                job = self.job(route[1])
                if self.command == "DELETE":
                    return self.send_json(200, self.mock.cancel(job, self.request_id), "job_state")
                return self.job_state(job, query)
            if len(route) == 3 and route[0] == "jobs" and route[2] == "events" and self.command == "GET":
                return self.events(self.job(route[1]), query)
            raise ApiError("not_found", f"no route {self.command} {url.path}")
        except ApiError as e:
            if self.command == "HEAD":
                return self.send(HTTP_STATUS[e.code], headers=e.headers)
            self.send_err(e)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception as e:  # pragma: no cover
            self.send_err(ApiError("internal", f"{type(e).__name__}: {e}"))

    do_GET = do_HEAD = do_PUT = do_POST = do_DELETE = handle_any

    def job(self, job_id: str) -> Job:
        with self.mock.cond:
            job = self.mock.lookup(job_id)
        if job is None:
            raise ApiError("not_found", f"unknown job {job_id}")
        return job

    # ---- blobs
    def blob(self, digest: str):
        m = self.mock
        if not is_sha(digest):
            if self.command == "PUT":
                self.close_connection = True
            raise ApiError("bad_request", "blob name must be a lowercase hex sha256")
        if self.command == "PUT":
            n = self.content_length()
            if n > m.args.max_upload:
                self.close_connection = True  # don't read the body
                raise ApiError("too_large", f"{n} bytes > max_upload_bytes {m.args.max_upload}")
            data = self.rfile.read(n)
            if sha256(data) != digest:
                raise ApiError("hash_mismatch", "body sha256 does not match the URL")
            with m.cond:
                existed = digest in m.blobs
                m.blobs[digest] = data
            return self.send(200 if existed else 201)
        with m.cond:
            data = m.blobs.get(digest)
        if data is None:
            raise ApiError("not_found", f"blob {digest} not found")
        etag = f'"{digest}"'
        headers = {"ETag": etag, "Cache-Control": "public, max-age=31536000, immutable"}
        if self.headers.get("If-None-Match") == etag:
            return self.send(304, headers=headers)
        if self.command == "HEAD":
            self.send_response(200)
            self.send_header("X-Request-Id", self.request_id)
            self.send_header("Content-Type", mime_of(data))
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return None
        return self.send(200, data, mime_of(data), headers)

    # ---- job state + long-poll
    def job_state(self, job: Job, query: dict):
        m = self.mock
        wait = 0.0
        if "wait" in query:
            try:
                wait = float(query["wait"][0])
            except ValueError:
                raise ApiError("bad_request", "wait must be a number of seconds")
            if not wait >= 0:  # negative or NaN
                raise ApiError("bad_request", "wait must be >= 0")
            wait = min(wait, m.args.wait_max)  # clamped, not rejected
        deadline = time.monotonic() + wait
        with m.cond:
            while m.resolve(job).state not in TERMINAL:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                m.cond.wait(left)
            view = m.resolve(job).view()
        return self.send_json(200, view, "job_state")

    # ---- SSE
    def events(self, job: Job, query: dict):
        m = self.mock
        inline = 0
        if "inline" in query:
            try:
                inline = int(query["inline"][0])
            except ValueError:
                raise ApiError("bad_request", "inline must be a byte count")
            if inline < 0:
                raise ApiError("bad_request", "inline must be >= 0")
            inline = min(inline, INLINE_MAX)
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Request-Id", self.request_id)
        self.send_header("Connection", "close")
        self.end_headers()

        last_write = [time.monotonic()]

        def write(raw: str):
            self.wfile.write(raw.encode("utf-8"))
            self.wfile.flush()
            last_write[0] = time.monotonic()

        def with_data(p: dict) -> dict:
            if inline:
                with m.cond:
                    b = m.blobs.get(p["blob"])
                if b is not None and len(b) <= inline:
                    return {**p, "data": base64.b64encode(b).decode("ascii")}
            return p

        def event(name: str, data: dict):
            if name == "patch":
                data = with_data(data)
            elif name == "snapshot":
                data = {**data, "patches": [with_data(p) for p in data["patches"]]}
            m.check({"event": name, "data": data}, "sse_event")
            write(f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n")

        def attach(j: Job):  # cond held
            j.subscribers += 1
            m.requeue_positions()
            return j, j.snapshot(), len(j.events), j.gen, m.terminal_event(j)

        with m.cond:
            cur, snap, idx, gen, terminal = attach(m.resolve(job))
        try:
            event("snapshot", snap)
            if terminal:
                event(*terminal)
                return
            while True:
                with m.cond:
                    left = m.args.ping - (time.monotonic() - last_write[0])
                    if cur.forward is None and cur.gen == gen and len(cur.events) == idx and left > 0:
                        m.cond.wait(left)
                    if cur.forward is not None:  # server fetch resolved to a known job: follow it
                        cur.subscribers -= 1
                        cur, snap, idx, gen, terminal = attach(m.resolve(cur))
                        new = [("snapshot", snap)] + ([terminal] if terminal else [])
                    elif cur.gen != gen:  # forced re-run: start over like a reconnect
                        snap, idx, gen = cur.snapshot(), len(cur.events), cur.gen
                        new = [("snapshot", snap)]
                    else:
                        new = cur.events[idx:]
                        idx = len(cur.events)
                for name, data in new:
                    event(name, data)
                    if name in ("done", "failed"):
                        return
                if not new and time.monotonic() - last_write[0] >= m.args.ping:
                    write(": ping\n\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return
        finally:
            with m.cond:
                cur.subscribers -= 1
                m.requeue_positions()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5031, help="0 = pick a free port")
    p.add_argument("--token", default="sumi-dev-token")
    p.add_argument("--device", default="mock")
    p.add_argument("--delay", type=float, default=0.25, help="seconds per pipeline stage")
    p.add_argument("--patch-delay", type=float, default=None, help="seconds between patches (default --delay)")
    p.add_argument("--ping", type=float, default=15.0, help="SSE keep-alive comment interval")
    p.add_argument("--wait-max", type=int, default=60, help="cap for ?wait= (larger values are clamped)")
    p.add_argument("--workers", type=int, default=1, help="parallel fake-GPU workers")
    p.add_argument("--queue-max", type=int, default=64, help="queued jobs before 'busy'")
    p.add_argument("--retry-after", type=int, default=2)
    p.add_argument("--max-upload", type=int, default=50 * 1024 * 1024)
    p.add_argument("--fetch-timeout", type=float, default=10.0)
    p.add_argument("--no-server-fetch", action="store_true")
    p.add_argument("--context-kinds", default="source",
                   help="comma list for info.context.kinds (P1g default: source)")
    p.add_argument("--priority-hold", type=float, default=30.0,
                   help="seconds a priority=stream POST keeps a job at the front without a subscriber")
    p.add_argument("--busy", action="store_true", help="inject: every new job -> 503 busy")
    p.add_argument("--fail-fetch", choices=["forbidden", "bad_image", "timeout"], help="inject: server fetch fails")
    p.add_argument("--fail-stage", choices=STAGES, help="inject: jobs fail when reaching this stage")
    p.add_argument("--partial", action="store_true",
                   help="inject: translate jobs finish as partial (lines left untranslated; never reused)")
    p.add_argument("--fail-code", default="internal", choices=sorted(RETRYABLE), help="code for --fail-stage")
    p.add_argument("--self-check", action="store_true", help="validate outgoing JSON against the strict schema")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)
    if a.patch_delay is None:
        a.patch_delay = a.delay
    a.context_kinds = [k for k in a.context_kinds.split(",") if k]
    return a


def main(argv=None):
    args = parse_args(argv)
    Handler.mock = Mock(args)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    host, port = srv.server_address[:2]
    print(f"LISTENING http://{host}:{port} pillow={HAVE_PIL}", flush=True)
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()