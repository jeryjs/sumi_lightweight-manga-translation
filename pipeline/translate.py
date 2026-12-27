"""Stage 3 — translation.

Two backends, swappable:

  * ``local`` (default): fumetotranslate-manga-ja-translator — a 448 MB int8 ONNX
    encoder/decoder (ModernBERT-ja-310m + 4-layer decoder) translating JP -> EN with the
    whole page as context (page mode). Source: huggingface.co/fumetodev/fumetotranslate-manga-ja-translator
    (the beam-search/graph contract below is adapted from its reference run.py).
  * ``openai``: any OpenAI-compatible chat completions endpoint (cloud or local LLM).
    Configure via env MT_BASE_URL, MT_API_KEY, MT_MODEL (or pass explicitly).
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FUME_DIR = ROOT / "models" / "fume-translate"


# ---------------------------------------------------------------------------
# Local: fumetotranslate
# ---------------------------------------------------------------------------
class FumeTranslator:
    def __init__(self, model_dir: str | Path = FUME_DIR, threads: int = 4,
                 device: str | None = None):
        import sentencepiece as spm
        from tokenizers import Tokenizer

        from .ort_utils import make_session, session_device

        d = Path(model_dir) / "int8" if (Path(model_dir) / "int8").exists() else Path(model_dir)
        meta = json.load(open(d / "meta.json", encoding="utf-8"))
        self.c = meta["config"]
        self.max_body = meta.get("max_src", 128) - 2
        self.budget = meta.get("page", {}).get("window_tokens", 256)
        self.tok = Tokenizer.from_file(str(d / "tokenizer" / "tokenizer.json"))
        self.sp = spm.SentencePieceProcessor(model_file=str(d / "tokenizer" / "decoder-spm.model"))
        self.enc = make_session(d / "encoder.int8.onnx", device=device, threads=threads, stage="translate")
        self.dec = make_session(d / "decoder.int8.onnx", device=device, threads=threads, stage="translate")
        self.device = session_device(self.enc)
        self.L, self.H = self.c["dec_layers"], self.c["dec_heads"]
        self.dh = self.c["dec_dim"] // self.H
        self.cross_names = [f"cross_{kv}{i}" for i in range(self.L) for kv in "kv"]
        self.self_names = [f"self_{kv}{i}" for i in range(self.L) for kv in "kv"]
        ids = self.tok.encode("あ", add_special_tokens=True).ids
        self.bos_src, self.eos_src = ids[0], ids[-1]

    # windows of consecutive lines fitting the 256-token encoder budget
    @staticmethod
    def _windows(lens: list[int], budget: int):
        n = len(lens)
        cost = [x + 1 for x in lens]
        if 1 + sum(cost) <= budget:
            return [(0, n, 0, n)]
        out, i = [], 0
        while i < n:
            j, c = i, 0
            while j < n and (j == i or c + cost[j] <= budget // 2):
                c += cost[j]
                j += 1
            lo, hi, tot = i, j, c + 1
            grew = True
            while grew:
                grew = False
                if hi < n and tot + cost[hi] <= budget:
                    tot += cost[hi]
                    hi += 1
                    grew = True
                if lo > 0 and tot + cost[lo - 1] <= budget:
                    tot += cost[lo - 1]
                    lo -= 1
                    grew = True
            out.append((lo, hi, i, j))
            i = j
        return out

    def translate_page(self, lines: list[str], beam: int = 4, max_len: int = 128, alpha: float = 1.0) -> list[str]:
        out = [""] * len(lines)
        keep = [i for i, t in enumerate(lines) if t.strip()]
        body = [self.tok.encode(lines[i], add_special_tokens=False).ids[: self.max_body] for i in keep]
        for lo, hi, tlo, thi in self._windows([len(b) for b in body], self.budget):
            src, seg = [self.bos_src], [0]
            for j in range(lo, hi):
                src += body[j] + [self.c["sep_id"] if j < hi - 1 else self.eos_src]
                seg += [j - lo] * (len(body[j]) + 1)
            seg[-1] = hi - 1 - lo
            seg = np.array(seg, np.int64)
            a = np.array([src], np.int64)
            eo = self.enc.run(None, {"input_ids": a, "attention_mask": np.ones_like(a)})
            R = self.c["rel_max"]
            rels = [np.clip(seg - (t - lo), -R, R) + R for t in range(tlo, thi)]
            for t, hyp in zip(range(tlo, thi), self._beam(eo, rels, beam, max_len, alpha)):
                out[keep[t]] = self.sp.decode(hyp)
        return out

    def _beam(self, eo, rels, k, max_len, alpha):
        bias, cross = eo[0], eo[1:]
        n = len(rels)
        eos, bos = self.c["eos_id"], self.c["bos_id"]
        seqs = [[[]] for _ in range(n)]
        scores = [np.zeros(1) for _ in range(n)]
        finished: list[list[tuple[float, list[int]]]] = [[] for _ in range(n)]
        alive = list(range(n))
        past = [np.zeros((n, self.H, 0, self.dh), np.float32) for _ in range(2 * self.L)]
        toks = np.full((n, 1), bos, np.int64)
        rel = np.stack(rels)
        for t in range(max_len):
            r = self.dec.run(
                None,
                {
                    "token": toks,
                    "pos": np.array([t], np.int64),
                    "mem_bias": bias,
                    "rel": rel,
                    **dict(zip(self.cross_names, cross)),
                    **dict(zip(self.self_names, past)),
                },
            )
            lg = r[0].astype(np.float64)
            lg -= lg.max(-1, keepdims=True)
            lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
            V = lp.shape[1]
            gather, new_alive, new_toks, new_rel = [], [], [], []
            off = 0
            for li in alive:
                nb = len(seqs[li])
                cand = (scores[li][:, None] + lp[off : off + nb]).ravel()
                top = np.argpartition(-cand, 2 * k)[: 2 * k]
                top = top[np.argsort(-cand[top])]
                ns, nsc, src = [], [], []
                for ci in top:
                    b, tk = divmod(int(ci), V)
                    if tk == eos:
                        finished[li].append((cand[ci] / max(1, len(seqs[li][b]) + 1) ** alpha, seqs[li][b]))
                    else:
                        ns.append(seqs[li][b] + [tk])
                        nsc.append(cand[ci])
                        src.append(off + b)
                    if len(ns) == k:
                        break
                done = len(finished[li]) >= k and max(f[0] for f in finished[li]) >= max(nsc) / max(1, t + 1) ** alpha
                seqs[li], scores[li] = ns, np.array(nsc)
                if not done:
                    new_alive.append(li)
                    gather += src
                    new_toks += [[s[-1]] for s in ns]
                    new_rel += [rels[li]] * len(ns)
                off += nb
            alive = new_alive
            if not alive:
                break
            idx = np.array(gather)
            past = [x[idx] for x in r[1:]]
            toks = np.array(new_toks, np.int64)
            rel = np.stack(new_rel)
        res = []
        for li in range(n):
            if not finished[li]:
                finished[li] = [(0.0, seqs[li][int(np.argmax(scores[li]))])]
            res.append(max(finished[li], key=lambda f: f[0])[1])
        return res


# ---------------------------------------------------------------------------
# OpenAI-compatible chat completions endpoint (cloud or local LLM)
# ---------------------------------------------------------------------------
class OpenAICompatTranslator:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
                 timeout: float = 120.0):
        self.base_url = (base_url or os.environ.get("MT_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("MT_API_KEY", "")
        self.model = model or os.environ.get("MT_MODEL", "gpt-4o-mini")
        self.timeout = timeout

    SYSTEM = (
        "You are a professional manga translator (Japanese to English). "
        "You get every dialogue block of ONE manga page in reading order, as a JSON array of strings. "
        "Translate each block into natural, idiomatic English that keeps the speaker's voice, register and humor. "
        "Keep the same array length and order. Reply with ONLY a JSON array of strings, no commentary."
    )

    SFX_SYSTEM = (
        "You are a professional manga letterer. Input: a JSON array of Japanese manga sound "
        "effects / onomatopoeia (possibly slightly garbled OCR). Translate each into the short, "
        "punchy English sound effect a scanlation would letter, in ALL CAPS "
        "(e.g. ドキッ -> THUMP!, ビクッ -> FLINCH!, はぁ -> SIGH..., ザワザワ -> MURMUR, "
        "ぴゅーん -> WHOOSH, スクラップ -> SCRAP). Keep the same array length and order. "
        "If an item is not readable as a sound effect, return an empty string for it. "
        "Reply with ONLY a JSON array of strings, no commentary."
    )

    def _chat(self, system: str, lines: list[str]) -> list[str]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(lines, ensure_ascii=False)},
            ],
            "temperature": 0.2,
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        m = re.search(r"\[.*\]", text, re.S)
        if not m:
            raise ValueError(f"translator did not return a JSON array: {text!r}")
        arr = json.loads(m.group(0))
        if not isinstance(arr, list) or len(arr) != len(lines):
            raise ValueError(f"translator returned {len(arr) if isinstance(arr, list) else '?'} items for {len(lines)} lines")
        return [str(x) for x in arr]

    def translate_page(self, lines: list[str], **_) -> list[str]:
        return self._chat(self.SYSTEM, lines)

    def translate_sfx(self, lines: list[str], **_) -> list[str]:
        return self._chat(self.SFX_SYSTEM, lines)


def make_translator(backend: str = "local", device: str | None = None):
    if backend == "local":
        return FumeTranslator(device=device)
    if backend in ("openai", "api"):
        return OpenAICompatTranslator()
    raise ValueError(f"unknown translator backend: {backend!r}")
