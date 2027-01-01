"""Shared helpers for the protocol tests and vector generator (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "schema"))
sys.path.insert(0, str(ROOT / "mock"))

from minischema import Validator  # noqa: E402
import mock_server  # noqa: E402

MOCK = ROOT / "mock" / "mock_server.py"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_png(w=400, h=600, color=(240, 240, 240)) -> bytes:
    return mock_server.Canvas(w, h, color).png()


SAMPLES = ROOT.parent / "cli" / "samples"
PAGES = ("page01-sailormoon.jpg", "page02-toradora.jpg", "page03-kon4koma.jpg")


def real_page(n: int = 0, tag: str = "") -> bytes:
    """A real manga page (cli/samples), so a real engine finds blocks, OCR text and translations.
    `tag` inserts a JPEG COM segment: identical pixels, new sha256 – a fresh job per test."""
    data = (SAMPLES / PAGES[n % len(PAGES)]).read_bytes()
    if tag:
        payload = f"sumi-protocol-test {tag}".encode()
        seg = b"\xff\xfe" + (len(payload) + 2).to_bytes(2, "big") + payload
        data = data[:2] + seg + data[2:]
    return data


# Real-server mode (test_protocol.py --target EXE): flags with a real equivalent are passed through,
# mock pacing flags are dropped, mock fault injection maps to the server's --test-hooks flags.
_TARGET_VALUE_FLAGS = {"--ping", "--wait-max", "--queue-max", "--retry-after", "--max-upload",
                       "--fetch-timeout", "--context-kinds", "--priority-hold"}
_MOCK_PACING_FLAGS = {"--delay", "--patch-delay"}
_HOOK_VALUE_FLAGS = {"--fail-fetch", "--fail-stage", "--fail-code"}


def target() -> str | None:
    return os.environ.get("SUMI_PROTOCOL_TARGET") or None


def target_flags(flags) -> list:
    out, i = [], 0
    while i < len(flags):
        f = flags[i]
        if f in _TARGET_VALUE_FLAGS:
            out += [f, flags[i + 1]]
            i += 2
        elif f in ("--no-server-fetch", "--no-gpu"):
            out.append(f)
            i += 1
        elif f in _MOCK_PACING_FLAGS:
            i += 2
        elif f in ("--busy", "--partial"):
            out.append(f)
            i += 1
        elif f in _HOOK_VALUE_FLAGS:
            out += [f, flags[i + 1]]
            i += 2
        else:
            raise unittest.SkipTest(f"mock-only flag {f} has no real-server equivalent")
    if any(f in ("--busy", "--partial") or f in _HOOK_VALUE_FLAGS for f in out):
        out.insert(0, "--test-hooks")
    return out


class MockProc:
    """Start mock_server.py (or the real server, see target()) on an ephemeral port; stop on exit."""

    def __init__(self, *flags: str, token: str = "t", hold: str | None = None, config: str = ""):
        """`hold`: real server only – the first job reaching that stage holds the GPU until it is
        restarted/cancelled (--test-hooks --hold-stage), so "still running" is a fact, not a race.
        The mock paces with --delay instead."""
        self.token = token
        self.tmp = None
        self.errf = None
        exe = target()
        if exe:
            self.tmp = tempfile.mkdtemp(prefix="sumi-proto-")
            extra = os.environ.get("SUMI_PROTOCOL_TARGET_ARGS", "").split()
            if extra[:1] == ["serve"]:
                # a defined setup: the developer's sumi.toml (model picks, [serve]) must not
                # change results, so sumi gets an empty config of its own
                cfg = os.path.join(self.tmp, "sumi.toml")
                with open(cfg, "w", encoding="utf-8") as f:
                    f.write(config)
                extra = ["--config", cfg, *extra]
            args = [exe, *extra, "--port", "0", "--token", token, "--quiet", "--data-dir", self.tmp,
                    *target_flags(flags)]
            if hold:
                if "--test-hooks" not in args:
                    args.append("--test-hooks")
                args += ["--hold-stage", hold]
            self.errf = open(os.path.join(self.tmp, "stderr.log"), "w+", encoding="utf-8", errors="replace")
            stderr = self.errf
        else:
            args = [sys.executable, str(MOCK), "--port", "0", "--token", token, "--quiet", "--self-check", *flags]
            stderr = subprocess.PIPE
        self.p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=stderr, stdin=subprocess.DEVNULL, text=True)
        line = self.p.stdout.readline()
        if not line.startswith("LISTENING"):
            self.p.kill()
            self.p.wait()
            raise RuntimeError(f"server did not start: {line!r} {self._read_err()}")
        self.base = line.split()[1] + "/v1"

    def _read_err(self) -> str:
        if self.errf is not None:
            self.errf.flush()
            self.errf.seek(0)
            return self.errf.read()
        return self.p.stderr.read() if self.p.stderr else ""

    def stop(self) -> str:
        self.p.terminate()
        try:
            _, err = self.p.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()
            _, err = self.p.communicate()
        if self.errf is not None:
            err = self._read_err()
            self.errf.close()
            self.errf = None
            shutil.rmtree(self.tmp, ignore_errors=True)
        return err or ""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stderr = self.stop()

    def req(self, method, path, body=None, raw=None, token=..., headers=None, timeout=30):
        tok = self.token if token is ... else token
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        h = dict(headers or {})
        if tok is not None:
            h["Authorization"] = f"Bearer {tok}"
        if data is not None and raw is None:
            h["Content-Type"] = "application/json"
        r = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(r, timeout=timeout) as x:
                return x.status, x.read(), x.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers

    def json(self, method, path, body=None, **kw):
        s, b, h = self.req(method, path, body, **kw)
        return s, (json.loads(b) if b else None), h

    def upload(self, data: bytes) -> str:
        d = sha(data)
        if self.req("HEAD", f"/blobs/{d}")[0] == 404:
            s = self.req("PUT", f"/blobs/{d}", raw=data)[0]
            assert s in (200, 201), s
        return d

    def sse(self, job_id: str, *, query="", stop_after=None, timeout=30, keep_comments=False, until=None):
        """Read a job's SSE stream; returns list of {'event','data'} (and ':comment' strings if asked).
        `until(out)` stops reading as soon as it returns true (checked after every item)."""
        r = urllib.request.Request(f"{self.base}/jobs/{job_id}/events{query}",
                                   headers={"Authorization": f"Bearer {self.token}"})
        out, name, data = [], None, []
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            cache = resp.headers.get("Cache-Control", "")
            for raw in resp:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith(":"):
                    if keep_comments:
                        out.append(line)
                        if until is not None and until(out):
                            break
                    continue
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[5:].lstrip(" "))
                elif line == "" and name is not None:
                    out.append({"event": name, "data": json.loads("\n".join(data))})
                    name, data = None, []
                    if until is not None and until(out):
                        break
                    if stop_after is not None and sum(1 for e in out if isinstance(e, dict)) >= stop_after:
                        break
        return out, ctype, cache


def wait_until(pred, timeout=10.0, step=0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return False