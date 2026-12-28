#!/usr/bin/env python3
"""Protocol kit tests (stdlib only; jsonschema used as a second opinion if installed).

    python protocol/tests/test_protocol.py -v
"""

from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protolib import ROOT, MockProc, Validator, mock_server, sha, test_png, wait_until  # noqa: E402

VAL = Validator.load()
SCHEMA = json.loads((ROOT / "schema" / "v1.json").read_text(encoding="utf-8"))
try:
    import jsonschema  # type: ignore
except ImportError:  # pragma: no cover
    jsonschema = None


def assert_valid(tc: unittest.TestCase, value, definition: str):
    errs = VAL.errors(value, definition)
    tc.assertEqual(errs, [], f"{definition}: {errs[:3]}")
    if jsonschema is not None:
        sub = {"$schema": SCHEMA.get("$schema"), "$defs": SCHEMA["$defs"], "$ref": f"#/$defs/{definition}"}
        jsonschema.validate(value, sub)


class Vectors(unittest.TestCase):
    def test_every_vector_validates(self):
        files = sorted((ROOT / "vectors").glob("*.json"))
        self.assertGreaterEqual(len(files), 20)
        for f in files:
            with self.subTest(f.name):
                doc = json.loads(f.read_text(encoding="utf-8"))
                assert_valid(self, doc["value"], doc["def"])

    def test_every_error_code_has_vector(self):
        names = {f.stem.split(".", 1)[1] for f in (ROOT / "vectors").glob("error.*.json")}
        self.assertEqual(names, set(mock_server.RETRYABLE))

    def test_full_page_transcript_shape(self):
        ev = json.loads((ROOT / "vectors" / "sse.full_page.json").read_text(encoding="utf-8"))["value"]
        kinds = [e["event"] for e in ev]
        self.assertEqual(kinds[0], "snapshot")
        self.assertEqual(kinds[-1], "done")
        self.assertEqual(kinds.count("blocks"), 3)
        seqs = [e["data"]["seq"] for e in ev if e["event"] == "patch"]
        self.assertEqual(seqs, list(range(len(seqs))))
        self.assertEqual({e["data"]["layer"] for e in ev if e["event"] == "patch"}, {"plate", "text", "sfx"})

    def test_schema_rejects_bad_values(self):
        bad = [
            ({"code": "busy", "message": "x", "stage": None, "retryable": False, "request_id": "r"}, "error"),
            ({"code": "nope", "message": "x", "stage": None, "retryable": True, "request_id": "r"}, "error"),
            ({"image": {"sha256": "ABC"}}, "job_create_request"),
            ({"image": {"sha256": "0" * 64, "url": "https://x"}}, "job_create_request"),
            ({"event": "patch", "data": {"seq": 0, "rect": [0, 0, 1], "layer": "plate", "blob": "0" * 64}}, "sse_event"),
            ({"series": "s", "chapter": 1, "chapter_key": "k"}, "position"),
        ]
        for value, d in bad:
            with self.subTest(d=d, value=value):
                self.assertNotEqual(VAL.errors(value, d), [])


class Endpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = MockProc("--delay", "0.05", "--ping", "0.3")
        cls.page = test_png()

    @classmethod
    def tearDownClass(cls):
        err = cls.m.stop()
        assert "SELF-CHECK" not in err, err

    def test_info(self):
        s, info, _ = self.m.json("GET", "/info")
        self.assertEqual(s, 200)
        assert_valid(self, info, "info")
        self.assertEqual(info["protocol"], 1)

    def test_auth(self):
        for tok in (None, "wrong"):
            s, body, h = self.m.json("GET", "/info", token=tok)
            self.assertEqual(s, 401)
            assert_valid(self, body, "error")
            self.assertIn("Bearer", h.get("WWW-Authenticate", ""))
        s, _, _ = self.m.req("HEAD", f"/blobs/{'3' * 64}", token=None)
        self.assertEqual(s, 401)

    def test_blobs(self):
        data = test_png(50, 60, (1, 2, 3))
        d = sha(data)
        self.assertEqual(self.m.req("HEAD", f"/blobs/{d}")[0], 404)
        s, body, _ = self.m.json("PUT", f"/blobs/{d}", raw=b"wrong bytes")
        self.assertEqual((s, body["code"]), (400, "hash_mismatch"))
        self.assertEqual(self.m.req("PUT", f"/blobs/{d}", raw=data)[0], 201)
        self.assertEqual(self.m.req("PUT", f"/blobs/{d}", raw=data)[0], 200)
        s, _, h = self.m.req("HEAD", f"/blobs/{d}")
        self.assertEqual((s, h["Content-Length"]), (200, str(len(data))))
        s, got, h = self.m.req("GET", f"/blobs/{d}")
        self.assertEqual((s, got, h["Content-Type"]), (200, data, "image/png"))
        self.assertEqual(self.m.req("GET", f"/blobs/{d}", headers={"If-None-Match": h["ETag"]})[0], 304)
        s, body, _ = self.m.json("PUT", "/blobs/not-a-sha", raw=b"x")
        self.assertEqual(body["code"], "bad_request")

    def test_job_lifecycle_idempotent_and_sse(self):
        d = self.m.upload(self.page)
        body = {"image": {"sha256": d}, "options": {"format": "png"}}
        s1, c1, _ = self.m.json("POST", "/jobs", body)
        s2, c2, _ = self.m.json("POST", "/jobs", body)
        self.assertEqual((s1, s2), (201, 200))
        self.assertEqual(c1["id"], c2["id"])
        assert_valid(self, c1, "job_create_response")
        # option order / defaults don't change the id
        s3, c3, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d},
                                                 "options": {"format": "png", "target_lang": "en", "quality": 95}})
        self.assertEqual(c3["id"], c1["id"])
        events, ctype, cache = self.m.sse(c1["id"])
        self.assertTrue(ctype.startswith("text/event-stream"))
        self.assertIn("no-cache", cache)
        self.assertEqual(events[0]["event"], "snapshot")
        self.assertEqual(events[-1]["event"], "done")
        for e in events:
            assert_valid(self, e, "sse_event")
        s, st, _ = self.m.json("GET", f"/jobs/{c1['id']}?wait=5")
        assert_valid(self, st, "job_state")
        self.assertEqual(st["state"], "done")
        s, img, _ = self.m.req("GET", f"/blobs/{st['result']}")
        self.assertEqual((s, mock_server.image_size(img)), (200, (400, 600)))
        # reconnect after done: snapshot then done, patches carried in snapshot
        again, _, _ = self.m.sse(c1["id"])
        self.assertEqual([e["event"] for e in again], ["snapshot", "done"])
        self.assertEqual(len(again[0]["data"]["patches"]), sum(e["event"] == "patch" for e in events))
        # cached POST returns result immediately
        s, c4, _ = self.m.json("POST", "/jobs", body)
        self.assertEqual((s, c4["state"], c4["result"]), (200, "done", st["result"]))

    def test_force_reruns(self):
        d = self.m.upload(test_png(300, 300, (9, 9, 9)))
        body = {"image": {"sha256": d}}
        _, c, _ = self.m.json("POST", "/jobs", body)
        self.m.json("GET", f"/jobs/{c['id']}?wait=10")
        s, f, _ = self.m.json("POST", "/jobs", {**body, "force": True})
        self.assertEqual((s, f["id"]), (200, c["id"]))
        self.assertIn(f["state"], ("queued", "running"))
        _, st, _ = self.m.json("GET", f"/jobs/{c['id']}?wait=10")
        self.assertEqual(st["state"], "done")

    def test_wait_long_poll_returns_early_and_caps(self):
        d = self.m.upload(test_png(200, 200, (5, 6, 7)))
        _, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}})
        t = time.monotonic()
        _, st, _ = self.m.json("GET", f"/jobs/{c['id']}?wait=30")
        self.assertEqual(st["state"], "done")
        self.assertLess(time.monotonic() - t, 10)
        self.assertEqual(self.m.json("GET", f"/jobs/{c['id']}?wait=abc")[1]["code"], "bad_request")

    def test_sse_ping(self):
        slow = MockProc("--delay", "1.0", "--ping", "0.2")
        try:
            d = slow.upload(self.page)
            _, c, _ = slow.json("POST", "/jobs", {"image": {"sha256": d}})
            out, _, _ = slow.sse(c["id"], keep_comments=True, stop_after=3)
            self.assertIn(": ping", out)
            self.assertEqual(out[0]["event"], "snapshot")
        finally:
            slow.stop()

    def test_cancel_refcount(self):
        slow = MockProc("--delay", "0.5")
        try:
            d = slow.upload(self.page)
            body = {"image": {"sha256": d}}
            _, c, _ = slow.json("POST", "/jobs", body)
            slow.json("POST", "/jobs", body)  # second interested client
            s, st, _ = slow.json("DELETE", f"/jobs/{c['id']}")
            self.assertEqual(s, 200)
            self.assertNotIn(st["state"], ("failed", "done"))
            s, st, _ = slow.json("DELETE", f"/jobs/{c['id']}")
            assert_valid(self, st, "job_state")
            self.assertEqual((st["state"], st["error"]["code"]), ("failed", "cancelled"))
            # cancelled is retryable: POST again re-queues
            s, again, _ = slow.json("POST", "/jobs", body)
            self.assertIn(again["state"], ("queued", "running"))
        finally:
            slow.stop()

    def test_not_found_and_bad_request(self):
        self.assertEqual(self.m.json("GET", f"/jobs/{'4' * 64}")[1]["code"], "not_found")
        self.assertEqual(self.m.json("GET", f"/jobs/{'4' * 64}/events")[1]["code"], "not_found")
        self.assertEqual(self.m.json("GET", "/v2/info")[1]["code"], "not_found")
        s, b, _ = self.m.req("POST", "/jobs", raw=b"{not json", headers={"Content-Type": "application/json"})
        self.assertEqual((s, json.loads(b)["code"]), (400, "bad_request"))
        s, b, _ = self.m.json("POST", "/jobs", {"image": {"sha256": "5" * 64}, "context": {"depth": 99}})
        self.assertEqual(b["code"], "bad_request")
        self.assertEqual(self.m.json("POST", "/jobs", {"image": {"sha256": "6" * 64}})[1]["code"], "blob_missing")

    def test_context_used(self):
        series, key = sha(b"s"), sha(b"k")
        last = None
        for p in range(3):
            d = self.m.upload(test_png(100, 150, (p, 1, 1)))
            _, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}, "context": {
                "position": {"series": series, "chapter": 2.0, "chapter_key": key, "page": p}, "depth": 2}})
            _, last, _ = self.m.json("GET", f"/jobs/{c['id']}?wait=10")
        self.assertEqual([(c["page"], c["kind"]) for c in last["context_used"]], [(1, "translation"), (0, "translation")])
        # chapter boundary: page 0 of chapter 3 sees the last page of chapter 2
        d = self.m.upload(test_png(100, 150, (9, 1, 1)))
        _, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}, "context": {
            "position": {"series": series, "chapter": 3.0, "chapter_key": sha(b"k3"), "page": 0}}})
        _, st, _ = self.m.json("GET", f"/jobs/{c['id']}?wait=10")
        self.assertEqual(st["context_used"], [{"chapter": 2.0, "page": 2, "kind": "translation"}])


class _Src(BaseHTTPRequestHandler):
    png = test_png(120, 80)
    seen: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        _Src.seen.append(self.headers.get("Cookie"))
        if self.path == "/ok.png":
            body, s = self.png, 200
        elif self.path == "/text":
            body, s = b"hello", 200
        else:
            body, s = b"no", 403
        self.send_response(s)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class InjectionAndFetch(unittest.TestCase):
    def test_busy(self):
        with MockProc("--busy") as m:
            d = m.upload(test_png())
            s, body, h = m.json("POST", "/jobs", {"image": {"sha256": d}})
            self.assertEqual((s, body["code"], body["retryable"]), (503, "busy", True))
            self.assertTrue(h.get("Retry-After"))

    def test_fail_fetch_flags(self):
        for mode, status in (("forbidden", 502), ("bad_image", 502), ("timeout", 504)):
            with self.subTest(mode), MockProc("--fail-fetch", mode) as m:
                s, body, _ = m.json("POST", "/jobs", {"image": {"url": "https://example.org/x.png"}})
                assert_valid(self, body, "error")
                self.assertEqual((s, body["code"], body["stage"]), (status, f"fetch_{mode}", "fetch"))

    def test_fail_stage(self):
        with MockProc("--delay", "0.02", "--fail-stage", "ocr") as m:
            d = m.upload(test_png())
            _, c, _ = m.json("POST", "/jobs", {"image": {"sha256": d}})
            _, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=10")
            self.assertEqual((st["state"], st["error"]["code"], st["error"]["stage"]), ("failed", "internal", "ocr"))

    def test_real_server_fetch(self):
        src = ThreadingHTTPServer(("127.0.0.1", 0), _Src)
        threading.Thread(target=src.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{src.server_address[1]}"
        try:
            with MockProc("--delay", "0.02") as m:
                s, c, _ = m.json("POST", "/jobs", {"image": {"url": base + "/ok.png", "headers": {"Cookie": "a=b"}}})
                self.assertEqual(s, 201)
                self.assertIn("a=b", _Src.seen)
                _, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=10")
                self.assertEqual((st["state"], st["size"]), ("done", [120, 80]))
                self.assertEqual(m.json("POST", "/jobs", {"image": {"url": base + "/text"}})[1]["code"], "fetch_bad_image")
                self.assertEqual(m.json("POST", "/jobs", {"image": {"url": base + "/deny"}})[1]["code"], "fetch_forbidden")
            with MockProc("--no-server-fetch") as m:
                self.assertEqual(m.json("POST", "/jobs", {"image": {"url": base + "/ok.png"}})[1]["code"], "bad_request")
        finally:
            src.shutdown()
            src.server_close()

    def test_too_large(self):
        with MockProc("--max-upload", "100") as m:
            data = test_png()
            s, body, _ = m.json("PUT", f"/blobs/{sha(data)}", raw=data)
            self.assertEqual((s, body["code"]), (413, "too_large"))


if __name__ == "__main__":
    unittest.main()