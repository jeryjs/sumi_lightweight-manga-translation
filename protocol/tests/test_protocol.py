#!/usr/bin/env python3
"""Protocol kit tests (stdlib only; jsonschema used as a second opinion if installed).

    python protocol/tests/test_protocol.py -v

Values are checked with the STRICT validator (every object closed) so typos fail here,
while the shipped schema stays open for forward compatibility (test_forward_compat).
"""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protolib import ROOT, MockProc, Validator, mock_server, real_page, sha, target, test_png, wait_until  # noqa: E402

VAL = Validator.load(strict=True)
LENIENT = Validator.load()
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
        self.assertEqual(set(mock_server.RETRYABLE), set(SCHEMA["$defs"]["error_code"]["enum"]))

    def test_full_page_transcript_shape(self):
        ev = json.loads((ROOT / "vectors" / "sse.full_page.json").read_text(encoding="utf-8"))["value"]
        kinds = [e["event"] for e in ev]
        self.assertEqual(kinds[0], "snapshot")
        self.assertEqual(kinds[-1], "done")
        self.assertEqual(kinds.count("blocks"), 3)
        seqs = [e["data"]["seq"] for e in ev if e["event"] == "patch"]
        self.assertEqual(seqs, list(range(len(seqs))))
        self.assertEqual({e["data"]["layer"] for e in ev if e["event"] == "patch"}, {"plate", "text", "sfx"})
        # detection boxes go out before OCR starts (early 'blocks')
        self.assertLess(kinds.index("blocks"), [i for i, e in enumerate(ev)
                                                if e["event"] == "stage" and e["data"]["stage"] == "ocr"][0])

    def test_schema_rejects_bad_values(self):
        bad = [
            ({"code": "busy", "message": "x", "stage": None, "retryable": False, "request_id": "r"}, "error"),
            ({"code": "nope", "message": "x", "stage": None, "retryable": True, "request_id": "r"}, "error"),
            ({"code": "not_found", "message": "x", "stage": None, "retryable": True, "request_id": "r"}, "error"),
            ({"image": {"sha256": "ABC"}}, "job_create_request"),
            ({"image": {"sha256": "0" * 64, "url": "https://x"}}, "job_create_request"),
            ({"image": {"sha256": "0" * 64}, "options": {"stages": []}}, "job_create_request"),
            ({"event": "patch", "data": {"seq": 0, "rect": [0, 0, 1], "layer": "plate", "blob": "0" * 64}}, "sse_event"),
            ({"series": "s", "chapter": 1, "chapter_key": "k"}, "position"),
        ]
        for value, d in bad:
            with self.subTest(d=d, value=value):
                self.assertNotEqual(LENIENT.errors(value, d), [])

    def test_cancelled_state_requires_cancelled_code(self):
        err = {"code": "internal", "message": "x", "stage": None, "retryable": True, "request_id": "r"}
        st = {"id": "0" * 64, "state": "cancelled", "stage": None, "queue_position": None, "size": None,
              "result": None, "error": err}
        self.assertNotEqual(LENIENT.errors(st, "job_state"), [])
        st["error"] = {**err, "code": "cancelled"}
        self.assertEqual(LENIENT.errors(st, "job_state"), [])

    def test_forward_compat(self):
        # unknown fields: accepted by the shipped schema, rejected by strict; 'error' stays closed
        req = {"image": {"sha256": "0" * 64, "future": 1}, "options": {"new_opt": True}, "x": 1}
        self.assertEqual(LENIENT.errors(req, "job_create_request"), [])
        self.assertNotEqual(VAL.errors(req, "job_create_request"), [])
        err = {"code": "busy", "message": "x", "stage": None, "retryable": True, "request_id": "r", "extra": 1}
        self.assertNotEqual(LENIENT.errors(err, "error"), [])


class Canonical(unittest.TestCase):
    def test_stage_closure(self):
        c = mock_server.stage_closure
        self.assertEqual(c(["letter"]), ["detect", "ocr", "translate", "inpaint", "letter"])
        self.assertEqual(c(["inpaint"]), ["detect", "inpaint"])
        self.assertEqual(c(["sfx", "detect"]), ["detect", "ocr", "translate", "inpaint", "sfx"])
        self.assertEqual(c(["ocr"]), ["detect", "ocr"])
        self.assertEqual(c(mock_server.STAGES[::-1]), mock_server.STAGES)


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
        self.assertEqual(info["stages"], mock_server.STAGES)
        # P1g defaults
        self.assertEqual({k: info["context"][k] for k in ("default_depth", "kinds", "lookahead", "batch", "wait_ms")},
                         {"default_depth": 1, "kinds": ["source"], "lookahead": 0, "batch": 1, "wait_ms": 0})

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

    def test_put_then_post_without_head(self):
        # confident client: skip HEAD, PUT (idempotent) then POST
        data = test_png(70, 70, (4, 4, 4))
        self.assertEqual(self.m.req("PUT", f"/blobs/{sha(data)}", raw=data)[0], 201)
        self.assertEqual(self.m.json("POST", "/jobs", {"image": {"sha256": sha(data)}})[0], 201)

    def test_job_lifecycle_idempotent_and_sse(self):
        d = self.m.upload(self.page)
        body = {"image": {"sha256": d}, "options": {"format": "png"}}
        s1, c1, _ = self.m.json("POST", "/jobs", body)
        s2, c2, _ = self.m.json("POST", "/jobs", body)
        self.assertEqual((s1, s2), (201, 200))
        self.assertEqual(c1["id"], c2["id"])
        assert_valid(self, c1, "job_create_response")
        # canonical options: explicit defaults, stage order and implied dependencies don't change the id
        same = [{"format": "png", "target_lang": "en", "quality": 95, "source_lang": "auto"},
                {"format": "png", "stages": list(reversed(mock_server.STAGES))},
                {"format": "png", "stages": ["letter", "sfx"]}]
        for o in same:
            with self.subTest(o=o):
                self.assertEqual(self.m.json("POST", "/jobs", {"image": {"sha256": d}, "options": o})[1]["id"], c1["id"])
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
        again, _, _ = self.m.sse(c1["id"])
        self.assertEqual([e["event"] for e in again], ["snapshot", "done"])
        self.assertEqual(len(again[0]["data"]["patches"]), sum(e["event"] == "patch" for e in events))
        s, c4, _ = self.m.json("POST", "/jobs", body)
        self.assertEqual((s, c4["state"], c4["result"]), (200, "done", st["result"]))

    def test_stage_subset_runs_only_needed_stages(self):
        d = self.m.upload(real_page(0, "subset"))
        _, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}, "options": {"stages": ["inpaint"]}})
        events, _, _ = self.m.sse(c["id"])
        # the stream may attach mid-detect: the snapshot then carries the stage already started
        first = events[0]["data"]["stage"]
        started = ([first] if first else []) + [e["data"]["stage"] for e in events
                                               if e["event"] == "stage" and e["data"]["queue_position"] == 0]
        self.assertEqual([s for i, s in enumerate(started) if i == 0 or started[i - 1] != s], ["detect", "inpaint"])
        self.assertEqual({e["data"]["layer"] for e in events if e["event"] == "patch"}, {"plate"})

    def test_inline_patches(self):
        d = self.m.upload(real_page(1, "inline"))
        _, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}, "options": {"format": "png"}})
        events, _, _ = self.m.sse(c["id"], query="?inline=262144")
        patches = [e["data"] for e in events if e["event"] == "patch"]
        self.assertTrue(patches)
        for p in patches:
            s, blob, _ = self.m.req("GET", f"/blobs/{p['blob']}")
            self.assertEqual(base64.b64decode(p["data"]), blob)
        tiny, _, _ = self.m.sse(c["id"], query="?inline=1")  # over the limit: no data, fetch by hash
        self.assertTrue(all("data" not in p for p in tiny[0]["data"]["patches"]))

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

    def test_wait_long_poll_returns_early_and_clamps(self):
        d = self.m.upload(test_png(200, 200, (5, 6, 7)))
        _, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}})
        t = time.monotonic()
        _, st, _ = self.m.json("GET", f"/jobs/{c['id']}?wait=3600")  # > max_wait_s: clamped, not rejected
        self.assertEqual(st["state"], "done")
        self.assertLess(time.monotonic() - t, 10)
        for bad in ("abc", "-1", "nan"):
            self.assertEqual(self.m.json("GET", f"/jobs/{c['id']}?wait={bad}")[1]["code"], "bad_request")

    def test_sse_ping(self):
        slow = MockProc("--delay", "1.0", "--ping", "0.2", hold="detect")
        try:
            d = slow.upload(self.page)
            _, c, _ = slow.json("POST", "/jobs", {"image": {"sha256": d}})
            out, _, _ = slow.sse(c["id"], keep_comments=True, until=lambda o: ": ping" in o)
            self.assertIn(": ping", out)
            self.assertEqual(out[0]["event"], "snapshot")
        finally:
            slow.stop()

    def test_cancel_refcount(self):
        slow = MockProc("--delay", "0.5", hold="detect")
        try:
            d = slow.upload(self.page)
            body = {"image": {"sha256": d}}
            _, c, _ = slow.json("POST", "/jobs", body)
            slow.json("POST", "/jobs", body)  # second interested client
            s, st, _ = slow.json("DELETE", f"/jobs/{c['id']}")
            self.assertEqual(s, 200)
            self.assertIn(st["state"], ("queued", "running"))
            s, st, _ = slow.json("DELETE", f"/jobs/{c['id']}")
            assert_valid(self, st, "job_state")
            self.assertEqual((st["state"], st["error"]["code"]), ("cancelled", "cancelled"))
            s, again, _ = slow.json("POST", "/jobs", body)  # cancelled: POST re-runs it
            self.assertEqual(s, 200)
            self.assertIn(again["state"], ("queued", "running"))
        finally:
            slow.stop()

    def test_force_restarts_running_job_and_stream_resnapshots(self):
        slow = MockProc("--delay", "0.3", "--patch-delay", "0.05", hold="ocr")
        try:
            d = slow.upload(real_page(2, "force"))
            body = {"image": {"sha256": d}}
            _, c, _ = slow.json("POST", "/jobs", body)
            out = {}
            t = threading.Thread(target=lambda: out.setdefault("ev", slow.sse(c["id"])[0]))
            t.start()
            # synchronise on observed state: running, past detect (real server: held at ocr)
            mid = lambda: slow.json("GET", f"/jobs/{c['id']}")[1]  # noqa: E731
            self.assertTrue(wait_until(lambda: mid()["stage"] in ("ocr", "translate"), timeout=30), mid())
            self.assertEqual(mid()["state"], "running")
            s, f, _ = slow.json("POST", "/jobs", {**body, "force": True})
            self.assertEqual((s, f["id"]), (200, c["id"]))
            t.join(30)
            names = [e["event"] for e in out["ev"]]
            self.assertEqual(names.count("snapshot"), 2, names)
            second = out["ev"][names.index("snapshot", 1)]["data"]
            self.assertEqual((second["blocks"], second["patches"]), ([], []))
            self.assertEqual(names[-1], "done")
            self.assertEqual(sum(1 for e in out["ev"] if e["event"] == "blocks"), 3 + names[:names.index("snapshot", 1)].count("blocks"))
        finally:
            slow.stop()

    def test_not_found_and_bad_request(self):
        for path in (f"/jobs/{'4' * 64}", f"/jobs/{'4' * 64}/events", "/v2/info"):
            s, b, _ = self.m.json("GET", path)
            self.assertEqual((s, b["code"], b["retryable"]), (404, "not_found", False))
        s, b, _ = self.m.req("POST", "/jobs", raw=b"{not json", headers={"Content-Type": "application/json"})
        self.assertEqual((s, json.loads(b)["code"]), (400, "bad_request"))
        s, b, _ = self.m.json("POST", "/jobs", {"image": {"sha256": "5" * 64}, "context": {"depth": 99}})
        self.assertEqual((s, b["code"]), (400, "bad_request"))
        s, b, _ = self.m.json("POST", "/jobs", {"image": {"sha256": "6" * 64}})
        self.assertEqual((s, b["code"]), (409, "blob_missing"))

    def test_unknown_request_fields_accepted(self):
        d = self.m.upload(test_png(90, 90, (6, 6, 6)))
        s, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}, "future_field": 1,
                                                "options": {"future_opt": "x"}})
        self.assertEqual(s, 201, c)

    def test_instructions_and_vision_options(self):
        info = self.m.json("GET", "/info")[1]
        assert_valid(self, info, "info")
        defaults = info["defaults"]
        d = self.m.upload(test_png(70, 70, (9, 9, 9)))
        def jid(opts):
            s, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}, "options": dict(opts, stages=["detect"])})
            self.assertIn(s, (200, 201), c)
            return c["id"]
        plain = jid({})
        # omitted == the server defaults, sent explicitly (and surrounding whitespace is trimmed)
        explicit = {"instructions": "  " + defaults.get("instructions", "") + " ", "vision": defaults.get("vision", False)}
        self.assertEqual(jid(explicit), plain)
        # instructions and vision are part of the job id
        self.assertNotEqual(jid({"instructions": "Keep -san honorifics."}), plain)
        self.assertNotEqual(jid({"vision": not defaults.get("vision", False)}), plain)
        self.assertEqual(jid({"instructions": "a" * 2000}), jid({"instructions": "a" * 2000}))
        for bad in ({"instructions": "a" * 2001}, {"instructions": 5}, {"vision": "yes"}):
            s, b, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}, "options": bad})
            self.assertEqual((s, b["code"]), (400, "bad_request"), bad)

    def test_context_depth_above_max_depth_is_400(self):
        info = self.m.json("GET", "/info")[1]
        maxd = info["context"]["max_depth"]
        for d in (maxd + 1, maxd + 100):
            s, b, _ = self.m.json("POST", "/jobs", {"image": {"sha256": "5" * 64},
                                                    "context": {"depth": d}})
            self.assertEqual((s, b["code"]), (400, "bad_request"), (d, s, b))
        # exactly max_depth is accepted (fails later only because the blob is missing)
        s, b, _ = self.m.json("POST", "/jobs", {"image": {"sha256": "5" * 64},
                                                "context": {"depth": maxd}})
        self.assertNotEqual(s, 400, b)
        self.assertNotEqual(b.get("code"), "bad_request", b)

    def test_context_used(self):
        # P1g default kinds = source only: neighbours are reported as 'source' even when translated
        series, key = sha(b"s"), sha(b"k")
        last = None
        for p in range(3):
            d = self.m.upload(real_page(p, "ctx"))
            _, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}, "context": {
                "position": {"series": series, "chapter": 2.0, "chapter_key": key, "page": p}, "depth": 2}})
            _, last, _ = self.m.json("GET", f"/jobs/{c['id']}?wait=10")
        self.assertEqual([(c["page"], c["kind"]) for c in last["context_used"]], [(1, "source"), (0, "source")])
        d = self.m.upload(real_page(0, "ctx-next-chapter"))
        _, c, _ = self.m.json("POST", "/jobs", {"image": {"sha256": d}, "context": {
            "position": {"series": series, "chapter": 3.0, "chapter_key": sha(b"k3"), "page": 0}}})
        _, st, _ = self.m.json("GET", f"/jobs/{c['id']}?wait=10")
        self.assertEqual(st["context_used"], [{"chapter": 2.0, "page": 2, "kind": "source"}])

    def test_context_kinds_translation(self):
        with MockProc("--delay", "0.02", "--context-kinds", "source,translation") as m:
            series, key = sha(b"s2"), sha(b"k2")
            for p in range(2):
                d = m.upload(real_page(p, "ctx-kinds"))
                _, c, _ = m.json("POST", "/jobs", {"image": {"sha256": d}, "context": {
                    "position": {"series": series, "chapter": 1.0, "chapter_key": key, "page": p}}})
                _, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=10")
            self.assertEqual(st["context_used"], [{"chapter": 1.0, "page": 0, "kind": "translation"}])


class _Src(BaseHTTPRequestHandler):
    png = test_png(120, 80)
    seen: list = []
    delay = 0.0

    def log_message(self, *a):
        pass

    def do_GET(self):
        _Src.seen.append(self.headers.get("Cookie"))
        if self.path.startswith("/slow"):
            time.sleep(_Src.delay)
        if self.path.endswith(".png"):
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
    @classmethod
    def setUpClass(cls):
        cls.src = ThreadingHTTPServer(("127.0.0.1", 0), _Src)
        threading.Thread(target=cls.src.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.src.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.src.shutdown()
        cls.src.server_close()

    def test_busy(self):
        with MockProc("--busy") as m:
            d = m.upload(test_png())
            s, body, h = m.json("POST", "/jobs", {"image": {"sha256": d}})
            self.assertEqual((s, body["code"], body["retryable"]), (503, "busy", True))
            self.assertTrue(h.get("Retry-After"))

    def test_fail_fetch_flags(self):
        # fetch runs as the job's first stage: POST succeeds, the error arrives in job state / SSE
        for mode in ("forbidden", "bad_image", "timeout"):
            with self.subTest(mode), MockProc("--fail-fetch", mode) as m:
                s, c, _ = m.json("POST", "/jobs", {"image": {"url": "https://example.org/x.png"}})
                self.assertEqual(s, 201)
                _, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=10")
                assert_valid(self, st, "job_state")
                self.assertEqual((st["state"], st["error"]["code"], st["error"]["stage"]),
                                 ("failed", f"fetch_{mode}", "fetch"))

    def test_fail_stage(self):
        with MockProc("--delay", "0.02", "--fail-stage", "ocr") as m:
            d = m.upload(real_page(0, "fail-stage"))
            _, c, _ = m.json("POST", "/jobs", {"image": {"sha256": d}})
            _, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=10")
            self.assertEqual((st["state"], st["error"]["code"], st["error"]["stage"]), ("failed", "internal", "ocr"))

    def test_partial_page_is_not_reused(self):
        # T3: a page whose translation partly failed is done (the client may show it) but marked
        # partial, and the next request for it runs again instead of returning the cached result
        with MockProc("--delay", "0.02", "--partial") as m:
            d = m.upload(real_page(0, "partial"))
            body = {"image": {"sha256": d}}
            _, c, _ = m.json("POST", "/jobs", body)
            for _ in range(5):
                _, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=60")
                if st["state"] in mock_server.TERMINAL:
                    break
            assert_valid(self, st, "job_state")
            self.assertEqual((st["state"], st.get("partial")), ("done", True))
            s2, c2, _ = m.json("POST", "/jobs", body)
            assert_valid(self, c2, "job_create_response")
            self.assertEqual(s2, 200)
            self.assertIn(c2["state"], ("queued", "running"))
            self.assertIsNone(c2["result"])

    def test_server_fetch_returns_before_fetch(self):
        _Src.delay = 0.6
        try:
            with MockProc("--delay", "0.02") as m:
                t = time.monotonic()
                s, c, _ = m.json("POST", "/jobs", {"image": {"url": self.base + "/slow/a.png", "headers": {"Cookie": "a=b"}}})
                post_s = time.monotonic() - t
                self.assertEqual((s, c["state"]), (201, "running"))
                self.assertLess(post_s, 0.4, f"POST took {post_s:.3f}s; fetch takes 0.6s")
                events, _, _ = m.sse(c["id"])  # the stream follows the job through the fetch
                self.assertEqual(events[0]["data"]["stage"], "fetch")
                self.assertEqual(events[-1]["event"], "done")
                for e in events:
                    assert_valid(self, e, "sse_event")
                self.assertIn("a=b", _Src.seen)
                _, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=10")  # URL id still resolves
                self.assertEqual((st["state"], st["size"]), ("done", [120, 80]))
                # an upload of the same bytes is the same job, now cached
                s, up, _ = m.json("POST", "/jobs", {"image": {"sha256": sha(_Src.png)}})
                self.assertEqual((s, up["id"], up["state"]), (200, st["id"], "done"))
                # same URL again: no second download, answered from the cache
                n = len(_Src.seen)
                s, again, _ = m.json("POST", "/jobs", {"image": {"url": self.base + "/slow/a.png"}})
                self.assertEqual((s, again["state"], again["id"]), (200, "done", st["id"]))
                self.assertEqual(len(_Src.seen), n)
        finally:
            _Src.delay = 0.0

    def test_server_fetch_errors_and_disabled(self):
        with MockProc("--delay", "0.02") as m:
            for path, code in (("/text", "fetch_bad_image"), ("/deny", "fetch_forbidden")):
                s, c, _ = m.json("POST", "/jobs", {"image": {"url": self.base + path}})
                self.assertEqual(s, 201)
                _, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=10")
                self.assertEqual((st["state"], st["error"]["code"]), ("failed", code))
        with MockProc("--no-server-fetch") as m:
            self.assertEqual(m.json("POST", "/jobs", {"image": {"url": self.base + "/ok.png"}})[1]["code"], "bad_request")

    def test_too_large(self):
        with MockProc("--max-upload", "100") as m:
            data = test_png()
            s, body, _ = m.json("PUT", f"/blobs/{sha(data)}", raw=data)
            self.assertEqual((s, body["code"]), (413, "too_large"))

    def test_priority_stream_jumps_queue(self):
        with MockProc("--delay", "0.2", hold="detect") as m:
            ids = []
            for i in range(3):
                d = m.upload(test_png(80, 80, (i, 9, 9)))
                ids.append(m.json("POST", "/jobs", {"image": {"sha256": d}})[1]["id"])
            d = m.upload(test_png(80, 80, (7, 7, 7)))
            _, c, _ = m.json("POST", "/jobs", {"image": {"sha256": d}, "priority": "stream"})
            _, st, _ = m.json("GET", f"/jobs/{c['id']}")
            self.assertIn(st["queue_position"], (0, 1), st)  # ahead of the two waiting background jobs


class CancelPromote(unittest.TestCase):
    """E1: cancel/force free the GPU at once; an SSE attach promotes a background job.
    Real server: --hold-stage detect pins job A on the GPU until it is cancelled/restarted."""

    def _jobs(self, m, n, tag):
        out = []
        for i in range(n):
            d = m.upload(real_page(i, f"e1-{tag}-{i}"))
            out.append(m.json("POST", "/jobs", {"image": {"sha256": d}})[1]["id"])
        return out

    def _get(self, m, jid):
        return m.json("GET", f"/jobs/{jid}")[1]

    def _started(self, m, jid):
        st = self._get(m, jid)
        return st["state"] in ("running", "done") and st["stage"] is not None

    def _free_after(self, action, tag):
        with MockProc("--delay", "2.0", hold="detect") as m:
            a, b = self._jobs(m, 2, tag)
            self.assertTrue(wait_until(lambda: self._get(m, a)["state"] == "running", timeout=60))
            self.assertEqual(self._get(m, b)["queue_position"], 1)
            t = time.monotonic()
            action(m, a)
            self.assertTrue(wait_until(lambda: self._started(m, b), timeout=30, step=0.005), self._get(m, b))
            dt = (time.monotonic() - t) * 1000
            print(f"\n[E1] {tag} -> next job's first stage: {dt:.0f} ms", file=sys.stderr)
            self.assertLess(dt, 1500, f"{tag} did not free the GPU quickly")
            return m, a, b

    def test_cancel_running_frees_gpu(self):
        def cancel(m, a):
            st = m.json("DELETE", f"/jobs/{a}")[1]
            self.assertEqual(st["state"], "cancelled")
        self._free_after(cancel, "cancel")

    def test_force_running_frees_gpu(self):
        def force(m, a):
            s, st, _ = m.json("POST", "/jobs", {"image": {"sha256": sha(real_page(0, "e1-force-0"))}, "force": True})
            self.assertEqual((s, st["id"]), (200, a))
        self._free_after(force, "force")

    def test_cancel_interrupts_running_model_call(self):
        """E9: no hold; CPU-only so detect's model call runs for seconds. DELETE mid-call must stop
        the call itself (ORT terminate), not wait for it to finish."""
        if not target():
            self.skipTest("real server only (the mock has no model calls)")
        with MockProc("--no-gpu") as m:
            a, b = self._jobs(m, 2, "interrupt")
            self.assertTrue(wait_until(lambda: self._get(m, a)["stage"] == "detect", timeout=120, step=0.01))
            time.sleep(0.4)  # inside the detector's main graph (~2-4 s on CPU)
            t = time.monotonic()
            self.assertEqual(m.json("DELETE", f"/jobs/{a}")[1]["state"], "cancelled")
            self.assertTrue(wait_until(lambda: self._started(m, b), timeout=60, step=0.005), self._get(m, b))
            dt = (time.monotonic() - t) * 1000
            print(f"\n[E9] cancel mid-call -> next job's first stage: {dt:.0f} ms", file=sys.stderr)
            self.assertLess(dt, 1000, "cancel waited for the running model call")
            # the queue stays consistent: B runs to the end
            self.assertTrue(wait_until(lambda: self._get(m, b)["state"] == "done", timeout=180), self._get(m, b))

    def test_cancel_queued_removes_it(self):
        with MockProc("--delay", "2.0", hold="detect") as m:
            a, b, c = self._jobs(m, 3, "cq")
            self.assertTrue(wait_until(lambda: self._get(m, a)["state"] == "running", timeout=60))
            st = m.json("DELETE", f"/jobs/{b}")[1]
            self.assertEqual((st["state"], st["queue_position"]), ("cancelled", None))
            self.assertTrue(wait_until(lambda: self._get(m, c)["queue_position"] == 1, timeout=5))
            m.json("DELETE", f"/jobs/{a}")
            self.assertTrue(wait_until(lambda: self._started(m, c), timeout=30))
            self.assertEqual(self._get(m, b)["state"], "cancelled")

    def test_sse_attach_promotes_background_job(self):
        with MockProc("--delay", "2.0", "--ping", "0.2", hold="detect") as m:
            a, b, c = self._jobs(m, 3, "promote")
            self.assertTrue(wait_until(lambda: self._get(m, a)["state"] == "running", timeout=60))
            self.assertEqual([self._get(m, x)["queue_position"] for x in (b, c)], [1, 2])
            stop = threading.Event()
            got = {}
            t0 = time.monotonic()

            def watch():
                def until(out):
                    for e in out:
                        if isinstance(e, dict) and e["data"].get("queue_position") == 1 and "seen" not in got:
                            got["seen"] = (time.monotonic() - t0) * 1000
                    return stop.is_set()
                m.sse(c, keep_comments=True, until=until, timeout=60)

            th = threading.Thread(target=watch, daemon=True)
            th.start()
            try:
                self.assertTrue(wait_until(lambda: self._get(m, c)["queue_position"] == 1, timeout=10, step=0.005))
                dt = (time.monotonic() - t0) * 1000
                self.assertEqual(self._get(m, b)["queue_position"], 2)
                print(f"\n[E1] SSE attach -> queue_position 1 (GET): {dt:.0f} ms; in stream: "
                      f"{got.get('seen', float('nan')):.0f} ms", file=sys.stderr)
                # the engine honours it: freeing the GPU runs the promoted job first
                m.json("DELETE", f"/jobs/{a}")
                self.assertTrue(wait_until(lambda: self._started(m, c), timeout=30), self._get(m, c))
                self.assertEqual(self._get(m, b)["state"], "queued")
            finally:
                stop.set()
                th.join(5)


class _Chat(BaseHTTPRequestHandler):
    """Recording OpenAI-compatible endpoint: answers every block id, after `delay` seconds."""
    calls: list = []
    delay = 0.0

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        user = next((m["content"] for m in body.get("messages", []) if m.get("role") == "user"), "")
        if isinstance(user, list):
            user = next((p.get("text", "") for p in user if p.get("type") == "text"), "")
        try:
            u = json.loads(user)
        except ValueError:
            u = {}
        _Chat.calls.append(u)
        time.sleep(_Chat.delay)
        ids = list((u.get("blocks") or {}).keys())
        out = json.dumps({"choices": [{"message": {"content": json.dumps({i: "x" for i in ids})},
                                       "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class ConcurrentContext(unittest.TestCase):
    """CD: page B queued behind a running page A; B's job_state.context_used must describe the context
    its prompt actually got (chosen at translate time), never a later recompute."""

    def test_context_used_matches_prompt(self):
        import os
        if not os.environ.get("SUMI_PROTOCOL_TARGET"):
            self.skipTest("real server only (the prompt is observed at the chat endpoint)")
        chat = ThreadingHTTPServer(("127.0.0.1", 0), _Chat)
        threading.Thread(target=chat.serve_forever, daemon=True).start()
        _Chat.calls, _Chat.delay = [], 1.0
        cfg = ("[translate.route]\ndefault = \"mock\"\n\n[translate.profiles.mock]\npreset = \"custom\"\n"
               f"base_url = \"http://127.0.0.1:{chat.server_address[1]}/v1\"\nmodel = \"m\"\n")
        try:
            with MockProc(config=cfg) as m:
                series, key = sha(b"conc-s"), sha(b"conc-k")
                opts = {"stages": ["detect", "ocr", "translate"]}
                pos = lambda p: {"series": series, "chapter": 103.0, "chapter_key": key, "page": p}
                a = m.upload(real_page(0, "conc-A"))
                b = m.upload(real_page(1, "conc-B"))
                _, ja, _ = m.json("POST", "/jobs", {"image": {"sha256": a}, "options": opts,
                                                    "context": {"position": pos(0), "depth": 0}})
                self.assertTrue(wait_until(lambda: m.json("GET", f"/jobs/{ja['id']}")[1]["state"] != "queued",
                                           timeout=60))
                _, jb, _ = m.json("POST", "/jobs", {"image": {"sha256": b}, "options": opts,
                                                    "context": {"position": pos(1), "depth": 2}})
                sa = sb = None
                for _ in range(12):
                    sa = sa if sa and sa["state"] == "done" else m.json("GET", f"/jobs/{ja['id']}?wait=30")[1]
                    sb = m.json("GET", f"/jobs/{jb['id']}?wait=30")[1]
                    if sa["state"] == "done" and sb["state"] == "done":
                        break
                self.assertEqual((sa["state"], sb["state"]), ("done", "done"), (sa, sb))
                with_ctx = [c["context"] for c in _Chat.calls if c.get("context")]
                # page A (depth 0) = the largest prompt without context (SFX calls are smaller)
                a_calls = [c for c in _Chat.calls if c.get("blocks") and not c.get("context")]
                a_src = list(max(a_calls, key=lambda c: len(c["blocks"]))["blocks"].values()) if a_calls else []
                used = sb.get("context_used")
                self.assertIsNotNone(used, sb)
                if used:
                    self.assertEqual(used, [{"chapter": 103.0, "page": 0, "kind": "source"}])
                    self.assertTrue(with_ctx, "context_used names page 0 but no prompt carried context")
                    # the context is page A's dialogue source (it may also carry script-less lines A's
                    # own prompt skipped); never empty, never another page's text
                    self.assertTrue(a_src and all(set(a_src) <= set(c) for c in with_ctx), (with_ctx, a_src))
                else:
                    self.assertEqual(with_ctx, [], "a prompt carried context that context_used does not report")
                print(f"\n  concurrent: B context_used={used} prompts_with_context={len(with_ctx)}",
                      file=sys.stderr)
        finally:
            chat.shutdown()
            chat.server_close()


if __name__ == "__main__":
    import os
    import sys
    for flag, env in (("--target-args", "SUMI_PROTOCOL_TARGET_ARGS"), ("--target", "SUMI_PROTOCOL_TARGET")):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            os.environ[env] = sys.argv[i + 1]
            del sys.argv[i:i + 2]
    unittest.main()