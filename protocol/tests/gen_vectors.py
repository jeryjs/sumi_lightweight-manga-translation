#!/usr/bin/env python3
"""Regenerate protocol/vectors/ from the running mock (stdlib only).

    python protocol/tests/gen_vectors.py

Each vector file is {"def": "<$defs name in schema/v1.json>", "http": {...}?, "value": ...}.
Every value comes from a real mock exchange, except errors the mock cannot produce in
one process run (marked "synthetic": true; still built with the mock's error_obj()).
request_id values are replaced by fixed strings so diffs stay readable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protolib import ROOT, MockProc, Validator, mock_server, sha, test_png  # noqa: E402

OUT = ROOT / "vectors"
SERIES = sha(b"eh-source\nhttps://example.org/g/1")
CH_KEY = sha(b"https://example.org/g/1/ch101")


def scrub(v):
    if isinstance(v, dict):
        return {k: ("req-0001" if k == "request_id" else scrub(x)) for k, x in v.items()}
    if isinstance(v, list):
        return [scrub(x) for x in v]
    return v


def main():
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.json"):
        old.unlink()
    val = Validator.load(strict=True)
    written = []

    def put(name, definition, value, http=None, synthetic=False):
        value = scrub(value)
        errs = val.errors(value, definition)
        if errs:
            raise SystemExit(f"{name}: does not validate as {definition}: {errs[:3]}")
        doc = {"def": definition}
        if http:
            doc["http"] = http
        if synthetic:
            doc["synthetic"] = True
        doc["value"] = value
        (OUT / f"{name}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(name)

    page = test_png(400, 600)
    with MockProc("--delay", "0.3", "--patch-delay", "0.05") as m:
        s, info, _ = m.json("GET", "/info")
        put("info", "info", info, {"method": "GET", "path": "/v1/info", "status": s})

        d = m.upload(page)
        req = {
            "image": {"sha256": d},
            "options": {"source_lang": "ja", "target_lang": "en",
                        "stages": ["detect", "ocr", "translate", "inpaint", "letter", "sfx"],
                        "format": "png", "quality": 95, "debug_boxes": False},
            "context": {"position": {"series": SERIES, "chapter": 101.0, "chapter_key": CH_KEY, "page": 3},
                        "depth": 1, "client": "tachiyomisy/1.13", "source_id": "1234567890", "manga": "Example"},
            "force": False,
        }
        put("job_create_request.upload", "job_create_request", req, {"method": "POST", "path": "/v1/jobs"})
        put("job_create_request.server_fetch", "job_create_request",
            {"image": {"url": "https://example.org/img/p3.webp",
                       "headers": {"User-Agent": "Mozilla/5.0", "Cookie": "ipb_member_id=1; ipb_pass_hash=x"}},
             "options": {"target_lang": "en"}},
            {"method": "POST", "path": "/v1/jobs"})
        put("job_create_request.minimal", "job_create_request", {"image": {"sha256": d}})

        s, created, _ = m.json("POST", "/jobs", req)
        assert s == 201, (s, created)
        events, _, _ = m.sse(created["id"])
        put("job_create_response.new", "job_create_response", created, {"method": "POST", "path": "/v1/jobs", "status": s})
        put("sse.full_page", "sse_transcript", events, {"method": "GET", "path": "/v1/jobs/{id}/events", "status": 200})

        s, again, _ = m.json("POST", "/jobs", req)
        put("job_create_response.cached", "job_create_response", again, {"method": "POST", "path": "/v1/jobs", "status": s})
        s, st, _ = m.json("GET", f"/jobs/{created['id']}?wait=5")
        put("job_state.done", "job_state", st, {"method": "GET", "path": "/v1/jobs/{id}?wait=5", "status": s})

        # running state (another page, polled mid-pipeline)
        d2 = m.upload(test_png(400, 600, (230, 230, 250)))
        s, c2, _ = m.json("POST", "/jobs", {"image": {"sha256": d2}})
        import time
        time.sleep(0.7)
        s, st2, _ = m.json("GET", f"/jobs/{c2['id']}")
        put("job_state.running", "job_state", st2, {"method": "GET", "path": "/v1/jobs/{id}", "status": s})
        s, cx, _ = m.json("DELETE", f"/jobs/{c2['id']}")
        put("job_state.cancelled", "job_state", cx, {"method": "DELETE", "path": "/v1/jobs/{id}", "status": s})

        # real error responses
        for name, call in {
            "unauthorized": lambda: m.json("GET", "/info", token="wrong"),
            "bad_request": lambda: m.json("POST", "/jobs", {"image": {}}),
            "blob_missing": lambda: m.json("POST", "/jobs", {"image": {"sha256": "0" * 64}}),
            "hash_mismatch": lambda: m.json("PUT", f"/blobs/{'1' * 64}", raw=b"not that"),
            "unsupported_image": lambda: (m.upload(b"plain text, not an image"),
                                           m.json("POST", "/jobs", {"image": {"sha256": sha(b"plain text, not an image")}}))[1],
            "not_found": lambda: m.json("GET", f"/jobs/{'2' * 64}"),
        }.items():
            s, body, _ = call()
            put(f"error.{name}", "error", body, {"status": s})

    with MockProc("--busy") as m:
        d = m.upload(page)
        s, body, h = m.json("POST", "/jobs", {"image": {"sha256": d}})
        put("error.busy", "error", body, {"status": s, "headers": {"Retry-After": h.get("Retry-After")}})
    with MockProc("--max-upload", "100") as m:
        s, body, _ = m.json("PUT", f"/blobs/{sha(page)}", raw=page)
        put("error.too_large", "error", body, {"status": s})
    for mode in ("forbidden", "bad_image", "timeout"):
        # fetch is the job's first stage: POST answers 201 at once, the error arrives in job state / SSE
        with MockProc("--fail-fetch", mode) as m:
            s, c, _ = m.json("POST", "/jobs", {"image": {"url": "https://example.org/p.webp"}})
            assert s == 201, (s, c)
            if mode == "forbidden":
                put("job_create_response.server_fetch", "job_create_response", c,
                    {"method": "POST", "path": "/v1/jobs", "status": s})
            _, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=10")
            put(f"error.fetch_{mode}", "error", st["error"], {"via": "job_state.error"})
    with MockProc("--delay", "0.05", "--fail-stage", "inpaint", "--fail-code", "internal") as m:
        d = m.upload(page)
        s, c, _ = m.json("POST", "/jobs", {"image": {"sha256": d}})
        events, _, _ = m.sse(c["id"])
        put("sse.failed_internal", "sse_transcript", events, {"method": "GET", "path": "/v1/jobs/{id}/events"})
        put("error.internal", "error", events[-1]["data"]["error"], {"via": "sse failed"})
    with MockProc("--delay", "0.3") as m:
        d = m.upload(page)
        s, c, _ = m.json("POST", "/jobs", {"image": {"sha256": d}})
        s, st, _ = m.json("DELETE", f"/jobs/{c['id']}")
        put("error.cancelled", "error", st["error"], {"via": "job_state.error after DELETE"})

    # T3: a page whose translation partly failed: done but partial, and the next POST reruns it
    with MockProc("--delay", "0.02", "--partial") as m:
        d = m.upload(test_png(400, 600, (240, 220, 220)))
        s, c, _ = m.json("POST", "/jobs", {"image": {"sha256": d}})
        events, _, _ = m.sse(c["id"])
        assert events[-1]["data"].get("partial") is True, events[-1]
        put("sse.partial", "sse_transcript", events, {"method": "GET", "path": "/v1/jobs/{id}/events"})
        s, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=5")
        put("job_state.partial", "job_state", st, {"method": "GET", "path": "/v1/jobs/{id}?wait=5", "status": s})
        s, again, _ = m.json("POST", "/jobs", {"image": {"sha256": d}})
        assert again["result"] is None, again
        put("job_create_response.partial_rerun", "job_create_response", again,
            {"method": "POST", "path": "/v1/jobs", "status": s})

    # cross-page context: two pages of one chapter
    with MockProc("--delay", "0.02") as m:
        for p in (0, 1):
            d = m.upload(test_png(400, 600, (200 + p, 200, 200)))
            body = {"image": {"sha256": d}, "context": {"position": {"series": SERIES, "chapter": 101.0,
                                                                   "chapter_key": CH_KEY, "page": p}}}
            s, c, _ = m.json("POST", "/jobs", body)
            s, st, _ = m.json("GET", f"/jobs/{c['id']}?wait=10")
        assert st["context_used"], st
        put("job_state.context_used", "job_state", st)

    put("context.position", "position", {"series": SERIES, "chapter": -1, "chapter_key": CH_KEY, "page": 0})
    missing = set(mock_server.RETRYABLE) - {n.split(".", 1)[1] for n in written if n.startswith("error.")}
    if missing:
        raise SystemExit(f"no vector for error codes: {sorted(missing)}")
    print(f"wrote {len(written)} vectors to {OUT}")


if __name__ == "__main__":
    main()