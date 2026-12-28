# Sumi protocol v1

Status: **draft for owner review** (2026-12-28). Written by the orchestrator after P0/P1. Supersedes the earlier sketch.

## Design rules
- **Small.** 7 endpoints. Anything not needed by the Tachi connector's first release is out.
- **One unit of work = one page.** A chapter is just N page jobs. No server-side chapter/project state.
- **Content-addressed everything.** Images, patches and results are blobs named by SHA-256. Caching, dedupe and
  "already have it" checks all fall out of that.
- **Idempotent jobs.** A job's id is derived from its inputs, so asking twice for the same page + options is free and
  returns the same job (or the cached result).
- **Server renders everything** (D5). The client only composites images it receives.
- **Language-agnostic** (D7). BCP-47 codes everywhere.
- **Stateless reconnect.** An SSE (re)connect always starts with a full snapshot. No event replay buffers, no
  `Last-Event-ID` bookkeeping.

## Transport and auth
- HTTP/1.1 or HTTP/2, JSON bodies (UTF-8), base path `/v1`.
- `Authorization: Bearer <token>` on every request. Missing/wrong → `401`. Token is set in the server config.
- Streaming: Server-Sent Events (`text/event-stream`), `Cache-Control: no-cache, no-transform`, a `: ping` comment
  every 15 s. README documents nginx (`proxy_buffering off`, long read timeout) and Cloudflare.
- Geometry: integer pixels in the **source image** coordinate space, rects as `[x, y, w, h]`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/info` | Server version, capabilities, defaults. Also the connection test. |
| HEAD | `/v1/blobs/{sha256}` | Does the server have this blob? `200` / `404`. |
| PUT | `/v1/blobs/{sha256}` | Upload a blob (raw bytes). Server verifies the hash → `400 hash_mismatch` if wrong. |
| GET | `/v1/blobs/{sha256}` | Download a blob (patches, results). `ETag` = hash, `Cache-Control: immutable`. |
| POST | `/v1/jobs` | Create (or find) a page job. |
| GET | `/v1/jobs/{id}` | Job state. `?wait=<seconds>` (max 60) long-polls until done/failed. |
| GET | `/v1/jobs/{id}/events` | SSE stream of the job (stream mode). |
| DELETE | `/v1/jobs/{id}` | Cancel. Other clients waiting on the same job keep it alive (refcount). |

### GET /v1/info
```json
{
  "protocol": 1,
  "server": "sumi 0.7.0",
  "device": "cuda",
  "languages": { "source": ["ja", "zh", "ko", "en"], "target": ["en", "..."] },
  "formats": ["webp", "jpeg", "png"],
  "stages": ["detect", "ocr", "inpaint", "translate", "letter", "sfx"],
  "defaults": { "target_lang": "en", "format": "webp", "quality": 95 },
  "server_fetch": true,
  "context": { "default_depth": 1, "max_depth": 8 },
  "models": { "ocr": ["charspot-v2-base*", "hayai-v2.7"], "inpaint": ["lama-ogkalu*", "lama-liiesl-int8"] },
  "max_upload_bytes": 52428800
}
```
The connector builds its settings choices (languages, formats, stage toggles) from this response; nothing is hard-coded
on the phone.

### POST /v1/jobs
```json
{
  "image": { "sha256": "…" },
  "options": {
    "source_lang": "ja",
    "target_lang": "en",
    "stages": ["detect", "ocr", "inpaint", "translate", "letter", "sfx"],
    "format": "webp",
    "quality": 95,
    "debug_boxes": false
  },
  "context": {
    "position": { "series": "<sha256>", "chapter": 101.0, "chapter_key": "<sha256>", "page": 3 },
    "depth": 3,
    "client": "tachiyomisy/1.13", "source_id": "…", "manga": "…"
  },
  "force": false
}
```
- `image` is **either** `{ "sha256" }` (blob already uploaded, D8 default) **or** a server-fetch request (D8 opt-in):
  `{ "url": "https://…", "headers": { "User-Agent": "…", "Cookie": "…" } }`. Headers are used once and never stored
  or logged.
- `options.source_lang` may be `"auto"`. `stages` omitted = all. `format`/`quality` apply to patches and the result
  (one shared value, D9).
- `context.position` drives cross-page context (see below). `client`/`source_id`/`manga` are for logs and errors only.
  Nothing in `context` is part of the job id. `force: true` re-runs a done job ("retranslate").
- Job id = SHA-256 of (image sha256 + canonical options + server engine version). Server-fetch jobs use the URL until
  the image is fetched; then they resolve to the same id as an uploaded copy.

Responses:
- `201` new job, or `200` existing job (running or done): `{ "id": "…", "state": "queued|running|done|failed", "result": "<sha256>|null" }`.
- `409 { "code": "blob_missing" }` – upload the image with `PUT /v1/blobs/{sha256}` and retry.

Client flow (upload mode): `HEAD blob` → `PUT` only if `404` → `POST /v1/jobs`. Upload bytes are the source file as-is
unless re-encoding at the shared format/quality makes them smaller (D9 auto rule).

### Job state (GET /v1/jobs/{id})
```json
{
  "id": "…", "state": "running",
  "stage": "inpaint", "queue_position": 0,
  "size": [1110, 1600],
  "result": null,
  "error": null
}
```
`result` is the final image blob hash once `state = done`. A done job's result is also the cache: a later identical
`POST` returns `200` with `state: done` immediately.

### SSE: GET /v1/jobs/{id}/events
First event is always `snapshot` (everything so far), then incremental events, then `done` or `failed` and the server
closes the stream.

| Event | Data |
|---|---|
| `snapshot` | `{ state, stage, size, blocks: [...], patches: [...] }` |
| `stage` | `{ stage, queue_position }` |
| `blocks` | `{ blocks: [ { id, kind: "dialogue"|"caption"|"sfx", rect, polygon?, source?, translation? } ] }` – sent after detect, re-sent with `source` after OCR and `translation` after translate |
| `patch` | `{ seq, rect, layer: "plate"|"text"|"sfx", blob }` |
| `done` | `{ result: "<sha256>" }` |
| `failed` | `{ error: { ... } }` (see Errors) |

Client composition: draw the page, then each `patch` image at its `rect` in `seq` order (`plate` patches erase text,
`text`/`sfx` patches letter it). `done` replaces everything with the result blob. Block outlines are drawn only when
the user enabled "show boxes". Block text exists for accessibility, the error dialog and debugging; the client never
lays text out itself (D5).

## Cross-page context (D19)
- The client says **where** a page sits, never what came before it: `context.position = { series, chapter, chapter_key, page }`.
  - `series`: opaque, SHA-256(source_id + "\n" + manga url), computed on the phone.
  - `chapter`: Tachi chapter number; unknown (-1) → no cross-chapter context. `chapter_key`: SHA-256 of the chapter url
    (separates duplicate scanlator uploads of one number). `page`: 0-based index.
- The server keeps a small index (series, chapter_key, chapter, page) → job. Neighbours are computed, not sent:
  previous = page-1; for page 0, the last indexed page of the nearest lower chapter number in the same series.
  No phone-side storage, no hashing of pages that aren't loaded yet, works for online chapters.
- Defaults from P1g: depth 1, previous **source text only**, no lookahead, batch 1, `context_wait_ms` 0 – a page never
  waits for another page's translation. Kinds below stay in the spec for depth > 1 / future glossary work.
- At translate time the server takes up to `depth` previous pages (default and max in `/v1/info`, 0 = off) plus the next
  page: translated → source + translation; OCR'd only → source text; never seen → skipped. It never runs vision on a
  page only to build context.
- Latency rules:
  - Vision (GPU) runs ahead of and independent from context; only the translate step is ordered per series.
  - Translate waits for the previous page only if that page's translate is already running or ready, capped at
    `context_wait_ms` (server config, ~one LLM call). Otherwise it uses what exists.
  - A watched (stream) page never waits on background pages beyond the cap.
  - Background chapters: consecutive pages whose vision is done are translated in one LLM call (batch size from config).
- The result's job state includes `context_used: [{ chapter, page, kind: "translation"|"source" }]` (shown in the details
  dialog). A page translated with little context is not re-translated automatically; the user can retranslate (`force`).
- Planned only if P1g shows name/term drift that window context doesn't fix: a per-series glossary keyed by `series`
  (the index already provides the key, so this is an addition, not a redesign).

## Errors
Every non-2xx response and every `failed` event carries:
```json
{ "code": "fetch_forbidden", "message": "…", "stage": "fetch", "retryable": false, "request_id": "…" }
```

| Code | Retryable | Meaning / client action |
|---|---|---|
| `unauthorized` | no | Bad token. |
| `bad_request` | no | Malformed request. |
| `blob_missing` | yes | Upload the image, retry. |
| `hash_mismatch` | yes | Upload was corrupted, retry. |
| `too_large` / `unsupported_image` | no | Image rejected. |
| `fetch_forbidden` / `fetch_bad_image` | no | **Deterministic server-fetch failure → add the source to the blacklist and retry by upload** (D8). |
| `fetch_timeout` | yes | Transient; retry (by upload if it repeats). Never blacklists. |
| `busy` | yes | Queue full; retry after `Retry-After`. |
| `cancelled` | yes | Job was cancelled. |
| `internal` | yes | Server bug; shown in the long-press details dialog (D12). |

## Server behaviour the client can rely on
- **Priority.** Jobs from a `stream` subscriber (someone is watching) run before queued background jobs.
- **One GPU queue** with admission control (P0b/P0b2 saw out-of-memory under parallel load). Fair round-robin between
  clients.
- **Retention.** Blobs and job results are kept in an LRU disk cache with a configurable size; job metadata expires
  with them. A client that gets `404` for a result just posts the job again.
- **Never persisted:** server-fetch headers/cookies.

## Out of scope for v1 (add only when needed)
- Chapter-level jobs (a chapter is N page jobs; cross-page context comes from `context.position`).
- Editing/re-rendering a page with user-corrected text.
- WebSocket, binary streaming, resumable uploads (tus).
- Multiple users / per-user tokens.

## Resolved review points (owner, 2026-12-28)
- O1: patches are streamed **per bubble**. O2: `debug_boxes` **stays** on the server.

## Old open points
- O1 Patch granularity: one patch per block (proposed) vs per stage. Per block gives the live "text appears bubble by
  bubble" effect the owner asked for.
- O2 `debug_boxes` only toggles drawing on the client; should it exist on the server at all? (Proposed: drop it; boxes
  always come with `blocks`.)
