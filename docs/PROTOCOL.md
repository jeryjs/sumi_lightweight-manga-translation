# Sumi protocol v1

Status: **draft for owner review** (2026-12-28). Written by the orchestrator after P0/P1; P1i resolved the 13 spec
findings of the P1h protocol kit. Machine-checkable companion: `protocol/` (schema, vectors, mock, tests).
Tiebreaker for every open choice: **lowest latency for the reader**.

## Design rules
- **Small.** 8 endpoints (7 paths). Anything not needed by the Tachi connector's first release is out.
- **One unit of work = one page.** A chapter is just N page jobs. No server-side chapter/project state.
- **Content-addressed everything.** Images, patches and results are blobs named by SHA-256. Caching, dedupe and
  "already have it" checks all fall out of that.
- **Idempotent jobs.** A job's id is derived from its inputs, so asking twice for the same page + options is free and
  returns the same job (or the cached result).
- **Server renders everything** (D5). The client only composites images it receives.
- **Language-agnostic** (D7). BCP-47 codes everywhere.
- **Stateless reconnect.** An SSE (re)connect always starts with a full snapshot. No event replay buffers, no
  `Last-Event-ID` bookkeeping.
- **Forward-compatible JSON.** Receivers ignore unknown fields and unknown SSE event names. Only the `error` object is
  closed. A new field never needs a protocol bump; a changed meaning does.

## Transport and auth
- HTTP/1.1 or HTTP/2, JSON bodies (UTF-8), base path `/v1`.
- **Connection reuse (latency).** Clients keep one pooled connection per server (HTTP/1.1 keep-alive, or a single
  HTTP/2 connection). TLS/TCP setup is ~1–3 RTT per new connection, which is more than a whole `HEAD`. A reverse
  proxy in front of Sumi should speak HTTP/2 to the phone; an SSE stream then shares the connection with blob GETs
  instead of using one of HTTP/1.1's ~6 per-host slots.
- `Authorization: Bearer <token>` on every request. Missing/wrong → `401`. Token is set in the server config.
- Streaming: Server-Sent Events (`text/event-stream`), `Cache-Control: no-cache, no-transform`, a `: ping` comment
  every 15 s. README documents nginx (`proxy_buffering off`, long read timeout) and Cloudflare.
- Geometry: integer pixels in the **source image** coordinate space. `size` = `[width, height]`, rects =
  `[x, y, w, h]`, polygon points = `[x, y]`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/info` | Server version, capabilities, defaults. Also the connection test. |
| HEAD | `/v1/blobs/{sha256}` | Does the server have this blob? `200` / `404`. |
| PUT | `/v1/blobs/{sha256}` | Upload a blob (raw bytes). `201` new, `200` already had it. Server verifies the hash → `400 hash_mismatch`. |
| GET | `/v1/blobs/{sha256}` | Download a blob (patches, results). `ETag` = hash, `Cache-Control: immutable`. |
| POST | `/v1/jobs` | Create (or find) a page job. Never blocks on work. |
| GET | `/v1/jobs/{id}` | Job state. `?wait=<seconds>` long-polls until the job is terminal. |
| GET | `/v1/jobs/{id}/events` | SSE stream of the job (stream mode). `?inline=<bytes>` inlines small patches. |
| DELETE | `/v1/jobs/{id}` | Cancel (refcounted, see Jobs). Returns the job state. |

### GET /v1/info
```json
{
  "protocol": 1,
  "server": "sumi 0.7.0",
  "device": "cuda",
  "languages": { "source": ["ja", "zh", "ko", "en"], "target": ["en", "..."] },
  "formats": ["webp", "jpeg", "png"],
  "stages": ["detect", "ocr", "translate", "inpaint", "letter", "sfx"],
  "defaults": { "source_lang": "auto", "target_lang": "en", "format": "webp", "quality": 95 },
  "server_fetch": true,
  "context": { "default_depth": 1, "max_depth": 8, "kinds": ["source"], "lookahead": 0, "batch": 1, "wait_ms": 0 },
  "models": { "ocr": ["charspot-v2-base*", "hayai-v2.7"], "inpaint": ["lama-ogkalu*", "lama-liiesl-int8"] },
  "max_upload_bytes": 52428800,
  "max_wait_s": 60,
  "max_inline_bytes": 262144
}
```
The connector builds its settings choices (languages, formats, stage toggles) from this response; nothing is hard-coded
on the phone. `stages` is in **run order**. `models`: a trailing `*` marks the active model. `context` is server config
(see Cross-page context). Clients cache `/v1/info` per server and refresh it on connect, not per page.

### POST /v1/jobs
```json
{
  "image": { "sha256": "…" },
  "options": {
    "source_lang": "ja",
    "target_lang": "en",
    "stages": ["detect", "ocr", "translate", "inpaint", "letter", "sfx"],
    "format": "webp",
    "quality": 95,
    "debug_boxes": false
  },
  "context": {
    "position": { "series": "<sha256>", "chapter": 101.0, "chapter_key": "<sha256>", "page": 3 },
    "depth": 1,
    "client": "tachiyomisy/1.13", "source_id": "…", "manga": "…"
  },
  "priority": "stream",
  "force": false
}
```
- `image` is **either** `{ "sha256" }` (blob already uploaded, D8 default) **or** a server-fetch request (D8 opt-in):
  `{ "url": "https://…", "headers": { "User-Agent": "…", "Cookie": "…" } }`. Headers are used once and never stored
  or logged.
- `options` are all optional; see "Canonical options". `format`/`quality` apply to patches and the result (one shared
  value, D9). `debug_boxes` draws block outlines into the result (server-side, O2).
- `context.position` drives cross-page context (see below). `depth` overrides `info.context.default_depth`
  (> `max_depth` → `400 bad_request`). `client`/`source_id`/`manga` are for logs and errors only. Nothing in `context`
  is part of the job id.
- `priority: "stream"` (optional) = the user is looking at this page; the job is queued as if an SSE subscriber were
  attached, without waiting for the stream to open (saves the POST→SSE gap in queue order). The server holds that
  priority for a short configured time (mock: 30 s) unless an SSE subscriber takes over. Default `background`. Not
  part of the job id.
- `force: true` re-runs the job (retranslate), see Jobs.

**Responses** (body `{ "id", "state", "result" }`; `result` is the result blob hash once `done`, else `null`):
- `201` – a new job was created.
- `200` – the job already existed (any state; see Jobs for what a POST does to it). A `done` job answers immediately
  with its `result` – that is the cache hit.
- `409 blob_missing` – upload the image with `PUT /v1/blobs/{sha256}` and retry. `400`, `401`, `503 busy` – see Errors.

POST never waits for work: not for the GPU, not for a server fetch. Everything after admission is reported through
job state / SSE.

**Client flow (upload mode).** Default: `HEAD blob` → `PUT` only if `404` → `POST /v1/jobs`. Latency shortcuts, both
valid because blobs are content-addressed and PUT is idempotent:
- *Optimistic POST:* POST first; on `409 blob_missing`, PUT then POST again. Best when the server likely has the page
  (re-read, retranslate, shared library): 1 round trip instead of 2.
- *Confident PUT:* skip the `HEAD` and PUT directly when the client knows the server cannot have it (first read of a
  fresh chapter). Costs the upload bytes if wrong, saves one round trip.

Upload bytes are the source file as-is unless re-encoding at the shared format/quality makes them smaller (D9 auto rule).

### Canonical options and job id
Job id = SHA-256 of `image_sha256 + "\n" + canonical_options + "\n" + engine_version`, where **canonical options** is
the JSON object
- with **every** option present (omitted ones filled from `info.defaults`; `stages` omitted = all; `debug_boxes`
  default `false`),
- with `stages` replaced by its dependency closure in run order (see Stages),
- serialised with **sorted keys**, no whitespace (`separators=(",", ":")`), UTF-8.

So `{}`, the explicit defaults and any stage order or implied stage give the same id. Clients never compute the id;
they use the one the server returns. A server-fetch job is first identified by a URL id (same formula with
`"url\n" + url` in place of the image hash) until the image is fetched; see "Server fetch".

### Stages
Run order: `detect → ocr → translate → inpaint → letter → sfx` (translate before inpaint, so only translated blocks are
erased). Requesting a stage adds its dependencies:

| Stage | Needs | Output |
|---|---|---|
| `detect` | – | `blocks` (rects, kinds) |
| `ocr` | detect | `blocks` with `source` |
| `translate` | ocr | `blocks` with `translation` |
| `inpaint` | detect | `plate` patches (translated blocks; every block if `translate` is not run) |
| `letter` | translate, inpaint | `text` patches (dialogue/caption) |
| `sfx` | translate, inpaint | `plate` + `sfx` patches for SFX blocks |

Any non-empty subset is valid; empty → `400 bad_request`. Useful subsets: `[ocr]` (text only, no images),
`[translate]` (translations, no rendering), `[inpaint]` (raw cleaned page). The result blob is always produced.

### Jobs: states, refcount, cancel, force
States: `queued` → `running` → `done` | `failed` | `cancelled`.

- `stage`: the most recent stage started (`fetch`, a pipeline stage) or `null` before the first one.
- `queue_position`: `n ≥ 1` waiting in the GPU queue (1 = next), `0` running a stage, `null` otherwise (server fetch
  in progress, or terminal).
- **Refcount** = number of `POST`s for the current run that have not been cancelled. SSE subscribers do **not** count
  (a dropped stream must not cancel a page another client asked for). `DELETE` decrements it; at 0 the job ends in state
  **`cancelled`** with `error.code = "cancelled"` and its SSE streams get `failed`. `DELETE` on a terminal job is a no-op
  returning its state.
- **POST on an existing job:**

| Job state | `force: false` | `force: true` |
|---|---|---|
| `queued` / `running` | joins it (refcount +1) | **restarts it now** (refcount +1); a queued job keeps its place |
| `done` | returns the cached result | re-runs it (refcount = 1) |
| `failed` / `cancelled` | re-runs it (refcount = 1) | re-runs it |

- **Restart and streams.** When a job restarts (force or re-run), every open SSE stream immediately gets a fresh
  `snapshot` (empty `blocks`/`patches`), exactly as if it had reconnected, and continues with the new run. Clients
  therefore handle restarts with the reconnect code path and never see a mix of old and new patches.

### Server fetch
- POST answers at once (`201`, `state: running`, `stage: fetch`, `queue_position: null`) with the **URL id**. The
  download runs as the job's first stage, in parallel with any other page's GPU work, and is not counted in the GPU
  queue. Latency: the POST no longer costs a full source download (mock, 0.5 s source: POST 23 ms vs ≥ 500 ms).
- When the image arrives the job resolves to its **image id** (the id an upload of the same bytes would get). If that
  image job does not exist yet, the URL job becomes it and is queued; if it already exists (uploaded earlier, or the same
  image under another URL) the URL job follows it – no duplicate GPU work. Either way, the URL id keeps working for
  `GET`/`DELETE`/SSE, and an open SSE stream simply continues (with a new `snapshot` if it moved to an existing job).
  `GET /v1/jobs/{url_id}` returns the image job's state, so `id` in the body becomes the image id.
- A later POST with the same URL answers from the resolved job without downloading again.
- Fetch failures end the job as `failed` with `stage: "fetch"` and a `fetch_*` code (or `too_large`), delivered via job
  state / SSE – never as the POST response.

### Job state (GET /v1/jobs/{id})
```json
{
  "id": "…", "state": "running",
  "stage": "inpaint", "queue_position": 0,
  "size": [1110, 1600],
  "result": null,
  "error": null,
  "context_used": [{ "chapter": 101.0, "page": 2, "kind": "source" }]
}
```
`size` is `null` until known (server fetch). `result` is set only when `done`; `error` only when `failed`/`cancelled`.
`context_used` appears once translate has run.

`?wait=<seconds>`: returns as soon as the job is terminal, else after the wait. Values above `info.max_wait_s` (60) are
**clamped**, not rejected (a client asking for more just gets a shorter poll); non-numeric, negative or NaN →
`400 bad_request`. Long-poll is the fallback for clients without SSE; it only reports terminal states, so stream mode
is the low-latency path.

### SSE: GET /v1/jobs/{id}/events
First event is always `snapshot` (everything so far), then incremental events, then `done` or `failed` and the server
closes the stream.

| Event | Data |
|---|---|
| `snapshot` | `{ state, stage, queue_position, size, blocks: [...], patches: [...] }` |
| `stage` | `{ stage, queue_position }` – sent when a stage **starts** and when the queue position changes |
| `blocks` | `{ blocks: [ { id, kind: "dialogue"\|"caption"\|"sfx", rect, polygon?, source?, translation? } ] }` |
| `patch` | `{ seq, rect, layer: "plate"\|"text"\|"sfx", blob, data? }` |
| `done` | `{ result: "<sha256>" }` |
| `failed` | `{ error: { ... } }` – for `failed` **and** `cancelled` (`error.code` tells which) |

- `blocks` is the full list each time, sent **as soon as each stage's result exists**: after detect (rects only,
  before OCR starts – the client can show "found N bubbles"/outlines immediately), again with `source` after OCR,
  again with `translation` after translate. Block `id` is an integer, unique and stable within one run of the job
  (a restart may renumber).
- Patches are streamed **per bubble** (O1) as soon as each is encoded; `seq` is 0-based and gap-free within a run.
- `?inline=<bytes>` (optional, ≤ `info.max_inline_bytes`): patches whose blob is ≤ that size carry their bytes as
  base64 `data`, also inside `snapshot`. Saves one GET round trip per bubble (typically 3–15 per page) at ~33 % more
  bytes for those patches. `blob` is always present, so the client can still cache by hash. Without `inline` (or when a
  blob is bigger) the client GETs `/v1/blobs/{blob}`.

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
- **Behaviour is server config, published in `/v1/info.context`** (defaults from P1g; P1g2 is re-checking and may
  change the numbers, not the protocol):

| Key | P1g default | Meaning |
|---|---|---|
| `default_depth` | 1 | previous pages used (`context.depth` overrides, ≤ `max_depth`, 0 = off) |
| `kinds` | `["source"]` | what a neighbour contributes: its source text; `translation` added only if configured |
| `lookahead` | 0 | next pages used (0 = none) |
| `batch` | 1 | background pages translated per LLM call |
| `wait_ms` | 0 | how long translate may wait for a neighbour (0 = never; a page never waits for another page) |

- At translate time the server takes up to `depth` previous pages: a neighbour that has been OCR'd contributes what
  `kinds` allows; a neighbour not yet seen or not yet OCR'd is skipped. It never runs vision on a page only to build
  context.
- Latency rules:
  - Vision (GPU) runs ahead of and independent from context; only the translate step is ordered per series.
  - Translate waits for a neighbour at most `wait_ms` (default 0). Otherwise it uses what exists.
  - A watched (stream) page never waits on background pages beyond that cap.
  - With `batch` > 1, consecutive background pages whose vision is done are translated in one LLM call.
- The job state includes `context_used: [{ chapter, page, kind: "translation"|"source" }]` (shown in the details
  dialog). A page translated with little context is not re-translated automatically; the user can retranslate (`force`).
- Planned only if name/term drift remains: a per-series glossary keyed by `series` (the index already provides the key,
  so this is an addition, not a redesign).

## Errors
Every non-2xx response and every `failed` event carries:
```json
{ "code": "fetch_forbidden", "message": "…", "stage": "fetch", "retryable": false, "request_id": "…" }
```
`stage` is the stage the error happened in: `"fetch"`, a pipeline stage, or `null` for request-level errors. The error
object is closed (no extra fields). `request_id` is also sent as the `X-Request-Id` response header.

| Code | HTTP | Retryable | Meaning / client action |
|---|---|---|---|
| `unauthorized` | 401 | no | Bad token (`WWW-Authenticate: Bearer`). |
| `bad_request` | 400 | no | Malformed request (bad JSON, schema, unknown language, empty stages, bad `wait`). |
| `not_found` | 404 | no | Unknown job/blob/path. For a result blob or an expired job: just POST the job again. |
| `blob_missing` | 409 | yes | Upload the image, retry. |
| `hash_mismatch` | 400 | yes | Upload was corrupted, retry. |
| `too_large` | 413 | no | Image over `max_upload_bytes` (upload, or server fetch → job `failed`). |
| `unsupported_image` | 415 | no | Not a decodable image. |
| `fetch_forbidden` / `fetch_bad_image` | (job) | no | **Deterministic server-fetch failure → add the source to the blacklist and retry by upload** (D8). |
| `fetch_timeout` | (job) | yes | Transient; retry (by upload if it repeats). Never blacklists. |
| `busy` | 503 | yes | Queue full; retry after `Retry-After`. |
| `cancelled` | (job) | yes | Job was cancelled (state `cancelled`); POST again to re-run. |
| `internal` | 500 | yes | Server bug; shown in the long-press details dialog (D12). |

"(job)" codes only appear in job state `error` and SSE `failed`, never as an HTTP response (`fetch_*` because the
fetch runs after the POST answered). `HEAD` responses carry the status only.

## Server behaviour the client can rely on
- **Priority.** Jobs with a `stream` subscriber or `priority: "stream"` run before queued background jobs.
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

## Partial results (T3, 2026-12-31)
- `job_state` and the SSE `done` event carry an optional `partial: true` when some lines could not be translated
  (they keep their original pixels). Absent means complete.
- A partial job is never reused: the next create with the same inputs re-runs it. Clients must show partial results
  but must not cache them.

## /v1/info: tier and translators (P10, 2026-12-31)
- Two optional, read-only fields: `tier` (string, the model tier/preset in use, e.g. "gpu-8g") and `translators`
  (object: source language -> "local" | "none" | "<profile> (<model>)"). Absent on older servers and the mock.
- Clients show them; they never choose models. `context.depth` stays a per-request client parameter, clamped to
  `info.context.max_depth` (above it: 400).

## Instructions, page image, capabilities (C1, 2027-01-01; D43/D44)
- `options.instructions`: optional string, max 2000 chars, trimmed; omitted = server default; "" turns it off.
- `options.vision`: optional bool; sends the current page (1024 px long side) to a vision-capable translator.
- Both are part of the canonical options, so they change the job id.
- `/v1/info`: `defaults.instructions`, `defaults.vision`, and `translator_features` per source language
  (`{instructions, vision}`). Clients show the controls only when advertised.

## Pairing (P11, 2027-01-01; D45)
- `sumi serve` and the TUI show a QR of a versioned pairing payload (address + token) and write a PNG of it in the
  data dir. Exact payload format: .references/reports/p11.md (to be folded in here in the docs pass).
