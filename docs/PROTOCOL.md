# Sumi protocol v1 (draft; finalised in P1)

Transport: HTTP(S) + Server-Sent Events. Auth: `Authorization: Bearer <token>`.
Geometry in source-image pixels. Languages BCP-47.

## Transport (proposed by P0d; finalise in P1)
- SSE for control/geometry/progress: monotonic `id:` per event, `Last-Event-ID` resume, first frame after
  (re)connect is a snapshot. 15 s keepalive comments. Headers `Cache-Control: no-cache, no-transform`.
- Patch pixels are **not** base64 in SSE: `patch` events carry `{rect, stage, hash}` and the client fetches
  `GET /v1/blobs/{sha256}` (immutable, ETag = hash). Measure the extra RTT over Tailscale (R4); fallback =
  inline small patches.
- Uploads deduped by hash: `HEAD /v1/blobs/{sha256}` before upload. No tus in v1.
- Rejected for v1: WebSocket (no gain for one-way stream, worse proxy story), single binary chunked stream
  (MIT-style; kept as a possible later fast path).
- README must document nginx/Caddy/Cloudflare settings for SSE.

## Endpoints (provisional)
- `GET /v1/meta` – version, profiles, languages, formats, capabilities.
- `POST /v1/jobs` – create a job:
  - image: uploaded bytes **or** `{url, headers, cookies}` (server-fetch, D8)
  - `source_lang`, `target_lang`, `profile`, `flags` (stages + debug overlays)
  - `stream` (bool), `output: {format: webp|jpeg|auto, quality: 1..100}`
  - context `{source_id, manga_id, chapter_id, page_index}` – logs/errors only
- `GET /v1/jobs/{id}/events` – SSE (stream mode).
- `GET /v1/jobs/{id}/result?format=&quality=` – final image.
- `DELETE /v1/jobs/{id}` – cancel.

## Stream events (server renders everything, D5)
- `blocks` – regions `{id, polygon, kind: dialogue|sfx|caption}`.
- `patch` – `{rect, stage: plate|letter, image}`, composited by the client in order.
- `block_done` / `block_failed` `{id, stage, code, message}`.
- `done {result_url, hash}` / `failed {stage, code, message, request_id}`.

## Error codes (deterministic vs transient drives the blacklist, D8)
- Deterministic: `fetch_forbidden`, `fetch_bad_image`, `unsupported_image`, `bad_request`.
- Transient: `fetch_timeout`, `busy`, `internal`.
