# Sumi protocol v1 (draft; finalised in P1)

Transport: HTTP(S) + Server-Sent Events. Auth: `Authorization: Bearer <token>`.
Geometry in source-image pixels. Languages BCP-47.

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
