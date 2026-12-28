# Sumi protocol kit (v1)

Machine-checkable companion to `docs/PROTOCOL.md`. Stdlib-only Python 3.10+ (Pillow optional for the mock).

| Path | What |
|---|---|
| `schema/v1.json` | JSON Schema (draft 2020-12). Every request, response, SSE event and error is a `$defs` entry (`info`, `job_create_request`, `job_create_response`, `job_state`, `sse_event`, `sse_transcript`, `error`, `position`, …). Objects are closed (`additionalProperties: false`). |
| `schema/minischema.py` | Stdlib validator for the subset of JSON Schema used by `v1.json` (`Validator.load().errors(value, "<def>")`). |
| `vectors/*.json` | `{ "def", "http"?, "synthetic"?, "value" }`. Recorded from real mock exchanges by `tests/gen_vectors.py`: one full page SSE transcript (`snapshot` → `stage`/`blocks`×3 → per-bubble `patch` plate/text/sfx → `done`), a failed transcript, job create/state examples, and one vector for **every** error code. |
| `mock/mock_server.py` | Reference mock of all v1 endpoints with a fake, timed pipeline. |
| `tests/test_protocol.py` | Starts the mock, exercises every endpoint and flag, and validates every vector against the schema (also against `jsonschema` when it is installed). |

```sh
python protocol/mock/mock_server.py --port 8765 --token dev --delay 0.25   # prints LISTENING http://host:port
python protocol/tests/test_protocol.py -v                                   # 19 tests, ~16 s
python protocol/tests/gen_vectors.py                                        # regenerate vectors/
```

## Mock flags
`--host --port (0 = free) --token --device --delay --patch-delay --ping (15 s) --wait-max (60) --workers --queue-max
--retry-after --max-upload --fetch-timeout --no-server-fetch --self-check (validate own output) --quiet`
Error injection: `--busy`, `--fail-fetch forbidden|bad_image|timeout`, `--fail-stage <stage> [--fail-code <code>]`,
`--max-upload N` (→ `too_large`).

## Mock choices (the spec leaves these open; see "Spec findings")
- HTTP status per error code: `unauthorized` 401, `bad_request` 400, `hash_mismatch` 400, `blob_missing` 409,
  `too_large` 413, `unsupported_image` 415, `fetch_forbidden`/`fetch_bad_image` 502, `fetch_timeout` 504, `busy` 503
  (+`Retry-After`), `cancelled` 409, `internal` 500, `not_found` 404 (retryable: no).
- `size` and rect coordinates are `[width, height]` / `[x, y, w, h]`. Block `id` is an integer, stable across the three
  `blocks` events (same as `sumi-engine`'s `Block`).
- Job id = sha256(image sha + canonical JSON of options with defaults filled and `stages` sorted into run order +
  engine version). So `{}` and the explicit defaults give the same id.
- Stages run in engine order: detect, ocr, translate, inpaint, letter, sfx (translate before inpaint so only translated
  blocks get erased). `/v1/info.stages` lists them in that order.
- `queue_position`: n ≥ 1 while queued, 0 while running, `null` when done or failed. `stage` is `null` until the first stage starts.
- Server fetch happens synchronously inside `POST /v1/jobs`. Fetch errors come back as the POST's error response with
  `stage: "fetch"`, and the returned id is already the image-hash id.
- Refcount = number of `POST`s for a job that is not yet finished. `DELETE` decrements it, and at 0 the job becomes
  `failed` with code `cancelled`. A `POST` on a failed job re-queues it without `force`. `force` on a queued or
  running job is ignored.
- `?wait` above `--wait-max` is clamped, not rejected. Non-numeric or negative values return `bad_request`.
- If a forced re-run starts while an SSE stream is open, that stream gets a fresh `snapshot`, the same as a reconnect.
- `context_used.kind` is `translation` if the neighbour has translations, else `source`. Pages never seen are
  skipped. There is no lookahead.
- Without Pillow, patches and results are PNG regardless of `format`.

## Spec findings (docs/PROTOCOL.md, not edited)
1. "7 endpoints" in Design rules vs 8 rows in the endpoint table.
2. `404`/`not_found` is used (blob HEAD/GET, retention "gets 404", unknown job id) but `not_found` is not in the
   error-code table, and its retryability is not stated.
3. HTTP status is only given for 401, `400 hash_mismatch` and `409 blob_missing`. The rest are unspecified (see Mock
   choices).
4. `size: [1110, 1600]`: the order (w, h) is implied, not stated. Block `id` has no stated type or stability guarantee.
5. `/v1/info.stages` lists `inpaint` before `translate`, but the engine runs translate first. The spec should say
   whether the list order means anything. It also never defines "canonical options" (defaults filled in? stage
   order?), and this decides whether two clients get the same job id.
6. Cross-page context contradicts itself: the P1g defaults say "previous **source text only**, no lookahead", while
   the next bullet says the server takes "previous pages … **plus the next page**" and uses "source + translation"
   when one exists.
7. The rule "Server-fetch jobs use the URL until the image is fetched" does not say which id `POST` returns, or
   whether the fetch happens before or after the response.
8. Error `stage` can be `"fetch"`, which is not one of `info.stages`. The allowed values (stage | `"fetch"` | null)
   should be listed.
9. Cancel/refcount does not say what is counted (POSTs? SSE subscribers?), what state a cancelled job ends in
   (`failed` + `cancelled` assumed), or whether a `POST` on a failed job re-runs it. The `201/200` text covers only
   "running or done".
10. `force: true` on a job that is queued or running is undefined. So is how an open SSE stream behaves during a
    forced re-run.
11. `?wait` "(max 60)": clamp or reject is not stated. `queue_position` semantics (0 = running?) are not stated.
12. Valid `stages` subsets are not stated (e.g. `letter` without `translate`).
13. The "Old open points" section duplicates the resolved O1/O2 and still shows O2's rejected proposal.