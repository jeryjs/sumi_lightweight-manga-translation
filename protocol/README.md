# Sumi protocol kit (v1)

Machine-checkable companion to `docs/PROTOCOL.md`. Stdlib-only Python 3.10+ (Pillow optional for the mock).

| Path | What |
|---|---|
| `schema/v1.json` | JSON Schema (draft 2020-12). Every request, response, SSE event and error is a `$defs` entry (`info`, `job_create_request`, `job_create_response`, `job_state`, `sse_event`, `sse_transcript`, `error`, `position`, …). Objects are **open** (unknown fields allowed, forward-compatible); only `error` is closed. Required fields stay required. |
| `schema/minischema.py` | Stdlib validator for the subset of JSON Schema used by `v1.json`. `Validator.load()` = shipped (lenient) schema; `Validator.load(strict=True)` closes every object – used by the tests, `gen_vectors.py` and the mock's `--self-check`, so typos still fail. |
| `vectors/*.json` | `{ "def", "http"?, "synthetic"?, "value" }`. Recorded from real mock exchanges by `tests/gen_vectors.py`: a full-page SSE transcript (`snapshot` → `stage`/`blocks`×3 → per-bubble `patch` plate/text/sfx → `done`), a failed transcript, job create/state examples (incl. server fetch, cancelled), and one vector for **every** error code. |
| `mock/mock_server.py` | Reference mock of all v1 endpoints with a fake, timed pipeline. |
| `tests/test_protocol.py` | Starts the mock, exercises every endpoint and rule of the spec, validates every vector (also against `jsonschema` when installed). |

```sh
python protocol/mock/mock_server.py --port 5031 --token dev --delay 0.25   # prints LISTENING http://host:port
python protocol/tests/test_protocol.py -v                                   # 30 tests, ~20 s
python protocol/tests/gen_vectors.py                                        # regenerate vectors/
```

## Mock flags
`--host --port (0 = free) --token --device --delay (per stage) --patch-delay --ping (15 s) --wait-max (60)
--workers --queue-max --retry-after --max-upload --fetch-timeout --no-server-fetch --context-kinds (source)
--priority-hold (30 s) --self-check (validate own output, strict) --quiet`
Error injection: `--busy`, `--fail-fetch forbidden|bad_image|timeout`, `--fail-stage <stage> [--fail-code <code>]`,
`--max-upload N` (→ `too_large`).

## Mock-only behaviour (not protocol)
- Fake content: three blocks (dialogue, caption, sfx) at fixed fractions of the page; patches are flat coloured boxes.
- Without Pillow, patches and results are PNG regardless of `format`.
- Context: `context_used.kind` is `translation` only if `--context-kinds` includes it and the neighbour is translated.
- Chapter boundary with duplicate uploads of one number: picks the upload with most indexed pages.

## Spec findings (P1h) – all resolved in docs/PROTOCOL.md by P1i
| # | Finding | Resolution |
|---|---|---|
| 1 | "7 endpoints" vs 8 rows | "8 endpoints (7 paths)". |
| 2 | `not_found` missing | In the error table: 404, not retryable. |
| 3 | HTTP status mostly unspecified | HTTP column in the error table; `(job)` codes never arrive as a response. |
| 4 | `size` order, block `id` | `size` = `[w, h]`; `id` integer, unique + stable within a run. |
| 5 | stage order, canonical options | Run order detect→ocr→translate→inpaint→letter→sfx (`info.stages` is in it); canonical options = all defaults filled, stages closed + ordered, sorted keys, compact. |
| 6 | Context contradiction | P1g defaults in `info.context` (depth 1, `kinds: [source]`, lookahead 0, batch 1, wait_ms 0); P1g2 may change values only. |
| 7 | Server-fetch id / timing | POST answers immediately with the URL id; fetch is the first stage; resolves to the image id. |
| 8 | Error `stage` values | stage \| `"fetch"` \| `null`. |
| 9 | Cancel/refcount | Counts POSTs, not streams; ends in state `cancelled`; POST re-runs failed/cancelled. |
| 10 | `force` on queued/running, SSE | Restarts now; open streams get a fresh `snapshot`. |
| 11 | `?wait` cap, `queue_position` | Clamped to `info.max_wait_s`; n≥1 queued, 0 running, null otherwise. |
| 12 | Stage subsets | Any non-empty subset; dependencies added. |
| 13 | Stale "Old open points" | Removed. |

Latency additions (P1i): async server fetch, `priority: "stream"` on POST, early detect `blocks`, `?inline=` patches,
optimistic POST / HEAD-less PUT, connection-reuse guidance. See PROTOCOL.md.

## Running against the real server

```
cargo build --release --locked -p manga-translate
python protocol/tests/test_protocol.py --target target/release/sumi.exe --target-args serve
```

Bind address (S1): host and port each come from `--host` / `--port`, else env `HOST` / `PORT`, else
`[serve]` in `sumi.toml` (`host` / `port`; `sumi --config FILE serve` picks another file), else `0.0.0.0:5031`. The server prints the result and its source to
stderr at start (`sumi serve bind: 0.0.0.0:5031 (host: default, port: env PORT)`); an invalid `HOST` / `PORT`
aborts with an error naming the variable. On a wildcard bind `LISTENING` prints the loopback URL
(`http://127.0.0.1:PORT`) so harnesses can connect. The harness passes `--port 0`, so only `HOST` can reach it.

`--target-args "..."` passes the subcommand and extra server flags (`serve` is required for sumi.exe). Fault-injection tests start the server with `--test-hooks` (test-only;
any hook flag without it is refused). Run on an idle GPU.
