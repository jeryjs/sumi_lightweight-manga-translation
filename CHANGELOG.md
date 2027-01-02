# Changelog

All notable changes to sumi are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

A rewrite: sumi now runs on its own engine built around Koharu's models, and adds a server for TachiyomiSY.

### Added
- `sumi serve`: a token-protected HTTP server (protocol v1) for the TachiyomiSY translation connector. Pages are
  uploaded once and cached by hash, results stream back bubble by bubble, and jobs can be cancelled, restarted or
  bumped to the front when you open the page. Default address `0.0.0.0:5031`; set it with `--host` / `--port`, the
  `HOST` / `PORT` environment variables or `[serve]` in `sumi.toml`. A token (`sumi-...`) is generated and saved on
  first start if you don't set one.
- Server-fetch: the server can download a page itself from a URL the phone sends, headers included. Headers are used
  once and never stored.
- Cross-page context: each page is translated with the previous page's text, including across chapter boundaries.
  Empty pages are skipped.
- Model presets for every kind of machine: `gpu-8g`, `gpu-4g`, `cpu-16g`, `mobile-8g`, `lite-4g`, picked from free
  VRAM and RAM at start (`--tier` to force one).
- Model catalogue (`model-catalog.toml`, also attached to each release): every model with its size, RAM/VRAM use,
  quality and speed, download links and checksums. Downloads are verified against it.
- Model selection screen (press `M`): pick a preset, then a model per stage from the ones that fit it, with an
  estimate of total memory. The translator can also be any OpenAI-compatible endpoint. Saved as `[models]` in
  `sumi.toml`.
- Refresh model list: fetches the catalogue from the latest release (checked first; the old copy is kept on failure).
- Automatic source language: `auto` picks the script most of the page is written in (ties: Japanese, Chinese,
  Korean, then the rest). Text that is already in the target language is left alone.
- The lighter layout models for phones and CPU-only machines download directly from Hugging Face.
- Small inpaint model (hayai-inpaint-nano) for phones and low-RAM machines.
- SFX lexicon: えー -> EHH.
- Redesigned TUI: tab bar, command palette (`Ctrl+K` or `:`) listing every action and its keys, Tab / Shift+Tab focus,
  dialogs that scroll and close on Esc or a click outside, and the mouse wheel scrolls whatever is under the pointer.
- Real text fields (cursor, selection, paste, `Ctrl+V`); API keys show as `•••••••• set`, `Ctrl+R` reveals them.
- Settings screen inside the TUI (`,` or the gear button); `sumi config` opens the same screen.
- Logs tab: every log line live, filter by level, module and request, search, copy. Changing the level filter changes
  the running log level.
- Serving from the TUI: "Serve API" now runs the server inside sumi and shows its address and token with copy buttons.
  While it runs, a Requests tab lists every request live; open one to see its stages, timings and log lines. Your own
  batches wait behind phone requests.
- Status tab: device and runtime, live VRAM/RAM gauges, models per stage, queue, throughput, stage timings, cache, and
  the request history of the TUI-started server.
- `sumi serve` console: coloured start-up banner (address, token, device, tier, models), one line per request with
  stage timings, and a stats line every 60 s while busy (`--stats`). Colours follow `--theme` / `[ui] theme`; `NO_COLOR`,
  pipes and dumb terminals get plain text, `CLICOLOR_FORCE=1` forces colour. `--log-format json` or `[log] format =
  "json"` for log collectors.
- `sumi serve` shuts down cleanly on SIGTERM (systemd, pm2, docker stop), Ctrl-C and Ctrl-Break.
- `sumi serve --token-hidden` / `[serve] show_token = false`: the banner masks the token and no log line contains it.
- Translator screen: pick a local model or an endpoint per source language (Japanese, Chinese, default). Endpoint
  profiles with presets (Gemini, OpenAI, OpenRouter, Ollama / LM Studio, custom), a model list fetched from the
  endpoint, and a Test button that shows latency and the reply or the exact error. API keys go to the OS keyring by
  default (an environment variable or plaintext only if you choose it). `sumi serve` and batch runs use the same setup.
- `sumi doctor` shows the translator and key status for each language.
- Right-click menus (copy a path, log line or request id, open a folder, cancel a job), double-click, draggable
  scrollbars, hover tooltips and toasts in the TUI.
- Redesigned Configuration panel; Choose models is the one models button, with Manage models as a tab inside it.
- More comfortable spacing on larger terminals.
- Translator Test runs a realistic 8-line page and reports how many lines the first reply got right.
- The auto preset says when the card's total VRAM would allow a higher tier.
- Log levels: `[log] level` in `sumi.toml` (error, warn, info, debug, trace, or per module), `-q` / `-v` / `-vv`, and
  `SUMI_LOG` / `RUST_LOG`. Logs always go to `data/logs/sumi.log` (rotated, 2 x 10 MB).

### Changed
- One pipeline for the CLI, TUI, `serve` and `doctor`, built on Koharu's models and image code:
  layout-highres detection with glyph masks, charspot OCR for Japanese, PaddleOCR for Chinese, LaMa inpainting.
  Same pages, better OCR, cleaner erasing around art, and about 4x faster on a GPU than 0.6.1.
- Speech bubbles are handled as one unit: columns of a bubble are read and translated together, and joined
  bubbles get each part lettered in its own lobe. Fixes overlapping text in multi-column bubbles.
- Lettering no longer shrinks to unreadable sizes in narrow bubbles.
- Inpainting runs on the whole page on big GPUs and in tiles on smaller ones, picked from free VRAM.
- Faster per page: translation overlaps inpainting, the next page is prepared while the GPU works, and models are
  warmed up at start (first page about 1.2 s instead of 3.7 s on a 5070 Ti).
- Image preparation before detection is about 1000x faster (a 1600 px page: 2-6 s -> a few ms on CPU).
- Phones and 8 GB laptops (`mobile-8g`) use a lighter layout model and low-memory settings: about 16 s/page and
  1.9 GB on a Galaxy M52. `lite-4g` runs in about 11 s/page and 1.4 GB there.
- CPU-only runs (`cpu-16g`) take about 11-13 s/page.
- OpenAI-compatible translators: structured JSON output, a tolerant reply parser and one retry. A bad reply now
  leaves that page's lines untranslated instead of failing the page.
- Model choice moved from `[runtime].tier` to `[models]` (preset plus per-stage overrides).
- `[runtime] verbose` is replaced by `[log] level` (old files still load, with a warning).
- `sumi serve --quiet` now means errors only.
- Models stay loaded between TUI batches: the second batch starts in about 3 s instead of reloading.
- File and folder pickers no longer freeze the TUI, and the TUI sits idle when nothing changes.
- Narrow terminals (under 100 columns) get a stacked layout.
- Esc no longer quits from the main screen; use `q` or `Ctrl+C`.
- `sumi serve` shows `sumi <version> · API v1` instead of a separate server name and version.
- A `[models]` override that doesn't fit the chosen language falls back to the preset's model with one warning.
- OpenAI-compatible translators get an id-keyed reply format, so a missing or extra line no longer shifts every line
  after it; missing lines are retried. A page with lines still missing is shown but marked partial and never cached,
  so it is translated again next time (server and Tachi).
- Job ids now start with `sumi <version>`; cached jobs re-run once after upgrading.
- The TUI's API server keeps its token and cache in `<project>/data/server` (a new token is generated once).
- Default theme is `sumi` when `sumi.toml` sets none; on light terminals the system theme underlines idle buttons.
- One info log line per page, so the Logs job filter is useful without trace; trace no longer floods with ORT lines.
- Tachi translation settings: the per-stage model pickers are gone; a read-only Server card shows the server version,
  device, tier, the model each stage uses and the translator per language. Models are chosen on the server.
- Tachi: "Token rejected" with a hint where to find the token, and plain connection errors (server not running, no
  answer, unknown host, connection lost) instead of raw exception text.
- Tachi: partly translated pages show a small amber mark; tapping it translates the page again.
- Tachi: after a server restart, pages in progress resume within about a second of the server being back.
- Tachi: download cleanup also removes translation folders left behind by deleted chapters or manga.
- Server: `/v1/info` reports the resolved tier and the translator per source language.
- Custom translation instructions: one global text field (TUI, server default, Tachi) for prompt-based translators,
  e.g. "keep -san/-chan honorifics". Local Fume/Opus ignore it.
- Optional "send the current page image" to vision-capable translators (off by default, not recommended).
- Sumi detects what each translator model supports (images, reasoning) and remembers rejected request formats per
  profile in sumi.toml, so it never sends a rejected call again. New per-profile Reasoning setting (lowest/off/provider).
- Pairing: `sumi serve` and the TUI show a QR code with the address and token (plus a PNG of it); Tachi fills both by
  scanning it. Tachi also gets a short setup guide and an Advanced switch hiding the technical settings; context depth
  defaults to 1.
- Context depth is shown in the server console and events; depths above the server maximum are rejected.
- Agent-friendly CLI: `doctor --json`, `models status --json`, `download-models --json/--tier/--all/--dry-run`,
  `config get/set/unset/validate/paths/set-secret`, one exit-code table, JSON error objects; `sumi tui`/`config` exit
  instead of hanging without a terminal; `sumi help serve` shows the real flags.
- Fixed: `doctor` and `download-models` ignored the `[models] preset` and always picked the automatic tier.
- Batch `sumi --json` now exits 3 when some pages failed (it exited 0 before); top-level `--json`/`--tier` given to a
  command that can't use them is an error instead of being silently ignored.
- Translators whose reasoning support is unknown now get reasoning turned off first ("none"), stepping down only if the
  endpoint refuses it; the working level is remembered per profile. Fixes empty replies from local reasoning models
  such as Gemma 4 behind llama-swap.
- Fixed: when two pages were requested at once, a job could report a context page the translator never received.
- Tachi: "Only on Wi-Fi" background translation now works on metered Wi-Fi (phone hotspots) and with a VPN running.
- Tachi: deleting a chapter while it is being translated no longer leaves a partial translation folder behind.
- Tachi: the chapter list has its own icons for translated chapters and failed translations.
- Tachi: Auto-translate is now a choice of While reading / After download (both on by default; none = off).
- Tachi: the live overlay shows with crop borders on in the paged reader, lined up with the cropped page.
- Tachi: on a slow server, pages keep going by polling after the 45 s stream timeout instead of failing.
- Tachi: the background translation notification's progress line is translatable; the setup guide notes that
  translating on the phone itself is in the works.
- Faster CPU-only runs: heavy models use up to 16 threads (cpu-16g 12.4 -> 9.8 s/page, same output).
- Long translated lines wrap at dashes and ellipses and hyphenate before the font shrinks, so they stay readable.
- A warning (log, TUI, `doctor --json` cuda_fallback) when a stage silently falls back from CUDA to CPU.
- Cancelling a job now stops the running model call at once (about 30 ms instead of several seconds).
- TUI Serve API binds like `sumi serve` (flags > HOST/PORT > [serve] > 0.0.0.0:5031) and shows the address a phone uses;
  Settings gains a Serve section; saving Settings keeps comments and writes only what changed.
- The Logs tab shows the server console lines, model downloads and every TUI notification; the pairing QR shows at 80x24.
- lite-4g uses LGLayout / LGTextMask 20270101-v2 (the old ones were deleted upstream); existing installs download ~70 MB once.
- Linux: runtime/ort/libonnxruntime.so(.N) is found without paths.ort_dylib; messages name the platform file names.
- Korean, Spanish, French, Portuguese and Russian pages can be translated (`--lang ko|es|fr|pt|ru`, `[translate] source`,
  `--source-lang`, protocol `source_lang`); three small PP-OCRv5 OCR models download as needed.
- Fixed: Korean pages were read as stray kana and lettered with invented English; stray-kana pages are now left alone.
- Non-Japanese pages are sent to the translator left to right; prompts name the real source language.
- The server offers English as the only target for now; other targets are rejected instead of silently giving English.
- Linux builds no longer need libdbus-1-dev (keyring over zbus); without a Secret Service, `set-secret --keyring` fails
  at once and points to `--env`.
- `sumi download-models` fetches ONNX Runtime 1.32.0 for the platform into runtime/ort (sha256 checked); doctor shows it.
- Automatic tier also checks total RAM: 8 GB machines get mobile-8g, 4 GB machines lite-4g.
- TUI Models > Manage: Get queues downloads (progress, cancel one or all); installed models can be deleted.
- Faster on small CPUs: with 4 or fewer CPU threads, translate runs before inpaint and idle workers sleep instead of
  spinning (lite-4g on an i5-3230M: 23.5 -> 17.7 s/page, same output).
- Phones with big and little cores default to one thread per big core, parked cores included (Galaxy M52 mobile-8g:
  17.1 -> 15.7 s/page; the old 8-thread default was 25 s). `[runtime].threads` still pins every session.
- New `sumi bench` (run / score / diff / sheet / label / baseline): runs a corpus through the engine, scores lettering,
  negatives, residue, timings and a position-swapped LLM judge, diffs runs and draws comparison sheets; same agent
  contract as the rest of the CLI (--json, JSON errors, exit codes). `scripts/corpus-cmp.py` is the corpus gate.
- lite-4g/mobile-8g no longer require the offline translator: pages go to the first endpoint profile unless a language
  is routed to local.
- TUI Choose models: one Translate row per source language (ja, zh, ko, es/fr/pt, ru, Other) saving `[translate.route]`,
  which now accepts ko, es, fr, pt, ru.
- A one-time hint when Sumi's stages on CUDA share the GPU with a local LLM endpoint (serve, TUI, `doctor --json`
  `shared_gpu_hint`), since that slows the LLM 2-7x.
- TUI translator Test shows the full effective reasoning line.
- Tachi: the progress ring no longer wastes a GPU layer per translated page (HWUI buildLayer warning gone).
- `--lang` / `[translate].source` default to `auto` instead of Japanese.
- Choose models lists catalogue models only; endpoint settings moved to the Translator screen. Old `[translate]` keys
  still load and are rewritten as a profile on the next save.
- `sumi serve` no longer prints ONNX Runtime "Memcpy nodes added" warnings at start (they are logged at debug).
- Downloads use the system TLS on Windows and macOS and rustls elsewhere; no OpenSSL needed. sumi's engine and
  server now build for Android.
- `sumi doctor`, the Models dialog and `sumi download-models` list the new models and what each is for.
- WebP output is encoded in pure Rust and about twice as fast.

### Fixed
- Pages that ran out of GPU memory on 12 GB cards (12 of 15 sample pages in 0.6.1).
- "unable to find any user-specified roots" TLS error with OpenAI-compatible endpoints on Windows.
- If CUDA fails to load, sumi now says so instead of quietly running on the CPU.
- Signs, ISBNs and other Latin text are no longer covered with garbled lettering.
- `sumi serve` stops on Ctrl+C while loading models and with open connections; a second press forces exit.
- Choosing Japanese or Chinese in the TUI no longer empties the model list.
- With `theme = system`, hovered and active buttons are no longer blacked out; hovering beside a button no longer
  highlights it; pasting with no field focused no longer runs commands; successful batches show a green toast.
- The TUI wakes up far less often when idle.
- Local translators that returned too many or too few lines left whole pages untranslated (e.g. llama-swap models).
- Ctrl+C in the first seconds of `sumi serve` start-up stops it.
- Holding a command key in the TUI is no longer mistaken for a paste.
- Model warnings show at the top of Configuration, visible at 80x24.
- Inpaint-only API jobs erase whole bubbles, one patch per bubble.
- Tachi: the context depth setting now really applies; the phone never sent it before.
- Tachi: partly translated pages no longer fall back to the original in streaming mode, and chapters with such pages
  are no longer counted as finished, so "Delete original" can't remove their pages.
- Warnings and native ONNX Runtime/CUDA output no longer break the TUI screen; they go to the log instead.

### Removed
- The old unauthenticated server (`127.0.0.1:7878`, `POST /v1/translate`, `--threads`) and the separate
  `sumi-server` executable; `sumi serve` replaces both.
- The 0.6 pipeline and its models (RT-DETR detector, manga-ocr, Moji Detect, Baberu OCR, old Koharu layout), about
  520 MB. Delete `models/{detector,ocr-manga,moji-detect,baberu-ocr,koharu-layout}` to get the space back.
- `--conf`, `--min-ocr-conf`, `--sfx-conf`, `--no-layout-mask` and the TUI threshold / glyph-mask controls.

### Known issues
- On a Galaxy M52 the `mobile-8g` preset is still above 15 s/page once the phone heats up.
- The lighter phone layout misses a few small text blocks (a price line, a chapter badge) that the GPU preset finds.

## [0.6.1] - 2026-12-28
### Fixed
- CPU runs are about 5x faster (3 sample pages: 68 s -> 13 s). The layout model (~19 s/page on CPU) no longer loads on CPU unless glyph masks are turned on; SFX use a text-aware box filter instead and find the same effects.
- Glyph masks now default off whenever the device is `cpu`, even on machines with CUDA installed.

## [0.6.0] - 2026-12-28
### Added
- Models dialog in the TUI (click the Models line or press `m`): status of every model for your settings, one-click downloads with progress and cancel, and a models folder you can change.
- `[paths] models` in `sumi.toml` to keep models anywhere.
- The release zip ships the CPU ONNX Runtime, so sumi runs straight after unzipping.

### Changed
- Translate stays disabled while ONNX Runtime or a required model is missing; on first run the Models dialog opens and explains what to get. The CLI and `serve` refuse with a clear message.
- `sumi download-models` with no arguments fetches only what your current settings need.
- TUI: a Source (Japanese / Chinese) selector, and the settings pane fits narrow terminals.

### Fixed
- The portable build looked for models, config and outputs under the CI build path (`D:\a\...`) instead of its own folder.

## [0.5.0] - 2026-12-27
### Added
- Chinese manhua: `--lang zh` (or `[translate] source = "zh"`) reads Chinese with PaddleOCR and translates offline with Opus-MT zh→en. Vertical columns are supported.
- `sumi download-models zh-ocr zh-translate` fetches the Chinese models (~125 MB).

## [0.4.0] - 2026-12-27
### Changed
- SFX are lettered at the original's angle (any tilt, not just flat or vertical), centred on it and sized to its strokes.
- SFX take their fill and outline colour from the original ink instead of plain black or white.

## [0.3.0] - 2026-12-27
### Added
- First public release. Windows builds are published on GitHub Releases.
- Releases are cut by pushing a `v*` tag; a manual workflow run only builds and tests.

### Changed
- Rust toolchain pinned to 1.101.0 so local and CI builds match.

## [0.2.9] - 2026-12-27
### Changed
- Bubble text follows the real bubble shape (ovals, bursts, clouds, clipped bubbles), traced from the cleaned page.
- If a bubble can't be traced, text fits an oval instead of a rectangle.
- Long words in narrow bubbles hyphenate the way a letterer would (6+ letters, 3+ on each side, never at an apostrophe).

### Fixed
- Text overflowing tall, narrow bubbles drawn for vertical Japanese.

## [0.2.8] - 2026-12-27
### Added
- `sumi doctor`: shows detected hardware, the defaults picked for it, and model/runtime status.
- Hardware-aware defaults: glyph masks only on by default with CUDA, thread counts capped at your core count.
- `GEMINI_API_KEY` / `GOOGLE_API_KEY` are used when `[translate] api_key` is empty.

### Changed
- Default API translator is Gemini (`gemini-3.5-flash-lite` via Google's OpenAI-compatible endpoint).

### Fixed
- Oversized lettering: blocks are now capped relative to the page's typical bubble font size.

## [0.2.7] - 2026-12-27
### Added
- `--json`: one JSON line per page on stdout, logs on stderr. Handy for scripts and agents.
- Exit codes: 0 ok, 1 error, 2 bad arguments, 3 some pages failed.
- `[runtime] threads` to set CPU threads per model (0 keeps the tuned defaults).

### Changed
- README covers the TUI, `--json`, `serve` and the full config.
- A broken page no longer stops the batch; the rest still run.
- Models load in parallel: startup 4.2 s → 1.8 s.
- Layout masks and SFX detection run alongside detect/OCR/translate: ~18% faster per page.

## [0.2.6] - 2026-12-27
### Added
- Colour themes: `system` (your terminal colours, default), `ai`, `matcha`, `sakura`, `sumi`.
- Pick a theme with `[ui] theme` in `sumi.toml`, `--theme`, or press `t` in the TUI.

### Changed
- Dropped the old red accent.

## [0.2.5] - 2026-12-27
### Changed
- A run now writes only `<name>-translated.png` by default.
- Debug images and page JSON are opt-in via `--debug` / `--meta` or `[output]` in `sumi.toml`.

### Removed
- `--no-debug` (replaced by `--debug`).

## [0.2.4] - 2026-12-27
### Added
- WebP and BMP input.

### Changed
- Smaller release binary: 5.8 MB → 4.5 MB.

## [0.2.3] - 2026-12-27
### Added
- Mouse-first TUI: just run `sumi`. Drop or pick pages, choose an output folder, tweak settings, start with Ctrl+Enter.
- `sumi config` to edit `sumi.toml` in a TUI.
- Folder inputs on the command line are searched for images.

## [0.2.2] - 2026-12-27
### Added
- `sumi serve`: local HTTP API (`/health`, `/v1/info`, `/v1/translate`).

## [0.2.1] - 2026-12-27
### Added
- `HF_TOKEN` environment variable is used when `[paths].hf_token` is not set.

## [0.2.0] - 2026-12-27
### Added
- Native Rust implementation, now named `sumi`.
- `sumi.toml` config file and `--config` / `--verbose` flags.
- `sumi download-models` to fetch the model stack.

### Removed
- Python implementation and `SUMI_*` environment variables.

[Unreleased]: ../../compare/v0.6.1...HEAD
[0.6.1]: ../../compare/v0.6.0...v0.6.1
[0.6.0]: ../../compare/v0.5.0...v0.6.0
[0.5.0]: ../../compare/v0.4.0...v0.5.0
[0.4.0]: ../../compare/v0.3.0...v0.4.0
[0.3.0]: ../../compare/v0.2.9...v0.3.0
[0.2.9]: ../../compare/v0.2.8...v0.2.9
[0.2.8]: ../../compare/v0.2.7...v0.2.8
[0.2.7]: ../../compare/v0.2.6...v0.2.7
[0.2.6]: ../../compare/v0.2.5...v0.2.6
[0.2.5]: ../../compare/v0.2.4...v0.2.5
[0.2.4]: ../../compare/v0.2.3...v0.2.4
[0.2.3]: ../../compare/v0.2.2...v0.2.3
[0.2.2]: ../../compare/v0.2.1...v0.2.2
[0.2.1]: ../../compare/v0.2.0...v0.2.1
[0.2.0]: ../../releases/tag/v0.2.0
