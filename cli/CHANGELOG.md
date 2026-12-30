# Changelog

All notable changes to sumi are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Model catalogue (model-catalog.toml, also a release asset): every model with size, measured RAM/VRAM, quality and speed, download URLs and sha256; downloads are verified against it.
- Model selection screen (press M): pick a preset, then a model per stage from the ones safe for it, with the estimated total; the translator can be an OpenAI-compatible endpoint. Saved as [models] in sumi.toml.
- Refresh model list: fetches the catalogue of the latest release (validated, the old one kept on failure).
- `sumi serve` also takes its address from the `HOST` / `PORT` environment variables and `[serve]` in `sumi.toml` (`--host` / `--port` still win) and prints the address it bound and where it came from. A bad `HOST` / `PORT` is a clear error.

### Changed
- Model choice moved from `[runtime].tier` to `[models]` in sumi.toml: `preset` plus optional per-stage overrides by catalogue id (`--tier` still overrides the preset). The per-tier model wiring is gone; tiers are presets read from the catalogue.
- `sumi serve` now runs the Sumi protocol v1 server (bearer token, default `0.0.0.0:5031`, flags in `sumi serve --help`); the separate `sumi-server` executable is gone. `--tier auto|gpu-8g|gpu-4g|cpu-16g|mobile-8g|lite-4g` picks the model set.
- Downloads use rustls on Linux (no OpenSSL needed); Windows keeps the system TLS stack.
- `sumi` runs on sumi-engine (one pipeline for the CLI, TUI, `serve` and `doctor`): Koharu layout-highres detection + glyph masks, charspot OCR (Japanese) / PaddleOCR (Chinese), LaMa picked by free VRAM (whole page, or int8 when VRAM is tight). Pages are pipelined one ahead and carry the previous page's text as translation context. On the 15-page sample corpus: 0 failures (0.6.1: 12 pages out of GPU memory), median 1.6 s/page.
- `sumi doctor`, the Models dialog and `sumi download-models` list the engine's models (layout-highres, ocr-charspot-base/small, inpaint-lama, inpaint-lama-int8) plus translate, zh-ocr and zh-translate, with what each is needed for.

### Removed
- The old unauthenticated `sumi serve` API (`127.0.0.1:7878`, `POST /v1/translate`, `--threads`); use the protocol v1 server.
- The old 0.6 pipeline and its models (RT-DETR detector, manga-ocr, Moji Detect, Baberu OCR, old Koharu layout): about 520 MB of models no longer used; delete `models/{detector,ocr-manga,moji-detect,baberu-ocr,koharu-layout}` to reclaim the space. Chinese OCR (PaddleOCR) now loads inside sumi-engine.
- `--conf`, `--min-ocr-conf`, `--sfx-conf`, `--no-layout-mask` and the TUI threshold / glyph-mask controls: the engine's models have no such knobs.

### Known issues
- CPU-only runs are slower than 0.6.1: the layout model always runs (about 16 s/page on CPU).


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
