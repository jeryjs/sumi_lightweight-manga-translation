# Sumi engine + sumi-server (draft, pre-P1)

## Goals
- Headless, multi-client, authenticated server on a GPU box, reachable over LAN/Tailscale.
- Own stage abstraction; implementations from Koharu, the Sumi CLI (SFX), or others (D2).
- Streams per-block progress (D6) and renders everything server-side (D5).

## Stages (Sumi's own traits)
`detect → ocr → mask → inpaint → translate → letter → sfx`
- detect: text/bubble/SFX regions (Koharu layout RF-DETR, or CLI RT-DETR + Moji).
- ocr: manga-ocr (JP dialogue), Baberu (SFX), Koharu recognisers for other languages.
- mask: glyph masks (Koharu layout).
- inpaint: LaMa-manga / Koharu inpainters.
- translate: local or OpenAI-compatible LLM with page-level context.
- letter: Koharu renderer (wgpu) or CLI typesetter.
- sfx: CLI painted-SFX path (Moji → Baberu → lexicon/LLM → rotated lettering).
A profile picks implementations; client flags enable stages and debug overlays.

## Server responsibilities
- Job queue with fair scheduling across clients (one GPU queue; verify Koharu's model in P0).
- Result cache keyed by image hash + profile + flags + engine version.
- Server-fetch (D8) with per-request headers/cookies; cookies never persisted.
- Output encoding to requested format/quality (D9).
- Bearer-token auth; configurable bind address.

> Koharu reuse mechanism: see DECISIONS D21 (vendored pure files + sync script; no fork, no runtime dependency).

**Done (I3, eaa11a5 + 4818811):** `crates/sumi-engine` – ORT stages, `Engine::run` emitting PROTOCOL.md events, single-owner `GpuQueue`, `examples/corpus.rs`. Stage order: detect → ocr → translate → inpaint → letter → sfx (translate before inpaint so only translated blocks are erased).

Crates (D23): sumi-engine → sumi-{runtime,translate,image,koharu,letter,sfx,text}; cli → sumi-engine.

## Proposed engine layout after P1a/P1b (owner sign-off pending)
- **One runtime: ONNX Runtime (D18).** Koharu models as ONNX + Koharu's pure post-processing; no libtorch.
- Vision = Koharu: layout-highres (onomatopoeia on, tuned threshold), Hayai OCR, Koharu masks/cleanup, LaMa, renderer +
  placement (fork patch series, D16). Drop Moji, Baberu, Paddle, manga-ocr, ONNX layout/LaMa from the engine.
- **Done (I1, 23132c7):** Sumi's model-free code moved into shared crates used by both cli/ and engine/: `sumi-letter` (typeset+shape),
  `sumi-sfx` (lexicon + painted-SFX lettering), `sumi-text` (reading order, page-context prompts). CLI output verified
  byte-identical. `DetBox` + detection labels live in `sumi-text`; prompts in `sumi_text::prompt` (no HTTP).
- Translation: OpenAI-compatible / local LLM with page context. Fume stays CLI-only unless a later port is benchmarked.
- Beat Koharu by: Koharu vision + Sumi SFX lettering + page/chapter context translation, measured on the benchmark corpus.

## Integration options after P0a (superseded above)
| Option | Depend on | Cost | Debt risk |
|---|---|---|---|
| A (recommended) | koharu-ml + koharu-runtime; port the needed koharu-pipeline post-processing into Sumi (MIT/Apache, attributed) | port ~3–7k LOC selectively; own GPU queue; own page model | low – we own the logic, Koharu = models + runtime |
| B | koharu-pipeline + scene + renderer, temp `.khr` per job | little code | high – editor model, SQLite per page, global stop, keyring config, desktop defaults leak in |
| C | A for vision, **Sumi CLI letterer for JP→EN** now; adopt koharu-renderer later only if worth koharu-scene | smallest MVP | low; fonts licence stays under our control |
- koharu-runtime downloads llama + diffusion (520 MB) unconditionally and fixes the store path → needs an upstream PR
  (package selection + store root) or a minimal patch carried with a removal task. Prefer upstream PR.

## Koharu facts (verified 2026-12-28, koharu-rs/koharu @ 3983cf8)
- koharu-pipeline: `Pipeline::new(config)`, `run(session, Request{target, stages, config})`,
  `events()`, `history`, `stop`, `unload`, `close(project)`.
- Stage enum: Detect, Recognize, Inpaint, Translate. Lettering is `koharu-renderer` (wgpu, vello).
- Events: `Queued{run,steps}`, `Started/Finished/Failed{run,page,stage}`, `Ended{run,outcome}`.
  A stage "starts when the GPU takes it" → single GPU taker.
- koharu-scene: `Change{revision, created, pages, layers, history}` broadcast; editor model with
  undo + rusqlite.
- koharu-ml needs koharu-torch + koharu-diffusion; -sys crates built via koharu-bindgen (libtorch).
  Standalone build unproven – P0 gate.
