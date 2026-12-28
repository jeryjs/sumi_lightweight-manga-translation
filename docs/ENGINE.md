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
