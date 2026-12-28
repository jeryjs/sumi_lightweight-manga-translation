# Research log (2026-12-28)

## Koharu (koharu-rs/koharu, ~7.2k★, Rust, MIT/Apache-2.0, @3983cf8 2026-12-25)
- Desktop Tauri app; CLI takes only files. **No HTTP API** in current code – the `/api/v1` docs found
  online belong to the older mayocream/koharu; the changelog's headless mode is gone.
- MCP: Streamable HTTP on `127.0.0.1:7878` (`koharu-desktop/src/app.rs:164`), loopback-only.
- Pipeline/scene crates are library-shaped (ENGINE.md). Native deps are the risk.

## Yakuyomi (joyeli/Yakuyomi, Mihon fork, 46★)
- On-device NCNN detect/OCR/AOT-GAN inpaint (CPU) + cloud LLM translation. Translate-on-download,
  live reader translation, queue tab (replaces Updates), re-render without re-translate, materials cache.
- 290 commits on Mihon v0.20.4: 153 modified upstream files (ReaderViewModel +1265, ReaderActivity
  +275, ChapterLoader +82, Downloader +41), 142 added. Engine submodule via `includeBuild`.
- License ambiguous. Ideas only (D14).

## Others
- LemonMTL (Android, Koharu-based, on-device) – reference for a future on-device mode.
- TachiyomiAT, TachiyomiATVibe, mannu691 TachiyomiSY + Auto Translations – ML Kit / overlay style.
- Komikku parked a TachiAT merge over quality.
- Frank Yomik – Go+Python server + Flutter client, Redis streams + WebSocket; similar server pattern.
- No project found that streams remote GPU processing into a Tachi-family reader.

## Scratch clones
`%TEMP%/sumi-research/`: `koharu`, `Yakuyomi` (with `mihon` remote), `yakuyomi-engine`.
