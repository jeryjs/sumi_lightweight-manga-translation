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
- License: GPL-3.0 (confirmed P0d). Ideas only (D14).

## Others
- LemonMTL (Android, Koharu-based, on-device) – reference for a future on-device mode.
- TachiyomiAT, TachiyomiATVibe, mannu691 TachiyomiSY + Auto Translations – ML Kit / overlay style.
- Komikku parked a TachiAT merge over quality.
- Frank Yomik – Go+Python server + Flutter client, Redis streams + WebSocket; similar server pattern.
- No project found that streams remote GPU processing into a Tachi-family reader.

## P0d findings (2026-12-28, source/README level – nothing run)
- Gap confirmed: nothing streams remote GPU results per block into a Tachi-family reader.
- manga-image-translator (10.8k★, GPL-3.0, 35bb0de1): FastAPI server mode with /translate/{json,bytes,image}[/stream],
  multipart /with-form/.../stream, batch endpoints, /queue-size, executor /register. Streaming is a binary
  length-prefixed format (status/progress frames then result). Prior art for protocol, GPL → ideas only.
- koharu-docker (Koharu fork, Apache-2.0, 1★ PoC): headless REST + SSE /events with snapshot + sequence ids.
  Best SSE template; project-oriented, no auth, no patches, CUDA-in-Docker unverified. Koharu upstream issue
  #904 (headless) reopened, no commitment.
- FrankYomik (220★, AGPL-3.0): remote GPU server + Flutter reader, WS push + poll fallback, SHA256 dedupe.
- MangaDock: SSE patch streaming to a mobile WebView reader; **no license** → not reusable.
- No page-processing plugin API in Komikku, Kotatsu (archived), Suwayomi, Aidoku, Paperback, Mangayomi.
- Transport notes: okhttp-sse is experimental, no auto-reconnect → implement backoff + Last-Event-ID ourselves.
  nginx needs proxy_buffering off + long read timeout; Cloudflare needs no-transform + keepalive; Tailscale fine.
- Scratch copies: %TEMP%/sumi-research/p0d/.

## P0b compression vs OCR (2026-12-28, run; 3 low-res samples, 45 regions – weak statistics)
- Pipeline is deterministic (same bytes → identical boxes/text), so differences are real.
- Sample originals are already JPEG ≈q80. Re-encoding them:
  | Upload variant | Size vs orig | Page CER vs orig | GT-audited ΔCER |
  |---|---:|---:|---:|
  | WebP q95 | 1.16 | 3.0% | +0.01 |
  | WebP q90 | 0.95 | 6.1% | +0.17 |
  | WebP q80 | 0.71 | 7.9% | +0.21 (lost both painted SFX on p01) |
  | JPEG q80 | 0.96 | 4.4% | +0.06 |
- Any re-encode perturbs borderline tiny text/SFX; results are non-monotonic.
- Download (rendered output, not re-OCR'd): WebP q80 = 12.4% of PNG (PSNR 38.8), q90 = 16.7% (43.7).
- Not yet checked: full-res real pages (ExHentai), Android encoder behaviour, visual check of outputs.
- Side finding: transient LaMa OOM at 902x1280 under parallel GPU load → engine needs GPU admission control.
- Artifacts: %TEMP%/sumi-research/p0b-compression/.

## Scratch clones
`%TEMP%/sumi-research/`: `koharu`, `Yakuyomi` (with `mihon` remote), `yakuyomi-engine`.
