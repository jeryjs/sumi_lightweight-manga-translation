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

## P0a Koharu as a library (2026-12-28, run on RTX 5070 Ti Laptop, CUDA, Koharu @3983cf81)
- **Gate passed.** Library crates build + run headless outside Koharu's workspace. No Tauri/CEF in the library graph
  (only `koharu`/`koharu-desktop`).
- `koharu-ml` + `koharu-runtime` direct: detect → OCR → inpaint on page02, all 13 JP strings correct.
  Warm per page: detect 221 ms, layout 6 ms, OCR (Hayai, 13 crops) 182 ms, LaMa 35 ms → **~445 ms**. First warm-up ~10 s.
- `koharu-pipeline` + `koharu-scene` + `koharu-renderer`: same stages + post-processing, 0.43 s warm; two
  concurrent sessions 0.86 s (GPU calls serialized on one `koharu-pipeline-gpu` thread). wgpu render 1.5 s first, 0.01 s warm.
- **Quality logic lives in koharu-pipeline, not koharu-ml:** ~7.3k LOC (box/mask growth, ordering, crop prep,
  inpaint tiers/Telea/tone matching, ~2.7k LOC placement/size-fitting). Placement is NOT in koharu-renderer.
- Desktop/editor assumptions: koharu-scene = file-backed SQLite `.khr` only (exclusive lock, WAL, undo, C2PA);
  koharu-pipeline = global `stop()`, never-pruned run history, fixed AHEAD=3, config via koharu-config (keyring).
  koharu-renderer needs koharu-scene types; starts a fonts-index download (6.5 MB) on `new()`.
- koharu-ml direct has **no GPU serialization** on CUDA → Sumi needs its own single-owner GPU queue.
- koharu-runtime: `device()` downloads **everything** for the backend (~3.16 GB: CUDA 13.3 wheels 1.5 GB, libtorch
  2.16 1.1 GB, llama.cpp 261 MB, stable-diffusion 260 MB) even if unused; store path not configurable
  (Windows release: `<exe>/store` else %LOCALAPPDATA%/koharu/store; Linux ~/.cache/koharu/store); no CPU fallback;
  CUDA driver ≥13.0, cc ≥7.5. Cold first start 178 s.
- Build prerequisites: LLVM/libclang ≥22.1.8, NASM, MSVC via vcvars64 (git-bash link.exe shadows it), Rust 1.101.
  **Must copy Koharu's Cargo.lock** (opencl-sys 0.6.8 breaks; 0.6.7 works) and replicate its `[patch.crates-io]`
  forks (imageproc, wgpu) – they don't propagate to dependents.
- Licenses: crates MIT/Apache (pipeline + BSD-3 Telea, leptonica + BSD-2). Models used: layout apache-2.0, Hayai OCR
  apache-2.0, lama-manga MIT, yuzumarker MIT. Avoid Qwen-Image (research-only), Ideogram (non-commercial).
  **Fonts dataset mayocream/fonts has no license metadata** and defaults include commercial/freeware faces → risk.
- Artifacts: %TEMP%/sumi-research/p0a-koharu-lib/spike (bins `direct`, `pipeline_run`).

## P1a Koharu reuse mechanics (2026-12-28, prototype run)
- Only the `Pipeline` facade is public; all stage fns are private/pub(super)/pub(crate) (0 pub fns in stages).
- Classes: PURE – inpaint telea/tone/align, detect tree, layers crops/masks; LIGHT (scene value types) – flat, windows,
  redraw, simplify, free; ENTANGLED (Session/Task/Renderer::get) – stage entry points, read/write, placement mod/size,
  translate/*. room.rs and kernel.rs need `&Project`, which can only come from a SQLite-backed Session.
- Prototype: visibility-only patch (7 files, +31/−22) on a copy made the inpaint quality stack callable with images/rects;
  all 7 checks passed. Artifacts: %TEMP%/sumi-research/p1a-koharu-entangle/ (koharu-pipeline-algorithms.patch, proto/).
- Upstream: #904/#1476 (headless/server) closed "not planned" 2026-12-03. Focused pipeline PRs merge fast (#1651, #1929).
  CONTRIBUTING: a human must author/own PRs (no autonomous PRs) → Jery submits.
  Runtime PR (store root + skip llama/diffusion; store/mod.rs:20-29, packages/mod.rs:50-88, lib.rs:32-63, ~60-100 LOC) = plausible.
- Churn: 108 releases and two breaking pipeline rewrites in 3 months. Pure files are stable once added; placement churns
  (+1553/−222 per month). Estimated patch rebase 5–15 min per bump.

## P1b CLI vs Koharu scoreboard (2026-12-28, run on 15 pages: 3 samples + 12 Yotsuba device pages)
| Stage | Winner | Notes |
|---|---|---|
| Dialogue detection | Koharu (slight) | splits title/sign columns Sumi merges; Sumi missed 4 regions |
| SFX detection | Koharu (onomatopoeia=true) on breadth, Sumi on small p01 SFX + precision | Koharu default ono=false drops SFX; ono=true has FPs (Latin packaging) |
| OCR | Koharu 11–12 of 15 disputes | Hayai covers ja/zh/ko/en |
| Inpaint | Koharu 4/6 hard cases, Sumi 1 (screentone) | Sumi over-erases: mask.rs masks all glyph pixels in bbox, ono threshold 0.30 |
| Lettering | Sumi (Koharu placement not fairly measured) | placement only runs inside Koharu's LLM translate stage |
- Speed: Koharu detect+OCR+inpaint median 0.68 s/page vs Sumi full pipeline 3.7 s/page.
- One process can't comfortably hold ORT + libtorch: Sumi's ORT arena hit 11.4/12 GB and OOM'd LaMa at 1110x1600.
- Unique Sumi value: painted-SFX lettering + lexicon (sfx.rs), bubble-shape lettering (typeset.rs/shape.rs),
  reading order (blocks.rs), Fume offline JP→EN (ORT-only), page-context prompts.
- Artifacts: %TEMP%/sumi-research/p1b-cli-map/ (sheets/, analysis*.txt).

## P0b2 full-res compression (2026-12-28, run; Yotsuba to! from m52 + labelled substitutes)
- WebP 95 recommended as the single shared value. WebP 80: lost SFX (Sailor Moon 4/6 kept), matched CER 0.0152 (2.3x q95),
  softer lettering edges, and with passthrough-if-larger only ~6% (device pages 2.8%) more upload savings than q95.
- Full report: %TEMP%/sumi-research/p0b2/REPORT.md.

## P1e model scout (2026-12-28; smoke tests CPU only, vs Koharu pseudo-GT, weak statistics)
- Keep as baseline: koharu-layout-highres (ONNX port erdeneetemp, 175 MB), Hayai v2.7 (ONNX export: int8 268 MB),
  lama-manga, Fume (448 MB int8; 51.99 chrF++ beats 2B GGUF manga fine-tunes at ~45–47).
- Candidates to A/B on the 15-page corpus:
  - OCR muscgab/manga-ocr-charspot-v2-small: apache-2.0, 42 MB, 11.8 ms/crop CPU, CER 2.3% vs Hayai.
  - Inpaint JustANormalTinkerer/hayai-inpaint-nano: apache-2.0, 9.2 MB, ~130 ms/ROI CPU; needs real glyph masks.
  - LaMa ONNX quant Liiesl/lama-manga-onnx-quant: int8 60 MB / fp16 109 MB.
  - Font ogkalu/yuzumarker-font-detection-onnx: int8 36 MB.
- Watch: hayai-ocr-v2.8 (bad-rc), koharu-layout-3-rc (DINOv3 licence, text+SFX only).
- Avoid (licence): Sugoi, NLLB-distilled, Sakura/GalTransl, PLaMo (conditions), AGPL YOLO layout models.
- Licence metadata missing (bases MIT/Apache): Fume, Hayai ONNX export.
- Report: %TEMP%/sumi-research/p1e-model-scout/REPORT.md.

## P1d ORT vs libtorch (2026-12-28, run, 15 pages, GPU idle checked)
- ORT CUDA (Rust ort rc.15) matches Koharu: layout 98.3% recall / IoU 0.92; Hayai v2.7 ONNX **FP32** 97.4% exact, CER 0.007
  (FP16/INT8 loop and drop to 84–92% → ship FP32); ogkalu LaMa ONNX 42.70 dB vs Koharu 42.41 dB against Koharu's plate.
- Install size: ORT **2.60 GB** (trimmed runtime 1.485 GB: ORT 199 MB, cuBLAS/cufft/cudart 710 MB, cuDNN 576 MB; models
  1.18 GB) vs libtorch **4.79 GB** (all 11 CUDA DLLs load, no trimming possible).
- Speed (median/page): layout 414 ms (GPU 272 + unoptimised Rust post 92), OCR 143 ms (libtorch 170),
  inpaint 372 ms whole-page (Koharu windowed 117 ms) → port IOPaint windowing.
- Layout: use perennialtech/koharu-layout-highres-onnx split export (Apache-2.0, 165 MB + 2 MB fp16 mask head);
  cli's erdeneetemp export is ~4x slower (launch-bound). conv search = heuristic; CUDA EP memory limit ~1500 MB.
- koharu-ml layout types compile torch-free (7 files + koharu-leptonica); feature-split patch possible.
- Hayai ONNX export has no licence tag → prefer re-exporting from the Apache-2.0 safetensors.
- Artifacts: %TEMP%/sumi-research/p1d-ort/.

## P1c lettering placement, Koharu vs Sumi (2026-12-28, run, same English text both sides)
### Verdict
- Fair test passed: identical Sumi English lettered by real Koharu `placement::place` on 15 fresh sessions; 97 blocks matched on 12 pages. Genuine hosted Translate stage also ran end-to-end (15/15 pages, 1.0–1.8 s/page, 110 laid out, 13 ovf, 16 hy).
- **Trade-off, not a clear winner.** Koharu: larger, page-consistent dialogue (median font size +15%, 57/97 >1.1×, only 1/97 tiny-text) but **13/97 hyphenated blocks** and **12/97 renderer-flagged overflow** (4/14 blocks on the 4-koma page; 2 visibly severe spills). Sumi: **0 visible spills, 1/97 hyphenated**, but **17/97 micro-text blocks** (10 Yotsuba dialogue, 6 4-koma, 1 SFX) — worst 7 px vs 23 px in a 139×229 bubble.
- By-eye over 97 pairs: Koharu ~30 better, Sumi ~17, rest ties; Sumi wins SFX/free text and Koharu overflow/hyphen cases, Koharu wins Yotsuba dialogue readability.
- **Port the ideas, not the module:** Koharu `placement` is ~2.7k LOC entangled with `&Project`, `Renderer::get()`, `koharu-ml` split, `imageproc`. Sumi `typeset.rs` + `shape.rs` = 974 LOC, `ab_glyph` + `RgbImage` only.

### Findings
- **Koharu deps:** `mod.rs`/`size.rs`/`room.rs`/`kernel.rs`/`free.rs` need `&Project` (only via SQLite `Session`); `size.rs` + `mod.rs` need `Renderer::get().layout()`; `room.rs` needs `koharu_layout_highres::{Split,split,straddles}`; `simplify.rs`/`kernel.rs` need `imageproc`/`yuzumarker_font_detection`. Callable with a 2-line visibility patch; placement ~19.5 ms/page.
- **Koharu policy by design** (`mod.rs` doc): lift text to page median size; a balloon that can't hold it keeps the size and runs past the room → why overflow exists.
- **Sumi policy:** max font = 1.1× median detector-box short side (`pipeline.rs:617-629`) + page-median cap pass 2; fit order plain → widen 1.15 → hyphen (strict `split_word`: ≥6 letters, ≥3 per side, not near apostrophe). Tiny text comes from the source-glyph cap collapsing on vertical text/ruby.
- **`overflowed` ≠ visible spill:** renderer `lines.rs:134`/`fit.rs:464`; only 6/12 have ink outside `frame_rect`, 4 severe-ish, worst +10.6 px on a 33.7 px 4-koma frame; 2 clearly visible.

### Numbers
- Totals (97 matched): Sumi hyphen 1 block (2 marks), Koharu **13 blocks/13 marks**; Koharu overflow flag 12/97; K/S font ratio median **1.15**, mean **1.31**; Koharu >1.1× 57/97, ±10% 28/97, <0.9× 12/97. By kind median K/S: bubble 1.16, free 0.87, SFX 0.71.
- Per-page font mean (S → K): p01 8.6→8.7; p02 10.1→10.3; p03 6.1→7.8 (4 ovf, 3 hy); ch101_p010 18.8→21.2; p018 16.9
...
### Recommendation
1. Engine core letterer = Sumi `typeset.rs` + `shape.rs` (→ `sumi-letter`): pure, no `&Project`/scene, fits bubbles, rare hyphen, byte-identical CLI.
2. Backport two Koharu ideas into Sumi's fitter: **page-level size floor/growth** (`size.rs` idea; kills the 17/97 micro-text blocks) and **balloon room splitting** (`room.rs` idea for multi-text bubbles).
3. Do **not** adopt unbounded overflow (12/97 flags, 4/14 4-koma) or eager dictionary hyphenation (13/97 vs 1/97); use bounded spill (≤3–5% of room) or readable floor, keep Sumi's hyphen order.
4. Keep `placement::place` as a benchmark oracle behind `sumi-koharu` / `placement_compat` (D16) — proven callable, ~20 ms/page — not a runtime dependency. Adopt `koharu-renderer` later only as glyph rasterizer if needed.
5. Gate any port on re-running this fair test: 0 visible spills, hyphenated ≤1, micro-text ≈0, K/S size near 1 without Koharu's overflow rate.

## Scratch clones
`%TEMP%/sumi-research/`: `koharu`, `Yakuyomi` (with `mihon` remote), `yakuyomi-engine`.
