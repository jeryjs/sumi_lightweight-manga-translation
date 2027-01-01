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
- Scratch copies: ./.research/p0d/.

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
- Artifacts: ./.research/p0b-compression/.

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
- Artifacts: ./.research/p0a-koharu-lib/spike (bins `direct`, `pipeline_run`).

## P1a Koharu reuse mechanics (2026-12-28, prototype run)
- Only the `Pipeline` facade is public; all stage fns are private/pub(super)/pub(crate) (0 pub fns in stages).
- Classes: PURE – inpaint telea/tone/align, detect tree, layers crops/masks; LIGHT (scene value types) – flat, windows,
  redraw, simplify, free; ENTANGLED (Session/Task/Renderer::get) – stage entry points, read/write, placement mod/size,
  translate/*. room.rs and kernel.rs need `&Project`, which can only come from a SQLite-backed Session.
- Prototype: visibility-only patch (7 files, +31/−22) on a copy made the inpaint quality stack callable with images/rects;
  all 7 checks passed. Artifacts: ./.research/p1a-koharu-entangle/ (koharu-pipeline-algorithms.patch, proto/).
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
- Artifacts: ./.research/p1b-cli-map/ (sheets/, analysis*.txt).

## P0b2 full-res compression (2026-12-28, run; Yotsuba to! from m52 + labelled substitutes)
- WebP 95 recommended as the single shared value. WebP 80: lost SFX (Sailor Moon 4/6 kept), matched CER 0.0152 (2.3x q95),
  softer lettering edges, and with passthrough-if-larger only ~6% (device pages 2.8%) more upload savings than q95.
- Full report: ./.research/p0b2/REPORT.md.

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
- Report: ./.research/p1e-model-scout/REPORT.md.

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
- Artifacts: ./.research/p1d-ort/.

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

## P1f model A/B on ORT (2026-12-28, run, human-audited GT)
### Verdict

- **Layout post-opt**: keep it. `post_ms` mean **103.54 → 20.03 ms (5.17×)**; layout JSON identical on 15/15 pages and **119/119 per-letter masks byte-identical**.
- **OCR**: split. **charspot-v2-base** wins total edits (24 vs 41; CER 2.16% vs 3.69%, macro 2.11% vs 2.66%), dense/printed text, model size (193 MB vs 856 MB) and VRAM (229 vs 1117 MiB). **Hayai fp32** wins normal dialogue (98.0% vs 96.1% EM, 0.20% vs 0.50% CER) and SFX CER, but mangles ISBN/small print. **charspot-small** equals base overall CER at 42 MB and is the only fast CPU OCR (17 ms/crop). GPU/CPU outputs identical (117/117).
- **Inpaint**: all usable; pooled in-mask PSNR spread ≤0.6 dB. **ogkalu LaMa whole** is visually cleanest (333 ms/page, 3.9 GB peak). **Liiesl fp16/int8** close in quality (935–1081 MiB, ~415 ms/page); int8 leaves occasional speckles. **nano** fastest (93 ms/page GPU, 0.43 s/page CPU) but visibly blurs line art/screentone. Fixed-512 models avoid an ORT CUDA dynamic-shape slowdown that hits windowed ogkalu (~980 ms/page median).
- **Font**: **int8 is not usable**: batch-size dependent (same crops fp32 batch1 vs batch8 maxdiff 0.0, int8 **162.69**), only 14.5% block / 11.8% crop top-1 agreement at batch=1 (cosine 0.15), and slower than fp32 on GPU and CPU. Use fp32.
- **Parity checks**: Hayai GPU = P1d `ocr_fp32_k512` (117/117, 0 diffs); ogkalu whole = `inpaint_ort` (maxdiff 0); masks from new layout = `masks15` (119/119).

### Findings

- **Human GT**: 117 blocks (107 Text, 8 readable SFX; 2 excluded as illegible). All disputed regions visually read from enlarged crops. GT confirms all models share 2 errors: page01#04 `べ` read as `ぺ` (all), y101p018#07 `ロとう` read as `0とう` (all).
- **Dialogue (102 Text blocks, lenient norm)**: Hayai CER 0.20% / EM 98.0% (2 edits); base 0.50% / 96.1% (5); small 0.60% / 95.1% (6). Charspot errors: brackets `『』` vs `「」`, dropped dakuten `お゙ー→おー`, small adds `きょぅこ`.
- **Printed/latin/symbol Text (5)**: Hayai CER 32.77% EM 20% (39 edits); small 15.13% / 20%; base 15.97% / 40% (base gets `¥` and nearly the full ISBN line; charspot still fails pen label and adds one `I` in `YOTSUBA&!KIYOHIKOAZUMA`).
- **SFX (8)**: Hayai CER 12.50% EM 75%; small/base 31.25% / 87.5% (7/8 exact, but `Pan de maebay!!` is badly garbled).
- **Raw NFKC text CER/EM**: Hayai 4.87%/88.8%; small 3.22%/88.8%; base 3.13%/90.7%.
- **Inpaint port**: `processor.rs` (contour boxes, margin 128, WHOLE=800, ceil-mod-8 pad, alpha blend) + `windows.rs` planner (66 windows/15 pages, 28 >512 handled by aspect-preserving fit for fixed-512 models — our harness choice, not an upstream contract). All runs used the same `masks15`-derived masks.
- **Visual audit (6 hard crops read + 15 full sheets)**: ogkalu windowed/whole cleanest on white and SFX; liiesl int8 speckles on white and smears the screentone sign; nano blurs/breaks thin line art and screentone; all ORT LaMa variants smooth the p03 screentone sign because Koharu fill tiers are not ported. Whole-page PSNR is dominated by unmasked-region differences because P1d masks miss some text Koharu removed (e.g. y104p053 ISBN/credits).
- **Font batch test**: Python ORT confirms fp32 batch-invariant (0.0) while int8 batch1≠batch8 (162.69 maxdiff), repeatable within a batch; int8 batch1 vs fp32 top-1 2/8 with per-crop cosine 0.01–1.0. Graph cause not inspected (`onnx` package unavailable).

### Numbers

**OCR (15 pages / 117 crops, load excluded)**

| Model | size | GPU total / ms/crop / med page | CPU total 
...
### Recommendation

**Quality GPU (~719 MB total; 12 GB):**
- Layout: keep highres fp32 + mask-head fp16 = **175.5 MB**.
- OCR: **charspot-v2-base 193.0 MB** (24 edits, best macro CER, better printed text, 16 ms/crop, 229 MiB). Alternative: Hayai fp32 **855.6 MB** if dialogue-only fidelity matters (+663 MB, +888 MiB, 98.0% dialogue EM but poor ISBN print).
- Inpaint: **ogkalu LaMa 206.3 MB whole-page** (best visual audit, 333 ms/page avg, 3.9 GB peak). If VRAM tight: **Liiesl int8 59.8 MB** (935 MiB, ~389 ms/page, pooled PSNR 25.86, slight speckle artifacts) or ogkalu Koharu-windowed (1.7 GB, ~0.87 s/page).
- Font: **fp32 144.5 MB**. Never int8.

**Light/CPU (~371 MB including font; 227 MB without font):**
- Layout: same 175.5 MB (older 88.5 MB fp16 layout exists but was not re-validated here).
- OCR: **charspot-v2-small 41.9 MB** (17 ms/crop CPU, 12.1 GPU, same overall CER as base).
- Inpaint: **nano 9.2 MB** (0.43 s/page CPU, 93 ms/page GPU, 667 MiB; visibly blurrier on line art/screentone).
- Font: **fp32 144.5 MB** (CPU 77 ms/crop; 5-margin sweep ~45 s/15 pages).

Follow-ups: lock OCR policy (charspot-base default vs Hayai dialogue), drop font int8 and record batch-dependence, pick inpaint shipping policy (whole-page ogkalu vs fixed-shape Liiesl int8/nano), and second-audit ambiguous GT if OCR choice is contested.

## P1g cross-page context (2026-12-28, run; Yotsuba to! ch102 p035–040 + ch103 p001–028, 30 text pages, 181 blocks)
- **Caveat:** the LLM runs used a local Gemma 4 12B, not Gemini as briefed. Re-check with the production LLM before
  treating the LLM numbers as final.
- LLM: no robust gain. Depth 1 source-only best: checks 87.5% vs 86.8% baseline (after correcting regex misses),
  judge 55.7% (7W/11T/4L, not significant). Depth 3, lookahead, source+translation and N=3 batching were at or below
  baseline; source+translation propagates its own errors ("Enaga", "Tsubasa"). Context helps when the previous page
  names the referent (p022, p024/25) and hurts when the model copies it wrong (p037 "Tsuba").
- Cost: depth 1 doubles prompt tokens, +0.16 s/call median (0.72 → 0.88 s).
- **Fume (offline) clearly benefits:** previous-page source fits its 256-token encoder window (180/180 lines, max 119
  tokens); checks 55.9% → 63.2% (+7.4pp, deterministic) for +0.08 s/page. fume.rs needs a context parameter.
- Chapter boundary not really exercised (boundary pages were empty) – unverified.
- Report: ./.research/p1g-context/ (REPORT.md, results/).

## I3 engine corpus (2026-12-28, run, 15 pages, --backend local)
- 0 failures; median 1585 ms/page; peak VRAM 7135 MiB (caps total 5.6 GB; Fume uncapped). Stage medians: detect 412,
  ocr 138, translate 104, inpaint 932 (windowed ogkalu = bottleneck; whole-page was 333 in P1f), letter 10, sfx 0 (never fired).

## R1 corpus (2026-12-28; GPU not idle at start: 32%, 2.4 GB)
- Medians ms: detect 409, ocr 130, translate 94, inpaint 953, letter 9; total 1582; peak VRAM 7167 MiB (≈ I3).

## R3-pre Chinese (zh) path (2026-12-28, run; 8 substitute MangaDex zh pages, hand-audited GT)
- Detection: koharu layout covers every CLI zh dialogue block (50/57 IoU≥0.5; misses = watermarks/artifacts) + finds 7 SFX.
- OCR dialogue CER / exact: Paddle PP-OCRv4 0.64% / 88% (10.9 MB, CPU 86 ms/page); Hayai FP32 5.1% / 63%;
  charspot base/small ~23–24% / 0% (vocab lacks 17% of zh chars) → charspot is ja-only.
- Crops need the CLI's 4 px margin (0 px changed 11–22 of 58 strings).
- Opus zh→en: frequent name/idiom errors, no context → offline fallback only; LLM default when configured.
- Report: ./.research/r3-pre/REPORT.md.

## I3b engine latency (2026-12-28, run, 15 pages, GPU idle)
| Run | Median ms | p90 | First page | Pages/s | Inpaint med | Peak VRAM MiB |
|---|---|---|---|---|---|---|
| baseline (windows) | 1773 | 2146 | 3724 | 0.65 | 985 | 7167 |
| buckets 512/768/1024 | 1148 | 1320 | 2700 | 0.91 | 418 | 8253 |
| Liiesl int8 fixed-512 | 1029 | 1279 | 2747 | 0.97 | 374 | 6385 |
| **final: whole-page 4 GiB + translate∥inpaint + warm-up** | **866** | **1077** | **1199** | **1.14** | 345 | 9679 |
- Whole-page below a 2560 MiB arena OOMs (int8 fallback catches it). Fume cap (1024 MiB) showed no effect – unverified.
- SFX now fires (8/9 corpus SFX), via kana→romaji fallback when the lexicon misses; quality of that fallback is weak.
- Artifacts: ./.research/i3b/.

## X1 on-device Android feasibility (2026-12-29, run on M52 = SD778G, 7.5 GB; CPU EP, 3 low-res sample pages)
- sumi-engine + sumi-server cross-compile for aarch64-linux-android (NDK 29, vcvars64 for host build scripts) after
  dropping ureq native-tls (openssl-sys fails) - needs rustls or feature-gating. CLI refuted on Android (rfd, TUI).
- Official ORT AAR 1.31.1 (arm64 .so 34.2 MB) loads via ort load-dynamic, api-31 match. CPU EP works; XNNPACK breaks
  charspot/mask-head fp16; NNAPI rejects layout, no speedup; QNN not in AAR.
- BLOCKER: koharu-layout-highres (fixed 1920 fp32) OOM-killed every run (>3.7 GB anon RSS; mask head alone 2.0 GB, 8 s).
- Works: charspot-v2-small 0.1-0.25 s/crop; inpaint Liiesl int8 8-13 s/page, ogkalu 13.5 s, hayai-inpaint-nano 0.9 s/512 window.
- Best path if pursued: sumi-server in-process on loopback via a small crates/sumi-android shim; connector unchanged
  (just an "on-device" endpoint). First needs a phone-sized layout model (<~2 GB RSS), e.g. rfdetr-seg-1152 / fp16 variants.
- Artifacts: ./.research/x1; device /data/local/tmp/x1.

## L1 how LemonMTL / Yakuyomi run on phones (2026-12-29, code read; report ./.research/L1/REPORT.md)
- Both: CPU-only, small mostly-quantized models, warm engine, page pipelining. Yakuyomi (GPL, ideas only): DBNet@1024 NCNN
  fp16, 0.79 s detect + 1.25 s OCR/page on SD 8 Gen 3, 1.9-2.1 GB peak. LemonMTL (Apache): 37 MB default model set,
  layout RF-DETR 528 TFLite tiled (whole page + <=6 tiles), AnimeText YOLO12N default.
- Cheap-mask idea (key for RAM): no heavy seg head. Yakuyomi gets a per-pixel stroke mask from the same DBNet forward;
  LemonMTL TextMask.kt = luma-vs-border ink test per box, stroke components, clip to bubble. Erase = mask ∩ translated boxes.
- Inpaint: fixed 512 (LemonMTL) / 768 (Yakuyomi) tiles grouped per panel, write back masked pixels only.
- Runtime: keep ORT (only mature Rust binding, widest EPs incl. QNN for X Elite/Android); NCNN/MNN Rust bindings immature.
- Fresh: charspot-v2 nano/tiny/small are Apache-2.0 (7.8/21.5/41.8 MB, 2026-12-26). Rejected: koharu-layout-3
  (DINOv3 licence, ~720 MB), meangrinch comic-layout (non-commercial), speech-bubble YOLO11n (CC-BY-NC).
- Licence discrepancy: LemonMTL's layout model table says AGPL, HF tag says Apache - verify before use.

## HF-SCOUT fresh models (2026-12-29, CPU smoke tests on 3 samples; report ./.research/hf-scout/)
- Layout: perennialtech/koharu-layout-3-onnx (fp16 ~760 MB, GPU only; claims text recall 98.1%, SFX 91.1%) = likely quality
  leap, unmeasured -> X2. moji-detect-deimv2 (most SFX, 612 ms CPU, 728 MB RSS), moji-detect-rfdetr (354 ms, 608 MB),
  LGLayout (42 MB, 67 ms, 206 MB; no text-in-bubble boxes), ogkalu v4-s int8 (11 MB, 115 ms, 271 MB).
- Pixel text masks (replacement for the heavy highres mask head): neavo/LGTextMask (30 MB, ~3 ms/block, 141 MB RSS, clean);
  bubblewright/manga-letter-segmentation (20 MB, claims IoU 0.918 text / 0.806 SFX, 70-85 ms/block).
- OCR: nothing beats Hayai 2.7 (folded CER 0.86%); Kellenok/PP-OCRv6_manga = tiny full-page option (12 MB, ~1.1 s/page CPU).
- Inpaint: no phone winner; perennialtech/lama-halo cleans SFX halos but 25-34 s/page CPU (GPU untested).
- Translation: Fume int8 still the standout offline (1.07 s/page CPU, 811 MB). Untested: Hy-MT2-1.8B v5, Index-Translate-2B, Rikai-0.8B.
- VLM: PaddleOCR-VL-1.8-manga GGUF, DT-OCR-1.0, Falcon-OCR (GPU class); tiny OCRia-nano / Caspian-OCR-Mini (unproven on manga).

## X2 layout memory tiers (2026-12-29, run; 15 pages, 5070 Ti + CPU + M52)
- The 1920 mask head is the memory hog: +3.8 GB VRAM / +4.3 GB commit over main-only. Chunking queries through the head
  (8-16 at a time) is quality-neutral (+-1 px) and cuts 1920 to 3.5 GB VRAM. GPU only: on CPU chunking raises RAM.
- Own re-export of highres (exact parity at 1920 via fp16 MultiHeadAttention rewrite, 199 ms main). Valid sides are
  multiples of 24: h1272 (2.8 GB VRAM, OCR exact 91.6%), h1032 (1.9 GB, 89.9%) - visible inpaint residue on hard crops.
  koharu-1152: OCR 80.7%, not worth it. M52: h1032 + chunked head runs (~21 s/page, swaps); h1272 and 1920 OOM.
- koharu-layout-3-onnx (GPU only): 217 ms/page, ~1.5 GB VRAM; lettering-only (text+SFX, no bubbles/panels), over-segments
  (precision 0.71) and misses 7 blocks -> a lettering-quality option only when paired with a bubble/panel detector.
- CTD: light box-only tier (491 MiB VRAM, 13 ms GPU, 0.35 s CPU, 338 MB on M52 fp32): bubble recall 0.948, lettering 0.697,
  no panels/masks. meangrinch: 7.8 GB VRAM, no dialogue lettering -> drop.
- X2b (rerun): per-box masks vs highres masks (119 blocks): LGTextMask IoU 0.72, recall 0.80, 5 ms/block, 261 MB -
  best cheap option but misses barcodes/logos/thick glyphs and over-erases art when the box overlaps it; letter-seg (BW)
  IoU 0.41, recall 0.42, 85 ms/block -> drop. Neither replaces the head alone: LG + box/ink fallback for low tiers.
- Cheap detectors vs GT (117 blocks): ogkalu v4-s int8 = best cheap lettering (11 MB; recall 0.78, IoU 0.69; bubbles 0.92;
  104 ms CPU, 304 ms / 239 MB M52; no panels). LGLayout = panels 71/71 + bubbles 0.94 (1.1 s / 363 MB M52) but no in-bubble
  text boxes. moji-rfdetr/deimv2 are bubble detectors (lettering recall <0.19). Low-tier pair: ogkalu + LGLayout ~1.4 s / ~600 MB M52.

## WSA tier run (2026-12-30; WSA Android 13 x86_64, 6 GB, no root; host Ultra 9 = high-end proxy, not a phone CPU)
- Engine + ORT AAR 1.31.1 build and run for x86_64-linux-android (report .references/reports/wsa.md).
- lite-4g PASS: 15 pages x2, 0 failures, 1.49-1.57 s/page, peak RSS 2.0 GB.
- mobile-8g FAIL at 6 GB: sparse page 5.6 s but 4.5 GB RSS; dense page 600 s at 5.1 GB RSS (memory thrash: CPU mask head
  51 s, OCR 430 s). E5's 3.2 GB WS understates Android RSS (4.5-5.1 GB). Auto-pick floor (2500 MiB free) would choose
  mobile-8g on this device and fail.
- Tachi debug x86_64 installed on WSA with the owner's restored autobackup (585 manga).

## H1 hybrid detection for mobile-8g (2026-12-30, run on M52; report .references/reports/h1.md)
| Variant | Recall | OCR exact | Mask IoU | M52 wall p50 / p90 | Peak |
|---|---|---|---|---|---|
| h1032 (current) | 0.928 | 0.961 | 0.883 | 44.7 / 50.5 s | 2823 MiB |
| h912 | 0.901 | 0.960 | 0.865 | 28.2 / 33.2 s | 2279 MiB |
| h792 | 0.901 | 0.980 | 0.840 | 19.6 / 23.0 s (stage total 14.3 s) | 1904 MiB |
| hybrid1 (cheap boxes + h792 on union crop) | 0.847 | 0.968 | 0.699 | 20.3 / 24.9 s | 2003 MiB |
| hybrid2 (cheap + LGTextMask + h792 on weak boxes) | 0.730 | 0.963 | 0.661 | 9.9 / 13.7 s | 1995 MiB |
- Hybrids don't pay off: lite misses are missed boxes, not bad masks, so escalation recovered 0 blocks.
- ~5.3 s/page of wall time on the M52 is the pure-Rust layout preprocess (not in stage timings) -> fixable.
- Accelerators: NNAPI rejects h792/h1032 (AddNnapiSplit); XNNPACK slower than CPU; QNN not in the ORT AAR.

## E7 layout preprocess + M52 re-measure (2026-12-30, run; report .references/reports/e7.md)
- Preprocess now reads only non-zero area taps, row-parallel, fused into the CHW write: bit-identical tensor (0 differing
  bits, 90 cases PC+M52). 1600 px page: PC 1.8-3.6 s -> 2-7 ms; M52 5.8 s -> ~11 ms. timings_ms.prepare added to total.
- M52 15 pages, 4 threads, 0 failures: mobile-8g h1032 wall p50 30.7 / p90 36.9 s, 2.8 GB; h792 17.0 / 25.4 s, 1.9 GB
  (ran throttled, 1.32-1.77 GHz); lite-4g 10.3 / 14.0 s, 1.37 GB. PC: gpu-8g 0.81 s unchanged, cpu-16g 14.9 -> 11.3 s.
- Visual check (sheets .references/research/e7/sheets/): h792 misses 3 small blocks (ch104_p053 price line - page left
  untranslated, ch101_p001 chapter badge, ch104_p029 small interjection) and over-erases a hand-drawn barcode
  (ch103_p026) - recall can't see extra blocks. h1032 wipes the ISBN area and letters garbage on ch104_p053.
  Untranslated blocks elsewhere are empty translator output (same in every tier); no erase-without-lettering anywhere.

## T1 empty translations (2026-12-30; report .references/reports/t1.md)
- 13/111 blocks empty on gpu-8g, none caused by the translator, context or JSON: 6 punctuation/symbol, 4 Latin/digit
  captions (ISBN, barcode, author, an English package label - keeping them is correct), 3 SFX (lexicon miss + romaji
  fallback rejects vowel-only/ASCII noise). Fume never returned empty dialogue.
- E7's examples were detection misses: page02 title missed by h1032/h792/h1272; the real 鉛筆 sign is missed by every tier.
- Real defects: (1) layout misses; (2) ISBN+price merged into one block at h1032/cpu-16g/lite-4g -> garbage lettering;
  (3) OpenAI-compatible path: native-tls cert-chain failure on this PC, and malformed model JSON ("[json]" prefix,
  corrupted bracket) aborts the whole page (2/5 page requests). Gemini accepts response_format json_schema -> clean arrays.
- Depth-1 context changed wording on 34/111 blocks, some worse - quality risk to watch.

## Scratch clones
`./.research/`: `koharu`, `Yakuyomi` (with `mihon` remote), `yakuyomi-engine`.

## Name clash: mangasumi.com "Sumi" (checked 2026-12-31, web search)
- Commercial, closed, cloud-only (no self-hosting), so it's outside the prior-art list; recorded for naming only.
- Product: translates the page open in the user's browser or in-app browser, erases the original text and re-letters it in
  place; JA/KO/ZH source, 34-134 target languages; offline pack only on iOS (4 GB+ RAM).
- Backend: page image -> Cloudflare relay -> OpenRouter VLM (Gemini; Grok/Qwen fallback). Credits: 1 page = 1 credit.
- Reach (store pages): Android 1K+ installs (listing published 2026-12-25); iOS 10 ratings, 3.6. Self-reported: 200K+
  pages, 50K+/week, 400+ sites tested.
- Sources: https://mangasumi.com/ , https://mangasumi.com/faq , https://mangasumi.com/privacy ,
  https://play.google.com/store/apps/details?id=com.mangasumi.app ,
  https://apps.apple.com/us/app/sumi-ai-manga-translator/id6774242495
- Quality vs ours: not measured. Possible B1 comparison on a few free pages.

## Sumi and a local LLM on one GPU (T5, 2027-01-01)
- When Sumi's stages and llama-swap share one GPU, LLM replies get 2-7x slower (Gemma4-12B p90 2.58 s with Sumi on
  CPU vs 9.28 s with Sumi on CUDA). Consider suggesting stages-on-CPU for shared setups. Details: .references/reports/t5.md.
