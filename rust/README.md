# manga-rs — Rust rewrite of the manga translation pipeline

A clean, focused, single-binary implementation of the lab pipeline
(`../pipeline/` is the Python reference):

```
detect (RT-DETR-v2)  ->  OCR (manga-ocr)  ->  translate (Fume ONNX | OpenAI-compatible API)
   ->  Koharu glyph layout masks  ->  SFX (Moji detect -> Koharu filter -> Baberu OCR -> lexicon/LLM)
   ->  LaMa inpaint (glyph-pixel masks)  ->  lettering (Anime Ace dialogue / Bangers SFX)
```

It loads the **same ONNX models** from `../models/` and the **same onnxruntime.dll** /
CUDA+cudnn DLLs from the lab venv (`../.venv/Lib/site-packages/onnxruntime/capi`), so the
inference results match the Python reference; only the glue (image ops, tokenisers,
lettering) is native, and that glue is verified bit-identical where it feeds a model.
See `../notes/BENCH.md` for benchmarks and the parity report.

## Build

```bash
cd rust
cargo build --release            # -> target/release/manga-rs.exe
cargo test --release --lib       # unit tests (resampler, SPM decoder, mask, sfx lexicon, ...)
cargo clippy --release --lib --bins --examples
```

Requirements: Rust stable >= 1.92 (pinned in `rust-toolchain.toml`), MSVC toolchain on Windows,
and the ONNX Runtime 1.32 DLL + CUDA 13 / cuDNN 9 runtime (the lab `.venv` already provides
them; `ort` is built with `load-dynamic`, nothing is linked at build time).

**Windows note.** `rust/.cargo/config.toml` is gitignored (machine-specific): Git for Windows
ships a GNU `link.exe` that shadows MSVC's linker, so the config pins the MSVC linker and
Windows SDK lib directories, e.g.

```toml
[target.x86_64-pc-windows-msvc]
linker = "C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.51.36231/bin/Hostx64/x64/link.exe"
rustflags = ["-L", "C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/um/x64",
             "-L", "C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/ucrt/x64"]
```

## Usage

Same CLI surface and defaults as `python -m pipeline.cli`:

```bash
manga-rs INPUT... [-o OUTDIR] [--backend local|openai] [--conf 0.30] [--no-uppercase]
         [--no-debug] [--device auto|cuda|cpu] [--min-ocr-conf 0.5] [--no-sfx]
         [--sfx-conf 0.25] [--no-layout-mask]
```

Inputs may be JPEG or PNG (JPEG decoding is pixel-identical to Pillow's). For each page it
writes `<out>/<stem>-translated.png`, `<out>/<stem>.json` (blocks, devices, timings) and,
unless `--no-debug`, `<stem>-01-detect.png`, `-02-mask.png`, `-03-clean.png`.

### Environment variables

| var | meaning |
|---|---|
| `MT_ROOT` | lab root (default: parent of the crate dir) |
| `MT_DEVICE` | default for `--device`: `auto` / `cuda` / `cpu` |
| `MT_GPU_MEM_MB` | CUDA arena memory limit in MB |
| `MT_CUDNN_BIN` | override cuDNN bin dir (default: venv `nvidia/cudnn/bin`) |
| `MT_VERBOSE` | print model load time, unrounded stage timings, non-fatal errors |
| `ORT_DYLIB_PATH` | override the onnxruntime.dll path |
| `MT_BASE_URL`, `MT_API_KEY`, `MT_MODEL` | OpenAI-compatible endpoint for `--backend openai` |

## Modules (one per stage)

| file | role |
|---|---|
| `runtime.rs` | project paths, device policy (`auto`: CPU for detect/OCR, CUDA for inpaint/translate/mask), session factory, CUDA/cuDNN DLL search paths, env vars |
| `image_util.rs` | `RgbImage`, Pillow-exact resampler (fixed-point, pass-order rule), Pillow `convert("L")` luma, crop/save/PNG helpers |
| `detect.rs` | RT-DETR-v2 bubble/text detector (ogkalu) |
| `blocks.rs` | bubble association, free-text clustering, reading order, has-Japanese |
| `mask.rs` | glyph-level inpaint mask (Koharu) with padded-rect fallback, elliptical dilation |
| `ocr.rs` | manga-ocr encoder/decoder (batched, int8) |
| `spm.rs` | hand-written SentencePiece model parser & decoder (exact HuggingFace/SPM semantics) |
| `fume.rs` | Fume page translator (256-token windows, beam search k=4, self-KV cache) |
| `translate.rs` | backend facade + OpenAI-compatible `/chat/completions` client (dialogue + SFX prompts) |
| `inpaint.rs` | LaMa-manga dynamic-shape inpainter (numpy `reflect` padding) |
| `layout_mask.rs` | Koharu layout mask model (text/ono/bubble/panel/glyph) |
| `detect_moji.rs` | Moji Detect RF-DETR (SFX-aware text regions, class-agnostic NMS) |
| `ocr_baberu.rs` | Baberu OCR (DINOv2 + 6-layer decoder int8, KV-cache greedy decode) |
| `sfx.rs` | SFX lexicon (235 entries, kana folding, doubled/rendaku forms) + Bangers display lettering |
| `typeset.rs` | lettering engine: hinted advances, word wrap, binary-search fit, ink picker, coverage rasteriser with disk-dilation outline, rotation |
| `pipeline.rs` | `Pipeline` (models + fonts loaded once) and `process_page` orchestration |
| `main.rs` | `manga-rs` clap CLI |

`examples/dev_*.rs` are small probes that print stage results for manual parity checks
(`cargo run --release --example dev_moji` etc.).

## Parity status

`blocks[]` in the output JSON (kind, union, bubble, text, ocr_conf, translation,
fit.font_size/lines/stroke/vertical/fill/stroke_fill) is **identical to the Python
reference on all 3 reference pages**, as are device assignments. Reset of the PNGs differs
only by anti-aliasing coverage (lettering) and by a 1-px mask rim on pages 02/03 (OpenCV
fixed-point bilinear for the layout mask logits upsample). Details and numbers:
`../notes/BENCH.md`.
