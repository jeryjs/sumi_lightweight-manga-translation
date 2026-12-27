# Python vs Rust — benchmark & parity report

Same models, same ONNX Runtime (the Rust crate `ort 2.0.0-rc.15` loads the very same
`onnxruntime.dll` 1.32 from `.venv/Lib/site-packages/onnxruntime/capi` via `load-dynamic`),
same `--device auto` policy (detect/moji/sfx-OCR on CPU, Kohara mask + Fume + LaMa on CUDA),
same flags, fresh process per run, the 3 reference pages (`inputs/*.jpg`), median of 3 runs.

Reproduce:

```bash
.venv/Scripts/python bench/run_bench.py --runs 3
MT_VERBOSE=1 rust/target/release/manga-rs.exe inputs/*.jpg -o C:/tmp/out   # raw (unrounded) stage timings
```

Machine: RTX 5070 Ti Laptop 12 GB, CUDA 13.5 + cuDNN 9 (venv wheels), Windows, Python 3.12 +
onnxruntime-gpu 1.32; Rust 1.101 stable, release profile `opt-level=3`, `lto="thin"`.

## Results

### Full mode (default flags: SFX + glyph masks + debug artifacts)

| | process wall s (min-max) | detect | ocr | translate | mask_model | sfx | inpaint | typeset | page total s | peak WS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Python (.venv, onnxruntime-gpu 1.32) | 20.64 (19.98-21.01) | 0.11 | 0.58 | 0.46 | 2.44 | 0.91 | 0.22 | 0.08 | 4.82 | 3647 |
| Rust manga-rs | 19.70 (18.82-20.03) | 0.12 | 0.58 | 0.42 | 2.51 | 0.87 | 0.23 | 0.004* | 4.73 | 3475 |
| speed-up (Python / Rust) | 1.05x | 0.92x | 0.99x | 1.08x | 0.97x | 1.05x | 0.97x | ~20x | 1.02x | 1.05x |

### Fast mode (`--no-sfx --no-layout-mask --no-debug`)

| | process wall s (min-max) | detect | ocr | translate | mask_model | sfx | inpaint | typeset | page total s | peak WS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Python (.venv, onnxruntime-gpu 1.32) | 8.87 (8.70-8.92) | 0.11 | 0.59 | 0.48 | - | - | 0.27 | 0.02 | 1.47 | 2163 |
| Rust manga-rs | 8.07 (8.01-8.23) | 0.11 | 0.58 | 0.42 | - | - | 0.27 | 0.004* | 1.38 | 2081 |
| speed-up (Python / Rust) | 1.10x | 1.00x | 1.02x | 1.13x | - | - | 0.98x | ~5x | 1.06x | 1.04x |

Per-stage columns are **seconds per page** (sum over 3 pages / 3; the first page also pays
CUDA warm-up inside `translate` and `mask_model`, hence the larger medians vs the warm
`MT_VERBOSE` numbers below). `page total s` = sum of the stage timings; `process wall`
includes interpreter start-up, model loading and CUDA warm-up (~6.2 s Python / ~5.5 s Rust).

\* Rust timings are rounded to 0.01 s in the JSON (same as Python); real typesetting cost from
`MT_VERBOSE=1`:

```
[page01-sailormoon] raw timings: detect=0.1082 ocr=0.4800 translate=0.7407 mask_model=2.0597 sfx=1.0798 inpaint=0.2464 typeset=0.0044
[page02-toradora]   raw timings: detect=0.1311 ocr=0.6191 translate=0.2558 mask_model=2.1156 sfx=0.9668 inpaint=0.2196 typeset=0.0032
[page03-kon4koma]   raw timings: detect=0.1307 ocr=0.5862 translate=0.2275 mask_model=2.1354 sfx=0.5133 inpaint=0.1749 typeset=0.0013
models loaded in 4.68s
```

## Reading the numbers

* **~90 % of the wall time is ONNX Runtime inference** on identical graphs, identical weights
  and the same GPU. That part is a wash by construction: Rust cannot beat the runtime that
  both implementations use. The honest headline is therefore ~5-10 % end-to-end, not 5x.
* Where Rust wins:
  * **lettering**: 0.02-0.08 s/page (Pillow draw + FreeType) -> **1-4 ms/page** (ab_glyph).
  * **translation glue**: ~0.04-0.06 s/page (HF tokenizer / detokenisation; `tokenizers` crate
    in Rust vs pure-Python sentencepiece + jaconv post-processing).
  * **start-up / model loading**: ~0.7 s of the 6.2 s (4.68 s for all 7 ONNX sessions).
  * **peak working set** of the whole process tree: ~5 % lower (3.48 GB vs 3.65 GB full,
    2.08 vs 2.16 GB fast) and a single process instead of the venv launcher + interpreter.
  * no Python stack at deployment: one static exe + the ORT/CUDA DLLs.
* Where Rust is *not* faster: anything that is a CUDA kernel (mask model, Fume, LaMa, plus
  the CPU-bound RF-DETR detectors and manga-ocr) - identical numbers within run-to-run noise.

## Parity (Rust vs Python reference)

Verified by comparing the JSON each CLI writes (`blocks[]`: kind, union, bubble, text,
ocr_conf, translation, fit) and the PNG artifacts, on all 3 reference pages:

| stage | parity |
|---|---|
| JPEG decode | bit-identical pixels (0 differing bytes) |
| Pillow resampler (bilinear 640/704, bicubic 224) | **bit-identical** (`image_util::pil_resize`: 22-bit fixed-point coefficients, int32 accumulation, 8-bit intermediate, Pillow pass-order rule) |
| detector (RT-DETR-v2) | identical boxes / labels / scores -> identical blocks & reading order |
| blocks / reading order | identical |
| manga-ocr | identical text + confidence on every block |
| Fume translator | identical English for all blocks |
| Koharu glyph mask | identical on page01; page02/03 differ only in a 1-px rim (OpenCV's fixed-point bilinear vs exact float in the logit upsample) - 0 interior pixels differ |
| SFX detect (Moji) + filter | identical SFX blocks, OCR text and lexicon/LLM translations |
| LaMa inpaint | page01: max diff 1/255; page02/03 differ only where the 1-px mask rim differs |
| typesetting fit | identical `font_size`, `lines`, `stroke`, `vertical`, `fill`, `stroke_fill` on every block (hinted integer advances + whole-pixel ink bbox like Pillow) |
| glyph rasterisation | same layout & colours; anti-aliasing differs slightly (ab_glyph coverage vs FreeType) |

Side-by-side previews: `previews/parity-page0{1,2,3}-py-vs-rs.jpg` (left Python, right Rust).
