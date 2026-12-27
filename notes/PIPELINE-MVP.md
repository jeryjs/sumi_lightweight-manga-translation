# Custom fast pipeline — MVP (v0)

Location: `Y:/All-Projects/.playground/manga-translate-lab/`
Everything local, ONNX. CPU-first with CUDA acceleration (RTX 5070 Ti Laptop via
`onnxruntime-gpu`): `--device auto` (default) puts the stages that gain on GPU on GPU
(inpaint, translate) and keeps latency-bound ones on CPU. Python venv: `.venv/` (uv, Python 3.13).

## Run

```bash
cd Y:/All-Projects/.playground/manga-translate-lab
.venv/Scripts/python -m pipeline.cli inputs/page01-sailormoon.jpg -o outputs
# multiple pages (models load once):
.venv/Scripts/python -m pipeline.cli inputs/*.jpg -o outputs
# swap translator to any OpenAI-compatible endpoint:
#   set MT_BASE_URL=https://.../v1  MT_API_KEY=...  MT_MODEL=...
.venv/Scripts/python -m pipeline.cli inputs/page01-sailormoon.jpg -o outputs --backend openai
# device: --device auto (default; CUDA for inpaint+translate when available) | cuda (force all) | cpu
.venv/Scripts/python -m pipeline.cli inputs/*.jpg -o outputs --device cuda
```

Outputs (per page, in `outputs/`):
- `<stem>-translated.png` — final translated page
- `<stem>-01-detect.png`, `-02-mask.png`, `-03-clean.png` — debug stages
- `<stem>.json` — blocks (kind, boxes, OCR text, translation, fit info) + timings
- `previews/*.jpg` — small JPEG previews (created with `python -m pipeline.preview`)

## Model stack (all free, ONNX, ~760 MB total, first run downloads to `models/`)

| Stage | Model | Size | Notes |
|---|---|---|---|
| detect | ogkalu/comic-text-and-bubble-detector `detector-v4-s_int8.onnx` | 11 MB | RT-DETR-v2, 640x640; classes 0 bubble, 1 text_bubble, 2 text_free |
| OCR | ogkalu/manga-ocr-onnx int8 encoder+decoder | 117 MB | manga-ocr; accepts a whole bubble crop (multi-line, vertical) |
| translate | fumetodev/fumetotranslate-manga-ja-translator int8 | 448 MB | JP->EN, page-context encoder-decoder, beam 4; 1.2–2.4 s/page |
| inpaint | ogkalu/lama-manga-onnx-dynamic | 206 MB | LaMa fine-tuned for anime/manga, dynamic H/W |

Swappable translator: `pipeline/translate.py::OpenAICompatTranslator` (any OpenAI-compatible
`/chat/completions`; prompt asks for a same-length JSON array of English translations).

## Pipeline (pipeline/pipeline.py)

```
img -> Detector.detect -> build_blocks (text boxes grouped by bubble / proximity)
    -> reading_order (top->bottom, right->left, rows by y centre)
    -> MangaOCR batch -> skip non-Japanese -> Fume/OpenAI translate_page(all lines, page context)
    -> mask = text boxes padded 6% + dilate -> LaMa inpaint (clean plate)
    -> typeset each block (pipeline/typeset.py) -> final PNG
```

### Typesetting engine (our differentiator)
- Word-level greedy wrap — **never splits words** (PanelToon hyphenated `CHARA- / CTER`).
- Binary search largest font size that fits box (min 5, max 140).
- Width reflow for tall narrow vertical bubbles: widen to ratio 0.68*height, symmetric about
  bubble centre, **skipping widening if the wider rect would collide with a neighbour block**.
- Font size capped at ~1.1x original glyph size (median short side of constituent text boxes) so
  short Japanese lines don't become billboard-size English.
- Ink colour from cleaned background mean/std: clean light -> black; busy light -> black + white
  stroke; dark -> white + black stroke.
- Font: `assets/fonts/anime_ace.ttf` (classic manga lettering font).

## Measured on RTX 5070 Ti Laptop (CUDA 13.5 + cuDNN 9.29, onnxruntime-gpu 1.32.0)

Same 3 pages (423–451 px wide), models loaded once, per-page stage timings:

| page | cpu total | auto total | detect (cpu) | ocr (cpu, 8 thr) | translate cpu→gpu | inpaint cpu→gpu |
|---|---|---|---|---|---|---|
| page01-sailormoon | 3.0 s | **1.7 s** | 0.11 | 0.45 | 0.56 → 0.25 | 1.84 → 0.36 |
| page02-toradora | 3.3 s | **1.2 s** | 0.10 | 0.55 | 0.69 → 0.25 | 1.88 → 0.21 |
| page03-kon4koma | 3.3 s | **1.0 s** | 0.10 | 0.52 | 0.70 → 0.21 | 1.90 → 0.17 |

- **auto ≈ 2.6–3.2× faster per page** than CPU-only; wall time for 3 pages incl. model load: 13 s → 8 s.
- GPU wins: **LaMa inpaint ~8–9×** (1.9 s → 0.2 s), **Fume translate ~2.5×** (0.7 s → 0.25 s).
- No GPU gain (by design `auto` keeps them on CPU): detector (0.1 s; CUDA same speed and float
  rounding flips borderline boxes), manga-ocr (int8 graphs, decode loop latency-bound; 8 CPU
  threads beat CUDA: 0.56 s vs ~0.9 s).
- VRAM: ~1.3 GB after loading all models, ~2.4 GB peak (12 GB card; fine alongside a game).
- `--device cuda` forces all stages on CUDA (works; ~4.5 s/3 pages vs 3.9 s for auto because
  detector/OCR don't gain); `--device cpu` = CPU only.
- GPU float rounding changes a few beam-search wordings (6/35 lines differ subtly, both valid)
  and borderline detector boxes if forced CUDA; `auto` keeps detector/OCR deterministic.
- CPU-only baseline (threads=8) ≈ 3.0–3.3 s/page; earlier CPU numbers (6.8–14.9 s) were before
  OCR batching/decode fixes and with the laptop busy.

### Enabling GPU on a fresh machine
```bash
# CUDA 13.x runtime + cuDNN 9 must be visible; the venv-local wheels are enough:
uv pip install --python .venv "onnxruntime-gpu[cuda,cudnn]==1.32.0"
# ort_utils.setup_dll_dirs() adds site-packages/nvidia/*/bin and CUDA toolkit bin/x64 to the DLL path
.venv/Scripts/python -m pipeline.cli inputs/*.jpg -o outputs        # auto-detects CUDA
```
`MT_DEVICE=cpu|cuda` env overrides the flag; `MT_GPU_MEM_MB` caps the CUDA arena.

## What works (vs baselines)
- Bubble text: detection + OCR + clean erase + readable lettering, no hyphen splits — on par with
  NekoTranslate's lettering, better than PanelToon's broken words.
- Free-floating text outside bubbles IS detected and translated (both baselines left most of it
  in Japanese on page 1/2).
- Clean plate is solid (no text residue, screentone/art preserved by manga-LaMa).
- Fully local, ~760 MB models, ~1–2 s/page on RTX 5070 Ti (auto CUDA), ~3 s/page CPU-only.

## Known gaps / next iterations
1. **SFX lettering** — painted sound effects that the detector misses or OCR can't read are
   left as art. Need a dedicated SFX pass (detect stylised text, bigger font, rotation) — the
   pro-scanlation differentiator and the one thing no baseline does.
2. **Text overflow / overlapping** — widened boxes still touch oval bubble borders on some
   bubbles; small-oval + long translations overflow; need true shape-aware fitting (distance
   transform inside bubble) or slightly condensed font/letter-spacing option.
3. **OCR accuracy at 423x640** — many misreads on low-res inputs (e.g. 次の数学 vs 次の数字,
   もう阿寒湖 vs もうあかんわ). Higher-res scans will help a lot; consider upscale pass before OCR.
4. **Translation quality** — Fume is decent but literal/long vs LLM (Neko uses DeepSeek-V4.1
   Flash). Use `--backend openai` or instruct shorter lettering-friendly English. Also glossary /
   cross-page context (Fume is single-page).
5. **Residual text** — tiny handwritten bits (せって, SERIE, 第90話) are not detected at all
   (same for both baselines). A second detection pass at higher confidence / CLAHE preprocess.
6. Vertical target text (for CJK targets) not implemented — JP/CN/KR -> EN only so far.
7. CN/KR OCR models (PPOCRv5 / Pororo ONNX) are downloaded-on-demand but not wired yet; only
   JP manga-ocr is implemented.

## Files
```
pipeline/
  download_models.py   fetch HF models into models/
  ort_utils.py         ONNX Runtime session factory: CUDA EP + DLL setup + stage-aware device policy
  detect.py            RT-DETR-v2 ONNX wrapper (DetBox)
  ocr.py               MangaOCR ONNX wrapper (batch greedy decode, 150 token cap)
  translate.py         FumeTranslator (local, page mode) + OpenAICompatTranslator
  inpaint.py           LaMaInpainter
  typeset.py           fit_text / typeset_block / ink picker
  pipeline.py          build_blocks, reading_order, mask, process_page
  cli.py               CLI
  preview.py           small JPEG preview helper
```
