# Custom fast pipeline — MVP (v0)

Location: `Y:/All-Projects/.playground/manga-translate-lab/`
Everything local, ONNX, CPU-first. Python venv: `.venv/` (uv, Python 3.13).

## Run

```bash
cd Y:/All-Projects/.playground/manga-translate-lab
.venv/Scripts/python -m pipeline.cli inputs/page01-sailormoon.jpg -o outputs
# multiple pages (models load once):
.venv/Scripts/python -m pipeline.cli inputs/*.jpg -o outputs
# swap translator to any OpenAI-compatible endpoint:
#   set MT_BASE_URL=https://.../v1  MT_API_KEY=...  MT_MODEL=...
.venv/Scripts/python -m pipeline.cli inputs/page01-sailormoon.jpg -o outputs --backend openai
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

## Measured (CPU, 423–451 px wide inputs, 8-core-ish laptop CPU busy with other apps)

| page | total | detect | ocr | translate | inpaint | typeset |
|---|---|---|---|---|---|---|
| page01-sailormoon | 14.9 s | 0.35 | 9.84 | 1.24 | 3.0 | 0.04 |
| page02-toradora | 8.7 s | 0.33 | 2.04 | 2.01 | 3.75 | 0.22 |
| page03-kon4koma | 6.8 s | 0.53 | 1.85 | 1.44 | 2.85 | 0.03 |

(First run includes model load/ORT graph optimisation; page01 OCR was slower because one long
free-text block ran to the 150-token cap.)

## What works (vs baselines)
- Bubble text: detection + OCR + clean erase + readable lettering, no hyphen splits — on par with
  NekoTranslate's lettering, better than PanelToon's broken words.
- Free-floating text outside bubbles IS detected and translated (both baselines left most of it
  in Japanese on page 1/2).
- Clean plate is solid (no text residue, screentone/art preserved by manga-LaMa).
- Fully local, ~760 MB models, seconds per page on CPU; 5070 Ti mode optional (needs
  onnxruntime-gpu; the GPU was busy with the game during this test).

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
  detect.py            RT-DETR-v2 ONNX wrapper (DetBox)
  ocr.py               MangaOCR ONNX wrapper (batch greedy decode, 150 token cap)
  translate.py         FumeTranslator (local, page mode) + OpenAICompatTranslator
  inpaint.py           LaMaInpainter
  typeset.py           fit_text / typeset_block / ink picker
  pipeline.py          build_blocks, reading_order, mask, process_page
  cli.py               CLI
  preview.py           small JPEG preview helper
```
