# Pipeline architecture & quality notes

Implementation: native Rust (`sumi`; see `README.md`). Everything local, ONNX, CUDA-accelerated
(RTX 5070 Ti Laptop): `--device auto` (default) puts the stages that gain on GPU on GPU (inpaint,
translate, glyph-mask layout) and keeps latency-bound ones on CPU (detect, OCR, Moji, Baberu).
This pipeline started as a Python prototype; it was ported to Rust and the prototype removed
after the Rust output was verified to match it exactly on the three reference pages (see
`docs/BENCH.md`).

v1 adds: **glyph-level inpaint masks** (Koharu Layout HighRes) so removing text no longer
destroys artwork behind free text, and **SFX / onomatopoeia lettering** (Moji detector +
Baberu OCR + lexicon/LLM translation + Bangers display lettering, in place).

## Run

```bash
sumi download-models                      # fetch the free ONNX stack into models/
sumi samples/page01-sailormoon.jpg -o outputs
# multiple pages (models load once):
sumi samples/*.jpg -o outputs
# swap translator to any OpenAI-compatible endpoint (edit [translate] in sumi.toml first):
sumi samples/page01-sailormoon.jpg -o outputs --backend openai
# device: --device auto (default; CUDA for inpaint+translate+layout when available) | cuda | cpu
sumi samples/*.jpg -o outputs --device cuda
```

More flags: `--config FILE`, `--verbose` (`-v`), `--no-sfx` (disable SFX stage), `--sfx-conf 0.25` (Moji SFX threshold),
`--no-layout-mask` (fall back to rectangle inpaint masks), `--min-ocr-conf 0.5`.

Outputs (per page, in `outputs/`):
- `<stem>-translated.png` — final translated page
- `<stem>-01-detect.png`, `-02-mask.png`, `-03-clean.png` — debug stages
- `<stem>.json` — blocks (kind bubble/free/sfx, boxes, OCR text + ocr_conf, translation, fit) + timings
- `docs/previews/*.jpg` — small preview images from earlier iterations

## Model stack (all free, ONNX, ~1.2 GB total; `sumi download-models` fetches into `models/`)

| Stage | Model | Size | Notes |
|---|---|---|---|
| detect | ogkalu/comic-text-and-bubble-detector `detector-v4-s_int8.onnx` | 11 MB | RT-DETR-v2, 640x640; classes 0 bubble, 1 text_bubble, 2 text_free |
| OCR | ogkalu/manga-ocr-onnx int8 encoder+decoder | 117 MB | dialogue OCR; accepts a whole bubble crop (multi-line, vertical) |
| translate | fumetodev/fumetotranslate-manga-ja-translator int8 | 448 MB | JP->EN, page-context encoder-decoder, beam 4 |
| inpaint | ogkalu/lama-manga-onnx-dynamic | 206 MB | LaMa fine-tuned for anime/manga, dynamic H/W |
| layout mask | erdeneetemp/koharu-layout-highres-onnx | 175 MB | RF-DETR Seg 2XL @1920: per-pixel text/onomatopoeia/bubble/panel masks (glyph-level inpaint mask) |
| SFX detect | adambarbato/moji-detect-rfdetr | 116 MB | RF-DETR-Large 5-class: bubble/box/diegetic/free/**sfx** (704x704 input) |
| SFX OCR | genshiai-daichi/baberu-ocr (int4 vision + int8 decoders) | 117 MB | 115M char-level OCR trained on 37k human-labelled SFX; ja/zh/en; SFX exact 74% vs manga-ocr 36% |

Swappable translator: `src/translate.rs` (`OpenAICompat`, any OpenAI-compatible
`/chat/completions`; prompt asks for a same-length JSON array of English translations).

## Pipeline (`src/pipeline.rs`)

```
img -> Detector.detect -> build_blocks (text boxes grouped by bubble / proximity)
    -> reading_order (top->bottom, right->left, rows by y centre)
    -> MangaOCR batch (+ per-crop confidence) -> skip non-Japanese / low-conf -> Fume/OpenAI translate_page
    -> KoharuLayout.predict: glyph masks (text|ono) + classes
    -> SFX: MojiDetector(`sfx` boxes; drop if Koharu says text or bubble) -> BaberuOCR -> lexicon or LLM -> blocks(kind=sfx)
    -> mask = glyph pixels inside each translated block (+3px dilation), rect fallback -> LaMa inpaint
    -> typeset dialogue blocks (src/typeset.rs, yields to SFX boxes) + SFX blocks (src/sfx.rs::typeset_sfx: Bangers, 1-2 lines, rotated if vertical, ink+outline) -> PNG
```

### Detail-preserving text removal
Filled-rectangle masks erased artwork behind free text (flower petals, hair, screentone).
Koharu's `text|onomatopoeia` pixel masks are now the inpaint mask (restricted to each translated
block's padded rect; fallback to rect if a block has <8 mask pixels; dilate 3 px). The flower
behind page1 block #4 and the cat pattern behind page2 スクラップ survive.

### SFX lettering (the moat)
1. **Detect** — Moji `sfx` class (0.25 threshold); drop boxes that Koharu labels text/bubble
   (handles dialogue / げ。 in bubbles) while keeping corner SFX like ひそ inside a bubble's bbox.
2. **OCR** — Baberu OCR (trained on Manga109 SFX); manga-ocr reads スクラップ → そういえば.
3. **Translate** — local: curated lexicon in `src/sfx.rs` (hiragana folded, trailing っ/ー/ん
   trimmed, doubled forms like ピシューンヒシューン → WHOOSH WHOOSH, rendaku); `--backend openai`
   uses `OpenAICompat::translate_sfx` (LLM prompt), lexicon as fallback.
   Unknown/unreadable SFX are left untouched (never guessed).
4. **Letter** — `sfx::typeset_sfx`: Bangers (OFL in assets/fonts), single or 2-line balanced layout
   (bigger font wins), vertical boxes rotated 90° clockwise, black+white outline or inverse
   from cleaned background, placed in the original SFX box; dialogue boxes shrink to avoid SFX.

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

## Measured on RTX 5070 Ti Laptop (CUDA 13.5 + cuDNN 9.29, ONNX Runtime GPU 1.32.0)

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

### Runtime DLLs (GPU)
`runtime/` (gitignored) holds the DLLs that are not part of Windows:
- `runtime/ort/onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `onnxruntime_providers_cuda.dll`
  (ONNX Runtime GPU 1.32; loaded dynamically through `ort`'s `load-dynamic` feature)
- `runtime/nvidia/cudnn/bin/*.dll` (cuDNN 9) and `runtime/nvidia/cu13/bin/x86_64/*.dll` (cuBLAS, NVRTC)
- the CUDA Toolkit (`cudart` etc.) is found via `CUDA_PATH` or `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA`.

Config (`sumi.toml`, see `sumi.toml.example` and README): `[paths]` root / ort_dylib / cudnn_bin /
hf_token, `[runtime]` device / gpu_mem_mb / verbose, `[translate]` backend / base_url / api_key /
model. CLI flags (`--config`, `--device`, `--backend`, `--verbose`) override the file.
`CUDA_PATH` (NVIDIA's standard variable) locates the CUDA Toolkit; the standard `HF_TOKEN`
variable is the fallback when `[paths].hf_token` is unset.

### With glyph masks + SFX (v1, auto device, 3 pages in one process)

| page | total | detect | ocr | translate | mask_model | sfx | inpaint | typeset |
|---|---|---|---|---|---|---|---|---|
| page01-sailormoon | 4.4 s | 0.10 | 0.43 | 0.76* | 1.79 | 0.98 | 0.23 | 0.11 |
| page02-toradora | 3.8 s | 0.11 | 0.57 | 0.32 | 1.64 | 0.82 | 0.21 | 0.09 |
| page03-kon4koma | 3.3 s | 0.09 | 0.52 | 0.27 | 1.63 | 0.53 | 0.17 | 0.02 |

(*page01 translate includes CUDA warmup. Verified: 6 SFX translated — p1 `WHOOSH WHOOSH`, `WHOOSH`,
`PFFT`; p2 `SIGH...`, `PSST` ×2; p3 none detected. Rendered outputs: `docs/previews/*.out.jpg`.)
- Koharu mask model is the new cost: **1.6–1.8 s on CUDA vs 16.5 s on CPU** (10×; hence GPU).
- SFX stage: Moji 0.36 s (CPU) + Baberu OCR ~0.4 s (CPU; CUDA slower 1.5 s) per page.
- Without these stages auto page time is still 1.0–1.7 s (`--no-sfx --no-layout-mask`).
- VRAM with all sessions loaded: ~1.9 GB (Koharu fp32 1920 is the big one); still fine on 12 GB.

## What works (vs baselines)
- Bubble text: detection + OCR + clean erase + readable lettering, no hyphen splits — on par with
  NekoTranslate's lettering, better than PanelToon's broken words.
- Free-floating text outside bubbles IS detected and translated (both baselines left most of it
  in Japanese on page 1/2).
- Clean plate preserves artwork behind free text (glyph masks), no residual rectangles.
- **SFX lettered in place** (WHOOSH / SIGH... / PSST / PFFT) — neither PanelToon nor NekoTranslate
  touches painted SFX at all.
- Fully local, ~1.17 GB models, ~3–4 s/page on RTX 5070 Ti (auto), ~1–2 s/page with SFX/mask off.

## Known gaps / next iterations
1. **Stylised / decorated SFX OCR** — big display lettering (page2 スクラップ) is still misread by
   Baberu (`どうして` → "Come to think of it—" instead of SCRAP); まつこ / 不透析 pills also garble.
   Koharu's ono/text masks are right there to build word-level or template OCR later.
2. **Koharu decorations-as-ono** — page1's small flower+ぷ: Koharu calls the flower onomatopoeia,
   so the flower is erased and PFFT lettered over it while the tiny ぷ kana stays. Rare; needs a
   sanity check (e.g. reject ono masks whose components look like large blobs).
3. **Color-only / white-on-dark SFX** — mask + ink polarity mostly assume dark glyphs on light
   (mean-based ink pick flips for dark boxes).
4. **Text overflow / overlapping** — widened boxes still touch oval bubble borders on some
   bubbles; small-oval + long translations overflow; need shape-aware fitting (distance
   transform inside bubble) or slightly condensed font/letter-spacing option.
5. **OCR accuracy at 423x640** — low-res inputs (e.g. 次の数学 vs 次の数字, もう阿寒湖 vs もうあかんわ).
   Higher-res scans will help a lot; consider upscale pass before OCR.
6. **Translation quality** — Fume is decent but literal/long vs LLM. Use `--backend openai` or
   instruct shorter lettering-friendly English. Also glossary / cross-page context (Fume single-page).
7. **Residual tiny text** — せって, SERIE, 第90話, page-number bits not detected at all.
8. Vertical target text (for CJK targets) not implemented — JP/CN/KR -> EN only so far.
9. CN/KR OCR models (PPOCRv5 / Pororo ONNX) not wired yet; only JP manga-ocr is implemented.
10. **Rust rewrite** — done: native `sumi`, JSON output identical to the Python reference
    on the 3 reference pages (`docs/BENCH.md`).

## Files
```
Cargo.toml / src (package `manga-translate`, library & binary `sumi`):
  runtime.rs      ONNX Runtime loading (runtime/ DLLs), device policy, session factory
  image_util.rs   RgbImage, Pillow-exact resampler, luma, crop/save helpers
  detect.rs       RT-DETR-v2 bubble/text detector
  detect_moji.rs  Moji RF-DETR 5-class detector (sfx class)
  layout_mask.rs  Koharu Layout HighRes: glyph masks text|ono/bubble/panel
  ocr.rs          manga-ocr (batched int8 encoder/decoder)
  ocr_baberu.rs   Baberu OCR (SFX/handwriting, ja/zh/en)
  fume.rs, spm.rs local Fume translator + SentencePiece decoder
  translate.rs    translator facade + OpenAI-compatible client (dialogue + SFX prompts)
  http.rs         shared HTTPS agent (platform native TLS)
  inpaint.rs      LaMa inpainter
  mask.rs         glyph-level mask build (padded-rect fallback, dilation)
  blocks.rs       block building, reading order, has_japanese
  sfx.rs          SFX lexicon, lookup/normalise, typeset_sfx (Bangers display lettering)
  typeset.rs      fit_text / typeset_block / ink picker / rasteriser
  pipeline.rs     Pipeline (models + fonts loaded once) and process_page
  models.rs       `download-models`: Hugging Face fetcher
  main.rs         CLI
examples/         stage probes + bench_pages (self-contained benchmark)
assets/fonts/     Anime Ace (dialogue), Bangers (SFX)
docs/             architecture notes, benchmark/parity report, cloud baseline research, previews
samples/          the three reference pages
```
