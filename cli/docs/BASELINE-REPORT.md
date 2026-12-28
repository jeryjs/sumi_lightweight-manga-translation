# Baseline Report — Cloud manga translators vs our 3 reference pages

Date: 2026-12-27. Lab: `Y:/All-Projects/.playground/manga-translate-lab/`
Inputs: `samples/page01-sailormoon.jpg`, `page02-toradora.jpg`, `page03-kon4koma.jpg`
(all 423x640 low-res JPEG scans, Japanese, incl. furigana, painted SFX / handwritten
text, free-floating vertical text outside bubbles, 4-koma page-3).

User constraint: ONLY free services testable without paying. Services tried:

| Service | Guest access | Result |
|---|---|---|
| **PanelToon** (paneltoon.com) | yes: 3 free pages/day, no sign-in | ✅ baseline captured (`docs/baseline/paneltoon/`) |
| **NekoTranslate** (nekotranslate.ai) | yes: 20 free credits/mo, no sign-in; free tier auto-LLM (DeepSeek-V4.1 Flash etc.) | ✅ baseline captured (`docs/baseline/neko/`) |
| Torii (toriitranslate.com) | upload requires sign-in ("Translate your own files" → /login) | ⏸ gated, skipped (API docs studied) |
| KitsuTL / Magavis / ImagetoManga | credits on signup | ⏸ skipped |

Artifacts:
- PanelToon: `docs/baseline/paneltoon/page01..03.jpg` (output size = input 423x640)
- NekoTranslate: `docs/baseline/neko/neko-3p.pdf` + `page01..03-neko.png` (rendered at 150 dpi:
  2644x4000 / 2782x4000 / 2819x4000 — i.e. upscaled version of the same 423x640 page)
- Side-by-side montages: `docs/baseline/compare/page01..03.jpg` (original | PanelToon | Neko)

---

## Scores (1–5) — rubric from BASELINE-PLAN.md

| Page | Service | Detect | OCR | Translate | Cleanup | Lettering | SFX lettered | Fidelity |
|---|---|---|---|---|---|---|---|---|
| p1 Sailor Moon | PanelToon | 3 | 4 | 4 | 4 | 3 | 1 | 5 |
| p1 Sailor Moon | NekoTranslate | 2 | 3 | 3 | 4 | 4 | 1 | 4 |
| p2 Toradora | PanelToon | 4 | 4 | 3 | 4 | 2 | 1 | 5 |
| p2 Toradora | NekoTranslate | 3 | 3 | 3 | 4 | 4 | 1 | 4 |
| p3 4-koma | PanelToon | 3 | 3 | 2 | 4 | 2 | 1 | 5 |
| p3 4-koma | NekoTranslate | 4 | 4 | 4 | 4 | 4 | 1 | 4 |

Overall: **NekoTranslate wins the lettering + coverage (esp. p3); PanelToon wins
art fidelity (no watermark, no upscale) and chapter/glossary plumbing.**
Both FAIL the user's pro-scanlation bar: neither letters painted SFX, both miss
free-floating vertical text, and PanelToon's typesetter hyphenates mid-word.

### Speed / cost measured

| Service | Observed | Notes |
|---|---|---|
| PanelToon | 3 pages via free queue, 1 page at a time; ~a few minutes wall-clock incl. our automation steps | docs: single pages ~5–10 s; paid batches ~2–3 s/page. Free = 3/day, no watermark. |
| NekoTranslate | **82.8 s for 3 pages (~28 s/page)** (console: "Task took 82.761 seconds to complete") | 1 credit/page at auto LLM (DeepSeek-V4.1 Flash); free tier adds bottom-right "nekotranslate.ai" watermark; runs needed 3 attempts while we built a capture method (credits now 5 left). |

---

## What actually went wrong (evidence)

### PanelToon
- **Mid-word hyphen breaks everywhere** (killer for pro look):
  p2 "YOURSEL-F?", "CO-MIN G HOME", "CHOC-OLA-TE", "COM-ING",
  p3 "ABSOL-UTELY!", "ALLOWE-D.", "I'M NOT ENOUGH?", p1 "EXC-USE ME" etc.
  → their auto-fit shrinks/wraps by splitting words instead of fitting font size/width.
- **p3 mistranslation from OCR**: "I'M TOTALLY LAKE AKAN—" (from もうあかんわ) — garbage line.
- **Untouched background/free text**: p1 long vertical line left of face still Japanese;
  p2 "スクラップ", "わかっていないんだから", "第90話", "はぁ", "SERIE"; p3 "まつこ", "ふたつ".
- **All uppercase** Comic font, decent look; bubbles cleanly erased; no art drift.
- Missed some bubbles/overlaps (p2 "WHO SAY?" weird wording).
- Good: "Clean plate" preview tab, glossary & context, CBZ/ZIP export, no watermark.

### NekoTranslate
- **Best lettering of the two**: no mid-word hyphen splits, natural wrap, bold comic
  caps, text centers well inside bubbles, p3 reads cleanly. This is the bar to beat.
- **Worse detection on free text / vertical**: p1 missed the whole free-floating
  vertical text + "へんなの" kana left in place; p2 left Japanese "げ", "はぁ",
  "せって", "わかってないんだから", "スクラップ", "第90話", "SERIE"; p3 left "くつろ" and "まつこ".
- Translation quality decent (p1 "SIGH... I DON'T REALLY WANNA BRING THIS TEST...",
  "MUST BE NICE, SAILOR V-CHAN AND ALL"); p1 last panel produced garbage line
  "THEW DEA CHARACTER" (OCR/detection issue).
- Free-plan watermark "nekotranslate.ai" bottom-right on every page (tiny).
- Output is a single 3-page PDF; page images upscaled to ~2644x4000 (no detail added;
  original 423x640 stays the ceiling).

### Both
- **Painted SFX / handwritten sound effects are NOT translated or lettered** — left as
  art (that's their "house policy", same as ComicBench finding: Torii 4/18, Nano Banana 0/18).
  → our stated moat: SFX detection + lettering like a pro scanlation group.
- Both handled bubble erase + white bubble redraw cleanly; neither touched the art.
- Both leave furigana/vertical columns in small kana untranslated or as residual Japanese.

---

## What to steal into our custom fast pipeline

1. **Neko's lettering rules**: never mid-word hyphenate; binary-search font size to fit
   box; word-level wrap; center; uppercase comic caps; consistent size per bubble; small
   stroke only if original had it. (Their p3 is our quality target for lettering.)
2. **PanelToon's "clean plate" concept** (expose inpainted intermediate for QC) and
   per-page status + glossary/context chaining + CBZ/ZIP/PDF export.
3. **Torii API field schema** as our own API spec (from docs):
   OCR returns orientation, font sizes, text+stroke colors → feed lettering;
   typeset options: `min_font_size`, `text_align`, `stroke_disabled`, `bubbles_only`,
   `source_langs_whitelist`, `glossary`, `context` chain string, `reasoning_effort`,
   BYOK incl. `x-byok-local-url` (OpenAI-compatible self-hosted).
4. **Both fail**: free-floating outside-bubble vertical text, painted SFX, residual kana.
   Our detection must be bubble-agnostic (full-page text + SFX detector), not bubbles-only.
5. Speed architecture: 1 persistent ONNX runtime, batch page pipeline, no per-page model
   load (webtoon-translator does ~6 s/page); our target: **<10 s/page local on 5070 Ti,
   CPU fallback viable**.

---

## Recommended input upscale for future tests

Our 3 references are 423x640 — very low-res. Many OCR/lettering failures above trace to
resolution. Baseline outputs cannot exceed 423x640 detail. Custom pipeline should test
both these 3 (worst-case) and higher-res pages (1500 px+ height) to separate OCR errors
from pipeline errors.

---

## Next

Design + build the custom fast pipeline in this repo folder (`manga-translate-lab/`):
- local-first ONNX detect + OCR + manga-LaMa cleanup
- own lettering engine (target: beat Neko's p3 text, fix PanelToon's hyphen bug)
- SFX lettering stage (differentiator)
- translator swappable: default local (fumetotranslate 448MB int8 JP→EN) OR any
  OpenAI-compatible endpoint (cloud or local LLM); 5070 Ti high-spec mode optional.
