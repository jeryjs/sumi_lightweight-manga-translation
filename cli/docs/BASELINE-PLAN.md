# Manga-Translate Lab — Baseline Plan (cloud services first)

Goal: measure what the best cloud manga translators actually deliver on real pages,
so the custom fast pipeline can steal only what works. Acceptance test (user's words):
"upload an image -> it comes back fully translated", pro-scanlation quality,
JP/CN/KR -> EN incl. lettered SFX.

## Services in the baseline

| Service | Access | Cost/free | API? | Notes |
|---|---|---|---|---|
| PanelToon (Tinytiger Labs) | web, guest OK | 3 free pages/day, +5 w/ Google sign-in | unknown | ComicBench v1.1 #1 (95/110 auto, 93/110 visual). $0.0085-$0.05/pg packs |
| NekoTranslate | web + Chrome ext (OSS: NekoTranslate/nekotranslate-browser-extension) | guest: 20 credits/mo, watermark on free | no (ext is OSS) | self-built multilingual TrOCR for manga; free = auto LLM (DeepSeek-V4.1 Flash / GPT-5.6 Luna / Claude Sonnet 5.5) |
| Torii (toriitranslate.com) | web + full API v2 | free trial credits, then top-up | YES: /api/v2/upload, /api/v2/ocr, inpaint, typeset, colorize; BYOK incl. x-byok-local-url (OpenAI-compatible) | OCR endpoint returns orientation/font sizes/text+stroke colors = raw material for our typesetter. ComicBench #5, cheap but screentones -> grey noise |
| (optional) KitsuTL / ImagetoManga / Magavis | web/ext | free credits | no | fallbacks if time permits |

## Rubric (per page, 1-5 each) — mirrors ComicBench + user's pro-scanlation bar

1. Detection completeness: every line found, correct reading order (RTL/vertical)
2. OCR fidelity: correct source text incl. furigana handling
3. Translation: meaning + register + character voice; consistency across page
4. Cleanup quality: text fully removed, screentones/background preserved
5. Lettering: bubble fit, auto-fit, stroke/color match, vertical->horizontal reflow
6. SFX handling: painted onomatopoeia detected + lettered (the pro-scanlation gap)
7. Fidelity: art untouched (no hallucinated redraw, proportions stable)
8. Speed: wall-clock per page; cost: $/page
9. Workflow: batch/ZIP support, context chaining across pages, export formats

## Protocol

1. Pick 3-6 input pages: >=1 JP print page w/ painted SFX + furigana, 1 KR webtoon strip,
   1 CN manhua page; source = user's own pages and/or ComicBench public set (zero pirated).
2. Run each service on the same pages (guest/free tiers; Torii via API for repeatability).
3. Save outputs to docs/baseline/<service>/pageNN.png + per-page notes (rubric scores,
   timings, failure screenshots).
4. Write docs/BASELINE-REPORT.md: leaderboard + "what to steal" per service
   (e.g. Torii OCR metadata schema, PanelToon cleanup behavior, Neko TrOCR approach).
5. Then: design custom fast pipeline (local-first ONNX, swappable OpenAI-compatible
   translator, optional 5070Ti high-spec mode) incorporating the stolen ideas.

## Known facts from research (2026-12-27)

- ComicBench v1.1 (frozen 2026-12-16): same LLM across MIT/Koharu/BallonsTranslator ->
  scores 85/84/72 => pipeline (detection, bubble split, cleanup, lettering) decides quality.
- Painted-SFX house policy: 18/110 cases; Torii passes 4, Nano Banana 0 => SFX lettering is OUR moat.
- Screentone cleanup: fine-tuned manga LaMa beats PatchMatch / Flux-Klein / Nano Banana (BasicCAT 2026-05).
- Speed refs: webtoon-translator ~6 s/page (12-core M-series, persistent ONNX sessions);
  fumetotranslate 448MB int8 CPU-only JP->EN page-context translator (beats 1.8-2B LLM fine-tunes).
- Light local stack candidates: comic-translate (ONNX, RT-DETR bubbles, vertical routing + font engine modules),
  manga-translate (0.7GB models, CPU OK), MangaTranslator portable (CPU baseline).
- Nano Banana Pro: best page understanding, comic-style lettering when prompted, but whole-page
  redraw drift, 42/47 pages, small text garbage at 1K => assist-only, mask-constrained.