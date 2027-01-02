# Roadmap

| Phase | Content | Gate |
|---|---|---|
| P0 | Spikes in scratch: (a) Koharu crates headless on one page (CUDA, RTX 5070 Ti Laptop); (b) per-stage timings; (c) WebP 80 vs 90/95/lossless effect on detection/OCR; (d) server-fetch of an ExHentai image with phone headers/cookies | Koharu crates build standalone, or an alternative is chosen per stage |
| P1 | Protocol v1 spec + JSON schema + test vectors | Owner review |
| P2 | `engine/` + `server/` MVP: one-shot, then SSE; README rebrand + joke | Samples match CLI quality |
| P3 | Tachi `:translation` module + Sumi connection settings + test connection | Builds; settings persist |
| P4 | Reader one-shot translate + cache + show original | Downloaded + online chapters |
| P5 | Stream overlay | Live boxes → erase → text |
| P6 | Background queue, download/delete hooks, keep/delete original, translated-state chapter icon + menu actions (D11 revised), error dialog | Owner satisfied → PR |
| Later | On-device mode (LemonMTL/Yakuyomi as reference) | Only if remote proves itself |

## Status
- Done: Sumi branch `feat/sumi-engine` – CLI moved to `cli/` (workspace), tests + `sumi doctor` pass.
- Done: Tachi branch `feat/sumi` created off `master` (no changes yet).
- Done: P0d prior-art + protocol research (see RESEARCH.md). Done: P0b compression (RESEARCH.md; D9 amendment pending owner). Done: P0c Tachi recon. Done: P0a Koharu-as-library – gate passed (RESEARCH.md; option A/B/C pending owner, ENGINE.md). Running: P0b2 full-res compression.

## Status notes
- Done: P1c placement, P1f model A/B (RESEARCH.md). No subagents running. Pending owner: model tiers, protocol O1/O2.
- Protocol v1 draft written (PROTOCOL.md), awaiting owner review.
- Tachi feat/sumi: a9b9affdb6 moves the Discord note (done). P3a skeleton was stopped mid-way for a laptop restart;
  untracked translation/ folder left in the Tachi repo – review or delete before resuming P3a.

## Running (2026-12-28, after owner restart)
- Done: P3b Tachi /v1/info client + Test connection, verified on m52 against a LAN mock (feat/sumi f9d864fb6a; 23 tests).
  Removal task: placeholder Translate icon → final icon. Stale pref key pref_translation_button_mode is harmless.
  Lesson: never run :app:spotlessApply (reformats ~35 unrelated upstream files); run spotlessApply on :translation only.
- Done: P3c auto-translate filters (D22). P6 downloader hook must call `MangaLanguageHint.await(manga)` +
  `AutoTranslateFilter.shouldAutoTranslate(...)`.
- Running in parallel with R1: P1h protocol kit (schema, vectors, mock server), R3-pre zh OCR check, P1g2 context re-check.
- Done: R1 (engine no longer depends on cli; CLI byte-identical; corpus 0 failures at I3 timings).
- Owner priority (2026-12-28): reduce latency at every opportunity.
- Was running: R1 extract sumi-runtime / sumi-translate / sumi-image; engine stops depending on cli (D23).
- Done: I4 sumi-server (f018cfd, 720eae1, e9f5275): axum/tokio, protocol v1, webp-turbo (pure Rust, 2x faster than libwebp).
  Warm latency from POST: first event ~20 ms, early blocks ~345 ms, done ~840 ms. Mock 30/30; real server 20/5 fail/5 skip
  (blank-page fixtures + force timing).
- Done: E2 (aa269d3, 0d83496): context walk-back skips OCR'd empty pages (cap depth+32); server zh OCR default dir;
  mask-head upscale parallelised (byte-identical); CUDA EP error_on_failure + warnings (no more silent CPU labelled cuda).
  Protocol 34/34 mock+real. Corpus 1.18 s/page (R3 1.13, single run) – A/B HEAD vs a93f652 x3 before calling a regression.
- Done (partial): P7 (Tachi 2bbf7c7f22): queue tabs swipe + Library tab style; overlay under crop_borders via SSIV's own
  crop arithmetic (pinned to SSIV 72a0537151 - re-check on bump; falls back to hidden); latency: no re-encode of lossy
  q>=90 pages, per-page upload decision, cache write off the display path -> first page 2.9 s -> 1.27-1.42 s; prefetch
  at background priority + settings (pages ahead 0-10 default 3, next chapter default off). Open -> P7b.
- Done (partial): P7b (Tachi 3006e9c578): prefetch/stream dedupe (one job, one upload/download), SAF cache lookups off
  the main thread (p99 81 -> 48 ms webtoon), SSIV pin test, fixed bindError hook placement. 89 tests.
  Open -> P7c: full 13-check device pass; webtoon missed vsyncs (~2.7x) + multi-run jank stats; attach waits on owner.
  Note: kill processes with PowerShell Stop-Process (taskkill/pkill fail silently in git-bash).
- Done (partial): P7c (Tachi 77699fb10f): device pass 12/13 pass; fixed prefetch never running on fresh open, SSE/long-poll
  reconnect with backoff + resubmit after server restart (~14 s recovery), attach fallback when owner stalls/cancels,
  failure-ring tap no longer turns the page, queue row a11y actions. 91 tests.
  Open: webtoon jank not proven fixed (before/after overlap); a11y actions verified in code only (needs TalkBack);
  reconnect could recover faster (bound connect timeout). Device notes: screenrecord fails on M52 (err -38) -> screencap
  loops; start sumi-server with the sumi repo as working dir (else no onnxruntime + fresh token).
- Queued after P7: P8 = D30 (cache dir + size/clear, .translation source-level tree (no migration of old translations/: unshipped), browse long-press toggle).
- Queued after P8: P9 = D31 REVISED: neutral names only for pref keys, on-disk folders, notification channel ids, user-facing strings;
  code names may keep Sumi; no migration (unshipped).
- Running (side experiment, no implementation): X1 on-device Sumi feasibility for Android (Rust engine on-device).
- Done: S1 (5698d6f) server bind config - host/port from flags > env HOST/PORT > config file > default 0.0.0.0:5031.
- Done: X1 on-device feasibility (RESEARCH.md). Not a product path yet: layout model OOMs on phone. Next if pursued:
  (0) Android-portable deps (rustls or gate HTTP out of the engine), (1) benchmark a phone-sized layout model on M52,
  (2) only then crates/sumi-android loopback server + wire hayai-inpaint-nano.
- Done: L1 mobile refs (RESEARCH.md). Running: X2 layout tier benchmark, HF-SCOUT fresh models.
- Planned (after model selection lands and works end to end): B1 sumi bench.
  - Command: `sumi bench [--suite <name>] [--models <set>] [--json] [--judge <openai-compatible endpoint>]`.
    Runs every page of a suite through the engine with the chosen model set; records per-stage time, peak RAM/VRAM,
    failures, and saves outputs + debug layers for review.
  - Scores, cheapest first: (1) objective vs ground truth where it exists (block recall/IoU, OCR CER, mask IoU, residue
    in erased areas, lettering overflow/micro-text from P1c); (2) LLM-as-judge: a vision model scores each output page
    against the original on a fixed rubric (text fully erased, art preserved, translation correct and natural, lettering
    fits/readable, SFX handled, reading order), with position-swapped pairwise A/B between model sets to cancel judge bias
    (P1g showed strong first-position bias). Judge is optional, pluggable (local Qwen on the owner's PC by default).
  - Agent mode: --json output so an agent can run bench, read scores, and compare runs.
  - Corpus (the hard part, B1a): curated suite with one tag set per page covering every edge case:
    colour pages, screentone, SFX over art, painted/rotated/huge SFX, unusual bubble shapes (thought clouds, jagged,
    multi-lobe/joined), irregular text shapes (curved, diagonal, stacked), multi-column bubbles, free text over art,
    tiny furigana/ruby, handwriting, dense pages, webtoon strips, double spreads, low-res/JPEG-damaged scans,
    and ja/zh/ko (+ en->es/pt/fr/ru later). Target ~60-100 pages, each tagged, so scores can be sliced per edge case.
    Selection: owner's local Qwen 4 (cheap) pre-screens candidate pages from the owner's library and tags them; a
    stronger model or the owner confirms the final set. Pages stay out of git (manifest of hashes + tags in repo,
    images in a local data dir).
  - Comparison sheets (owner, primary human-review output): per page, one column per model/variant on the same page,
    labelled, with the stage output overlaid in a distinct colour per column: detection boxes, text/glyph masks, erased
    plate, final lettered page; plus a zoomed row of the page's tagged edge-case regions. One sheet per stage per page,
    and an index (HTML or contact sheet) grouped by edge-case tag. The same sheets are what the LLM judge looks at.
    Detection grid (owner sample 2): when comparing many models, a wrapping grid (e.g. 3 per row) of the same page, one
    labelled cell per model, boxes coloured by class (bubble / text / free text / SFX / panel) with a fixed colour legend
    shared by every sheet, so misses, merges, splits and false positives stand out across models at a glance.
    Philosophy: real-use, hand-curated, gritty benchmark - not one-shot leaderboard numbers.
  - Gate use: every model/engine change reports bench deltas per tag before it is accepted.
- Planned (low priority): C1 custom translation instructions - ONE global free-text field in the connector settings
  (e.g. "keep -chan/-san honorifics"), sent as an optional protocol field and applied only by translation models that
  accept instructions; /v1/info advertises support so the field is hidden otherwise. No per-series/per-manga settings.
  Other model-specific options are added the same way: global, connector settings only, shown only when supported.
- Done: E4 D33 tiers (sumi b9d960d, 0a82580, 6b6f438). Follow-ups:
  (1) Android-portable engine (rustls or gate ureq/HTTP out of the engine) -> real M52 tier run;
  (2) tier-aware inpaint (Liiesl int8 / hayai-inpaint-nano) so lite/phone fit 4 GB;
  (3) validate auto-pick floors on a 4-8 GB GPU and the X Elite; (4) fresh-run check of scripts/export-tier.py;
  (5) visual inpaint-residue audit per tier (B1 sheets).
- Done: P9 (Tachi 3e47a625c0): neutral persisted/user-visible names - 70 string keys sumi_* -> translation_*, channel id
  translation_channel, work name TranslationWorker, 3 user-facing texts; pref keys + folders were already neutral.
- Done: P9b (Tachi adbd7b786b): D36 - layer code renamed to Translation* (5 files, ~100 identifiers, logcat tags);
  Sumi* kept only for backend client/protocol/job/SSE models + // Sumi --> markers.
- Done: E5 (88b09d6, b62e4d3): tier rename, Android-buildable engine/server (rustls), nano inpaint on low tiers, sumi serve
  only. Open: M52 run of mobile-8g/lite-4g (phone was offline; h1032 detector likely misses 15 s there); crates/sumi-android
  shim; check gpu-8g +6% (848 vs 802 ms); lite-4g on the real Latitude.
- Done: WSA tier run (lite-4g passes; mobile-8g fails on 6 GB). Queued E6 (next claude-auto, after P8): make mobile-8g
  fit <=4 GB RSS and <=15 s on dense pages - try: no head chunking on CPU (X2: chunking raises CPU RAM), charspot-small
  per D20, release/reuse sessions between stages, fp16/int8 h1032, or ogkalu+LGLayout detection with the h1032 mask head
  only on boxes; raise the mobile-8g auto floor to measured RSS + margin. Verify on WSA, then M52 when back.
- Done: P8 (Tachi 4281f0e049): online translations in cacheDir/translations (size pref + Clear), downloaded in
  downloads/<Source>.translation/<Manga>/<Chapter> (id fallback, rename/delete hooks), browse long-press Add/Remove
  auto-translate. 99 tests. DownloadCache ignoring .translation dirs verified by code reading only; no device run yet.
- Done: E6 (4a851d7, e7d4425): low-mem CPU sessions on mobile-8g/lite-4g, full head on mobile-8g, floor 3200 MiB.
  M52: mobile-8g 31-34 s/page @ 2.8 GB (target missed; h1032 main = 19-22 s), lite-4g 11.1 s @ 1.37 GB, h792 20.7 s @ 1.9 GB
  (recall 0.901). int8 main graph breaks detection. Running: H1 hybrid detector research.
- Done: export-tier fix (scripts work on torch 2.16 with pinned requirements-export.txt; report .references/reports/export-fix.md).
- Queued after H1: M1 = D37 model catalogue + per-stage selection UI in the CLI (preset filter, manual mode, resource
  estimate, download on confirm, OpenAI-compatible translator choice, refresh from latest release).
- Done: H1 hybrid research: no hybrid hits target with recall; best path h792 + faster layout preprocess (owner decision).
- Done: P8 device check on M52 (.references/reports/p8-device.md): online cache cap + clear, .translation tree, no phantom
  source, rename/delete sync, browse toggle + one-time note all pass. Bug -> P8b: deleting the last downloaded chapter
  cascades to deleteManga and wipes all translations of that manga (incl. translation-only chapters).
- Done: P8b: deleting chapters removes only their translations; the empty-manga cascade keeps translation-only chapters;
  explicit manga delete removes all (report .references/reports/p8b.md). Rebase note: keep deleteTranslations = false
  on the empty-folder step in DownloadManager.deleteChapters.
- Running: E7 fix the ~5.3 s/page pure-Rust layout preprocess (all tiers), re-measure h1032 vs h792 on the M52 with visual
  checks; owner suspects h792 pages were not translated - verify before any mobile-8g decision.
- Done: E7 (5113b04) preprocess fix; mobile-8g h1032 vs h792 decision pending owner. Open: penalise extra blocks in
  quality metrics (over-erase invisible to recall); empty translator output on some blocks (e.g. vertical title).
- Running: E8 switch mobile-8g to h792 (D38): reproducible export, spec + hash, auto-pick floor from measured peak,
  M52 + visual re-check.
- Done: T1 (empty translations = filters/detection, not translator). Queued T2 (after E8): OpenAI-compatible backend
  hardening - structured output (json_schema), tolerant parser + one retry, per-page failure never aborts other blocks,
  fix native-tls root-cert failure; optional SFX lexicon entries (えー etc.) and SFX routing to the LLM when configured.
- Done: E8 (56db4df) mobile-8g on h792 (M52 16.4 s p50, 1.9 GB; visual check matches E7). Open: host layout-h792
  (and h1032 alternate) in the M1 catalogue; /v1/info models.detect not checked live; still above 15 s when throttled.
- Running: M1 model catalogue + per-stage selection (D37).
- Running in parallel with M1: T2 OpenAI-compatible hardening + D39 page-language majority rule.
- Done: M1 model catalogue + selection. Open: host layout-h792/h1272/h1032 (no download URL yet); re-time gpu-8g/gpu-4g
  on an idle GPU (M1 timings contended); first release carrying model-catalog.toml; lite-4g re-letters the cover logo;
  cpu-16g page02 one erased bubble without lettering.
- Done: T2 (ca4bd1b, 0f2ca5f): OpenAI-compatible backend uses structured output (json_schema -> json_object -> plain),
  tolerant parser + one retry, a bad reply never aborts a page, native-tls uses the OS root store; D39 page language
  (auto default, majority script, ja > zh > ko tie-break, target-language blocks skipped); SFX lexicon えー -> EHH.
  Gemini over HTTPS: 0 page aborts on 30 pages; gpu-8g corpus 1 changed block (checked visually).
- Running: U0 TUI audit + design (Requests/Logs/Status tabs, zero stdout leaks, mouse-first review, translator picker
  redesign) -> owner approves plan -> U1.. implementation. H2 Hugging Face draft for h792/h1032/h1272 (owner submits).
- Approved (D40), in order: U1 logging -> U2 shell -> U3 Logs tab + U4 Requests (TUI-started API only) and S2 themed
  pm2-friendly `sumi serve` console (parallel) -> U5 Status -> U6 Translator overlay -> U7 mouse polish + visual pass.
  Done: U1 (01cab88, 3f5ea95, bf065cf), U2 (7e215b3), U3 (3665c35, 1cf370a), U4 (e7a5a91), U5 (2e5e93a), S2 (6f892a6), S3 (58526fe, 3bd6010), U6 (bd828d4, bab9837), U7 (b1f349a), U7b (a2c2cb3, 1a36d39), S4 (412967d). D40 done. Done: T3 (sumi 831cb87, Tachi 627939ec89 not pushed), W1 sweep (90dc9f4..8df63f0). Done: P10 Tachi connector cleanup (Tachi 9d4ede4cc1..297416010f, sumi 0aa8ae0); follow-up open: card tier vs manual preset, partial-mark visibility check. Open from P10: refused wording and one-shot partial unseen on device; log depth in serve request line; protocol test depth>max -> 400; lettering shrinks on long llama-swap lines.
- Done: H2 layout re-exports hosted at huggingface.co/jeryjs/koharu-layout-highres-sumi-onnx; catalogue urls added.
  Follow-up: re-host h1032/h1272 from the pinned toolchain to drop the LEGACY_MAIN exception in export-tier.py.
- Order (owner, 2026-12-31): U6 fix -> U7 mouse polish -> cleanup sweep of the small items (engine, TUI/serve, Tachi).
  Deferred until after the sweep: docs consolidation, release, git/PRs, branding.
- Planned: C2 vision context for endpoint translators (owner, 2026-12-31; idea from koharu-rs/koharu#508, closed
  there without an implementation). Model-specific feature like C1: one global toggle, shown only when supported.
  - Research first (current models and providers only, no stale assumptions): how other apps detect image input per
    provider/model - provider model-list metadata (input modalities / capability fields), OpenRouter's
    architecture.input_modalities, LiteLLM's model map, Ollama/LM Studio model info, plus a tiny probe image via Test
    as the fallback. Then one small capability layer in sumi-translate: vision yes/no + reasoning control per provider.
  - Reasoning control: current models reason by default. Per provider, reliably disable or set the lowest effort
    (reasoning_effort / thinking budget 0 / provider-specific flags); detect what the endpoint accepts like the
    structured-output step-down; Test shows the effective mode.
  - Images: the current page plus its context pages (same context depth setting, silently clamped to 3), downscaled
    to 720 px long side, sharp (proper resampling + light sharpen) at the smallest file size without visible loss
    (pick WebP/JPEG quality by measurement).
  - Gate before shipping as an option: A/B on the bench corpus, text-only vs page image vs page + context images,
    same model, reasoning off. Score accuracy (speaker, gender, tone, names, OCR-error recovery) with the visual
    check + judge, plus tokens, latency and cost. Forums disagree on gains; ship only if it measurably helps.
- Sweep additions: system theme on light terminals (unselected buttons render as dark slabs); Ctrl+C in the first ~3 s
  of serve start-up unhandled; identity string still 'sumi-server 0.1.0' (one-time job-id invalidation).
  Also: paste guard can swallow fast repeated command keys; make `sumi` the code-default theme (config.rs);
  model warnings sit below the fold at 80x24.
- Left after W1 (not small): lite-4g cover logo labelled as text (detector/filter); zh watermark filter (needs zh set);
  cpu-16g misses page02 vertical title and reads とらドラ as SFX; failed-line mark for local TUI batches (carry
  PageResult.untranslated into PageInfo); LEGACY_MAIN removal needs h1032/h1272 re-export + HF upload + hash bump;
  imageproc pin stays until image-rs/imageproc#824 ships; KOTAEE grey ink (owner ruling); move quality.py into scripts/
  with a precision metric; sumi-letter test font asset. T3 fallbacks (format step-down, halves/single lines) unit-tested only.
- Later (owner): Language sprint - test es, ko, ru, pt, fr (ExHentai non-H galleries + language filters) and implement proper
  support (OCR routing, fonts, prompts). Not started.
- Done: P6 (Tachi sumi-translation e8e8ece3da, 86567e9341): background translation queue + worker, download hook via
  AutoTranslatePolicy, Translations tab, translated chapter icon + menu actions, keep/delete original (via
  DownloadManager.deleteChapters, guard keeps translation). 82 tests. M52: JA download auto-translated in background
  (22 pages ~19 s), cache open 55-67 ms, delete-original keeps translation, EN download not queued.
  Open: worker notification strings hardcoded; ChapterDownloadIndicator gained an extraMenuItems slot (doc said untouched
  - accept, minimal); device-untested: Wi-Fi-only, pause/reorder, a11y actions, Updates screen button, delete chapter
  after the fix.
- Tachi branch renamed feat/sumi -> sumi-translation (based on origin/master, pushed).
- Done: P3e (sumi 7820ced, Tachi 5bdc8b4fc3): D22 revised + D29 shipped. Rules: master → per-manga Default/On/Off →
  source list (empty = all) → skip when content lang = target; auto-translate default on. Grouped source picker with
  search; reader button toggle; server port 5031 + persisted sumi-<random> token (DATA_DIR/token). Device-verified on M52
  (JA translates, EN skipped, per-manga On forces, EH gallery language honoured). Untested: page long-press Translate
  (owner's reader_long_tap is off). P6 download hook must call AutoTranslatePolicy.decide(manga).
- Done (partial): P5 live overlay (Tachi 20a93988b3): SSE patches render on arrival (no batching), debug boxes, status ring
  (wavy = upload/download bytes, solid segments = server stages, shimmer only when total unknown), 6 positions, cancel on
  leave. 71 tests. First patch 1.0-1.8 s, done 1.2-2.0 s (single page, GPU).
  Open: overlay hidden when crop_borders is on (SSIV crop offset private); prefetch stays one-shot; webtoon streaming jank
  (17.6% vs 2.8%); device tests for reconnect, failure ring, non-default positions; one-shot vs stream TTFB.
- Queued after P5 (same reader files): P3e – D22 revised (empty selection = all sources, selection = only those,
  reading + downloads; per-manga Default/On/Off switch in reader bottom sheet, also used by downloads if reliable).
- Done: P4c (Tachi e1d5adfc9a): no black frame on toggle, 150 ms hardware-layer crossfade (ImageSwap), instant when animations
  off/power saver; no measurable jank on pager. Untested on device: webtoon, per-page toggle, low-end phone. fadeIn exposed for P5.
- Done: P4b (sumi 612b9b6, Tachi 17b1c58896): null JSON = absent (server), nulls omitted + source_lang sent (app), cache read
  via UniFile streams. DEVICE GATE PASSED: translated render (downloaded + online), show original, cache on reopen,
  delete removes translations. Latency: new page ~3.3 s median (GPU 0.7–1.5 s) → profile upload/blob_missing/queue;
  cached ~50 ms. Known debt: :app:spotlessCheck fails on 3 Discord/incognito XMLs (pre-existing).
- (resolved by P4b) P4-device test FAILED on 2 bugs: client sends null JSON fields (server rejects); cached pages read via raw File → EACCES
  on SD card. Fix running as P4b.
- P4 code done (Tachi feat/sumi 07c2c1709e..cfae7c6812; 53 unit tests, assembleDebug green). DEVICE GATE OPEN: blocked by
  an owner Windows Firewall Block rule on sumi-server.exe. Reader hook lives in Pager/WebtoonPageHolder, not ChapterLoader
  (a wrapping loader breaks upstream `is HttpPageLoader` checks). Removal tasks: cleanupChapters unmatched-dir sweep;
  clearer unreachable/firewall error; TranslationCache instrumentation test.
  Lesson: never use adb reverse with a LAN-bound server.
- Done: R3 (9fabe54, a41b668, 791c158): old CLI pipeline + models deleted; Paddle zh OCR routed inside the engine (D24);
  maintainer skill uses the engine corpus gate. Protocol 34/34 real (verified). Open: server zh --ocr-dir default; Paddle GPU A/B.
- Done: E1 (c8585c0, 4d57f7b): GpuQueue cancel/promote; DELETE/force free the GPU, SSE attach promotes. Protocol 34/34
  mock + real (verified). Open: interrupt inside single model calls; profile the ~560 ms cancel→free.
- Done: I4b (7e07704, 1c4335b): real-server protocol gate 30/30, 0 skipped (verified by orchestrator on idle GPU);
  job ids from engine identity (model hashes, backend, build digest); --test-hooks fault injection.
- Queue (one claude-auto at a time): ~~I4b real-page fixtures~~ + ENGINE_VERSION from model/backend identity → E1
  GpuQueue::cancel/promote → R3 delete old pipeline, Paddle into engine.
- Done: R2 (1d33dcf): CLI (run/TUI/serve/doctor/models) on sumi-engine; 15/15 ok, 1.64 s/page median (old CLI OOMs 12/15
  at 12 GB). zh 8/8 via CLI-side EnginePaddle (move into engine in R3). Removed flags: --conf, --min-ocr-conf, --sfx-conf,
  --no-layout-mask. Open: CPU-only detect regression (~16 s/page vs ~4 s in 0.6.1); no OCR-confidence filter; zh watermark
  filter; maintainer skill still says "byte-identical" (update to the engine corpus gate).
- Done: P1g2 context re-check on Gemini (D19 defaults stand; see report). Todo: LLM JSON-parse recovery/backoff under load;
  PROTOCOL: empty pages don't consume a context depth slot.
- Done: I3c (cac3252): 3-thread queue (+11% throughput, single page unchanged); Fume cap verified (needs ~1066 MiB, default 0);
  inpaint auto by free VRAM (>=9830 whole, >=8400 buckets, else Liiesl int8; only 'whole' exercised); SFX noise fallbacks skipped.
  Open: detect CPU post (89 ms) off GPU thread; runtime warning on silent CUDA->CPU fallback; KOTAEE SFX grey ink.
- Done: P1i protocol (c124cd7, 7536326): 13 findings resolved, 30 tests; adds async server-fetch, priority:stream, early blocks, ?inline small patches.
- Done: I3b (8f1404a, 2ae0170): median 1773 → 866 ms/page, first page 3.7 → 1.2 s, 0.65 → 1.14 pages/s; VRAM 7.2 → 9.7 GB.
  Open: cross-page CPU/GPU pipelining; verify Fume VRAM cap; VRAM-aware inpaint auto-select; SFX romaji fallback quality.
- Done: R3-pre zh check (D24). R3 must keep Paddle zh OCR; engine needs language-routed OCR + 4 px crop margin.
- Next: R2 CLI runs on sumi-engine (gate: 15-page benchmark ≥ old CLI); R3 delete old pipeline + old models (check zh/Paddle
  replacement first); then I3b (fixed-size windowed inpaint, Fume VRAM cap, SFX path), then I4 sumi serve.
- Done: I3 sumi-engine (tests/clippy/fmt green, CLI byte-identical). Follow-ups (I3b): inpaint default → whole-page ogkalu
  or fixed-512 Liiesl and re-time; memory cap for Fume; SFX path check (onomatopoeia threshold 0.3); Hayai Ocr impl;
  verify model spec downloads; visual quality audit.
- Done: I2 sumi-koharu (43 tests, CLI byte-identical). Next: I3 engine crate (ORT sessions + GPU queue + stage graph).
- Removal task: imageproc git dep → crates.io release containing image-rs/imageproc#824.
- Done: P1g context (D19 defaults set). Follow-ups: Fume context input; per-series glossary; re-check LLM result with
  the production model; chapter-boundary test on pages with text.
- Done: P3a Tachi skeleton on feat/sumi (:translation module, TranslationPreferences, SettingsTranslationScreen, Connections entry). Next P3b: /v1/info client, test connection, on-device check.
- Done: I1 shared crates (23132c7, 23aed79, 7de4ba3) – CLI output byte-identical, clippy --all-targets + tests green.
- Removal task: sumi-letter test loads its font from ../../cli/assets (fine in-workspace; fix if the crate is ever published).
- Owner: no forks / no PRs → D21 vendoring + sync script. Engine crate unblocked.

## Running (old)
- Done: P1d → D18 ORT. Next: P1f A/B of P1e candidates on ORT; P1c fair placement test; then protocol spec. Done: P1e model scout (RESEARCH.md); next: A/B of its candidates (P1f).

## Open questions
- ~~R1~~ resolved by P0a. New: R7 koharu-runtime package selection + store root (upstream PR?). ~~R8 fonts~~ owner: OK to use. Done: P1a, P1b (engine layout proposed in ENGINE.md). Next: P1c fair Koharu placement test via its translate stage. Running: P0b2; CLI↔engine map + Sumi-vs-Koharu quality baseline.
- R2 GPU scheduling across clients; batching; admission control (P0b saw LaMa OOM under parallel load).
- ~~R6~~ done (P0b2): D9 default WebP 95. Was: Re-run P0b harness on full-res JP manga pulled from the owner's m52 (adb, sdcard `tachiyomisy/`, manga only, no webtoon/manhwa) to pick the single shared D9 value. Running (p0b2).
- R3 Reliable proactive signal that a source's images can't be server-fetched.
- R4 Streaming patch granularity vs mobile bandwidth.
- ~~R5 Yakuyomi license~~ – resolved: GPL-3.0, ideas only (P0d).

## P4c Graceful transitions (owner request 2026-12-29; queued after P4b)
- Problem: toggling translate/original re-runs setImage → view reload → brief black frame.
- Fix (keep it simple, no per-frame work): keep the old image visible as a snapshot ImageView over the holder, set the new
  image underneath, then fade the snapshot out (alpha 1→0, ~150 ms, ViewPropertyAnimator + withLayer() so it runs on the
  RenderThread as one GPU-composited layer). No bitmap blending in code, no Compose in the reader.
- Same rule for P5 streaming: each bubble patch fades in on the overlay view (alpha on the patch, ~120 ms), never a page reload.
- Respect system "remove animations" (ValueAnimator.areAnimatorsEnabled() → instant swap).
- Gate: no dropped frames on a low-end device (adb shell dumpsys gfxinfo <pkg> framestats); if a fade janks, drop to instant swap.

- Done: E3 (761ad7a) bubble grouping + per-room lettering; corpus 0.787 s/page median, protocol 34/34 mock+real. Follow-up: group the server inpaint-only path (runner.rs) the same way.

## Translator features, onboarding, agent use (2026-12-31; D43-D46)
- C1 run (claude-auto): instructions, capabilities, reasoning, persisted step-downs, page-image option (server, TUI, Tachi).
- P11 run (claude-auto): pairing QR (serve/TUI + PNG), Tachi scan, quick guide, Advanced switch, plain wording.
- AG1 (research): agent-use audit of every command, install-by-prompt design, task split.
- Open: switch the guide link to the github.io site when it exists. C2 A/B approved (owner, 2026-12-31): run after C1 lands, on the real page-image option; design in .references/reports/cr.md Q6 (current page only, 1024 px; Gemma/Pepe for volume, flash-lite lightly).

## Agent use (AG1 follow-up, owner 2026-12-31; audit: .references/reports/ag1.md)
- Queued after C1 lands, one claude-auto run (P0):
  - P0a: no-TTY guard for `sumi tui`/`sumi config` (exit 2, no hang); `sumi help serve` shows the real flags;
    `serve --version`; serve bad args exit 2; reject top-level --json/--tier where a subcommand would ignore them.
  - P0b: `doctor --json` (hardware, VRAM/RAM, auto tier + reason, paths, translators, models); doctor and
    download-models honour [models] preset / --tier (bug: they always auto-pick).
  - P0c: download-models --json/--tier/--preset/--all/--dry-run; `sumi models status --json`; progress only on a TTY.
  - P0d: `sumi config get/set/unset/validate/paths --json`; secrets via keyring or env ref, never echoed.
  - JSON error objects + one exit-code table (G6/G7/G16).
- Docs TODO (owner: only after the project is complete, not before):
  - INSTALL.md for agents + the paste-in prompt; skills/sumi/SKILL.md (Agent Skills format); llms.txt.
  - Root README: quick start, "self-hosted / local" wording (D42), agent section, CLI-first identity.
  - Refresh cli/sumi.toml.example (route/profiles, api_key_env, no plaintext keys).
  - PROTOCOL.md / TACHI-CONNECTOR.md: instructions, vision, capabilities, pairing flow; docs/README "Agent use" row.
- Later: Linux/macOS releases, checksums, install script, GPU runtime fetch (G8); `serve --check --json`, QR fields in
  machine output (G13/G14); MCP wrapper only if someone needs it (G10).

## Status 2027-01-01
- Done: CD (8fabf0f), C1 (700a13d, Tachi 3ea277e92a), P11 (cad5fb5, 2250e2c, Tachi 50b0a3c668), AG2 agent P0 (a551d96).
  Orchestrator gates on a551d96: fmt, clippy, test, build --locked, check-deps, protocol mock 37/37 + real 37/37.
- Open: M52 device check of C1 + P11 and a physical QR scan (owner). C2 A/B done (D48): label stays.
- BUG (C2): with C1's default shape Gemma4-12B-MTP gets no reasoning_effort (llama-swap omits reasoning_efforts for it),
  so hidden reasoning eats max_tokens: empty content, finish_reason=length, 13-19 s per call. Fix in C1's capability
  handling (treat an empty reply with finish_reason=length as a reasoning signal and step down to reasoning_effort=none,
  persisted per profile).
- Open follow-ups: context_used can name a page the prompt never got when two jobs race (CD; record at translate time
  + concurrency test); keyring set-secret round trip and a real non-dry-run download unverified (AG2); switch
  SUMI_GUIDE_URL to the github.io page when it exists.

## 2027-01-01 runs
- R1 run (claude-auto): D43 amended reasoning ladder + empty-reply net; CD context_used race fix + concurrency test.
- T4 run (claude-auto): M52 pass for C1+P11 and untested leftovers (physical QR scan and refused wording left to owner); webtoon jank fix; D41 reader profiling.
- Next: resume I1 for the 24 dp reader toggle, chapter-list translated badge and status mark.

## Status 2027-01-01 (later)
- Done: R1 (5fb889d reasoning ladder, f1c6ca6 context_used race), T4 (Tachi 9a797cf599 Wi-Fi-only constraint,
  12e58b9094 delete-during-translate race). Not pushed.
- Device-verified on M52 (T4): C1 + P11 pass; pause/reorder, Updates-screen Translate, delete after cascade fix,
  long-press Show original/translated, partial page with stream off, Wi-Fi-only under VPN.
- GPU-bound, open: R1 real protocol run on GPU, steady-state Gemma latency (one 36 s call), TUI Test line visual;
  webtoon jank and D41 reader profiling (start with logcat 'buildLayer on TranslationMarkView' warning).
- Owner-verified 2027-01-01: physical QR scan (fills both fields) and 'refused' wording. a11y actions dropped from testing (owner). 'Translate page' wording: T5 checks it.
- Follow-ups: long-poll fallback when SSE read times out on slow CPU servers; Compose UI tests for pairing fill and
  a11y actions; `instr=yes`/`vision=yes` in the serve console opts line.

## Status 2027-01-01 (T5)
- Done: T5 (no code). Gemma steady state p50 1.39 s / p90 2.58 s (Sumi stages on CPU), 2.69 / 9.28 s (stages on CUDA,
  GPU contention); 0 empty replies, effective reasoning none; R1's 36 s call was GPU contention in prompt processing.
- Webtoon jank closed (owner: smooth; no missed-vsync regression measured). D41 pager: no degradation
  (janky 2.4-5% translation on vs 4.4-9.9% off); worker priority and prefetch pacing fine. 'Translate page' wording ok.
- Open small: logcat 'buildLayer on TranslationMarkView' warning; TUI Test effective-reasoning line truncated;
  GPU contention when Sumi stages and a local LLM share the GPU (consider stages-on-CPU hint for shared setups).

## Status 2027-01-01 (S5)
- Done: S5 (sumi 2e87d1a TUI wrap, 5460c3d shared-GPU hint; Tachi 27726c46d4 buildLayer fix, device-verified 0 warnings).
- Follow-ups (hint in doctor text mode, Test sample wrap, bench.sh --clear) dropped by owner 2027-01-01.
- I1b icon round two running with the owner.

## Batch 2027-01-01 evening (owner)
- Accepted as known limitations (owner): lite-4g cover logo, zh watermark, cpu-16g page02 title / とらドラ SFX, h792 small misses.
- E9 (claude-auto, now): CPU-only detect regression (~16 s vs ~4 s/page in 0.6.1); small lettering on long lines; warn on
  silent CUDA->CPU fallback; cancel inside single model calls.
- LS1 (research, now): language sprint es/ko/ru/pt/fr - what works, what breaks, task split.
- B1a (research, now): bench corpus curation + judge/sheet design; B1 build follows (claude-auto).
- Queued: T6 Tachi (overlay with crop borders, worker notification strings, long-poll fallback when SSE read times out;
  Auto-translate switch -> multi-select like 'Sources to translate' with 'While reading' / 'After download', both on by
  default, none = off, no pref migration (unshipped); AutoTranslatePolicy honours each mode)
  when I1b frees its slot; Y1 mobile-8g speed on the M52 (Yakuyomi ideas) after E9 (same engine code).
- I1b done (Tachi d26917d627): translate_circle / translate_circle_outline for translated/failed chapters; reader toggle stays stock Translate; no status mark. Spec .research/i1/final-24dp.md. T6 can start.

## lite-4g models deleted upstream (2027-01-01)
- neavo deleted LGLayout-20261229 / LGTextMask-20261229 (HF 401 without token, 404 with); fresh lite-4g installs fail.
  Local copies on the PC match the catalogue hashes.
- Owner: switch to neavo/LGLayout-20270101-v2 + LGTextMask-20270101-v2 now (not a drop-in: layout gains a 32-prototype
  mask head and min_long/max_upscale preprocessing; textmask adds is_vertical/sin/cos orientation outputs).
- M2 (queued first after E9, before L1): wire v2 into the engine + catalogue (urls, sizes, sha256), lite-4g corpus
  before/after with crops looked at, M52 lite-4g timing; audit every third-party catalogue URL.
- E9 extras: runtime-missing message names onnxruntime.dll/sumi.exe on Linux (should be libonnxruntime.so/sumi);
  stale "~16 s/page" CPU hint.

## Y1 scope (Latitude) (owner, 2027-01-01)
- Latitude lite-4g measured via Tachi (Fume local translate, 4 CPU threads): 27-55 s/page vs 10-15 s target; detect 5-7 s,
  ocr 1-20 s and translate 7-33 s grow with blocks, inpaint 5-29 s; translate and inpaint overlap and fight for 4 cores.
- Owner routed Latitude translation to Gemini for now. Quick fix on the Latitude only (not in repo): old LG models copied,
  ORT 1.32 in runtime/ort + paths.ort_dylib, preset lite-4g, device cpu.
- Y1 (after M2) covers M52 and Latitude: inpaint model choice on lite-4g, per-stage threads, serialise translate/inpaint
  on small CPUs, faster Fume option (int8/smaller), measured on both devices.
- E9/M2 real fixes: find runtime/ort/libonnxruntime.so on Linux without ort_dylib; Linux file names in the message.

## U8 (next free slot, before M2) - TUI server bugs found on the Latitude (owner, 2027-01-01)
- The TUI's in-process server always binds 127.0.0.1; must follow flags > HOST/PORT env > [serve] > 0.0.0.0:5031 like
  `sumi serve` (a phone can't reach 127.0.0.1).
- [serve] host/port in sumi.toml are ignored by the TUI server; verify `sumi serve` honours them too.
- Settings overlay has no Serve section: add host, port, show_token (written via config::edit_file).
- Logs tab misses model-download and server logs: every log line (downloads, server console, requests, warnings)
  must reach the Logs tab (D40). Find every path that bypasses the tracing/sumi-log pipeline.
- Requests/server view shows only the pairing PNG path, no QR: render the half-block QR there as `sumi serve` does
  (P11 claimed it; not visually verified in the TUI). Screenshots at 80x24 and 150x42, looked at.

## Status 2027-01-01 (E9)
- Done: E9 (a9ccc56 threads, a7ab34d lettering, 80cd2ea CUDA fallback warning, d55bb23 cancel mid-call). Orchestrator gates on d55bb23 incl. real protocol 39/39. The ~4 s 0.6.1 CPU baseline was GPU-assisted (real CPU 13.2 s).
- U8 started; then M2, L1, B1 build, Y1.
- E9 follow-ups (from the full report): OCR/translate medians rose 383->536 / 358->636 ms with 16-thread heavy pools
  (likely idle spinning; try with_intra_op_spinning(false)); 16-thread cap measured on 24 cores only.
  Corpus gate script .research/u6check/cmp.py ignores its arguments: use .research/e9/cmp.py (move to scripts/ later).
- From full reports (R1/T5/S5): cross-page context includes script-less blocks ("?") the page prompt filters (one shared
  filter); real protocol gate = GPU only (CancelPromote timing on CPU), document it; webtoon stream restarts up to 5x
  per page on scroll-back (2 s detach grace); S5 TUI shared-GPU toast not seen on screen.
- From full reports (P11/C2): old context-depth "server" value shows as an extra list entry on existing installs;
  pairing address picker is name-based (renamed VPN / bridged vEthernet); guide link hits main README until merge;
  TUI QR needs revealed token + QR+64 columns (U8). C2: options.vision never run end to end via sumi serve.
- From full report (AG2): add .gitattributes (eol=lf for *.rs etc.) to stop CRLF churn; opt-in keyring test
  (SUMI_TEST_KEYRING=1) for set-secret; real non-dry-run download + exit-3 path still unrun.
- Review note (2027-01-01): full reports of CD, C2, P11, AG2, R1, T4, T5, S5, E9 read after acceptance; follow-ups above.

## Status 2027-01-01 (T6)
- Done: T6 (Tachi 9b52ee73fc, 34e51a7c60, e3b22521dd, e03d4cf5fe, a6503c88c4); full report read, orchestrator Tachi gates green.
  Closes: crop-borders overlay (pager via SSIV viewToFileRect; webtoon strips are never cropped), notification strings,
  long-poll fallback after SSE read timeout (GET /v1/jobs/{id}?wait=30).
- Follow-ups: serve banner shows available cores, not [runtime] threads; copied sumi.exe needs runtime/, assets/ and a
  models path (hint or --root); crop + zoom/pan not driven on device.

## Status 2027-01-01 late (U8, M2)
- Done: U8 (7f4102d), M2 (f0f3b4a, 10cdd3d); full reports read; orchestrator gates green incl. real protocol 39/39.
- U8 unseen on screen: Settings Serve rows, fixed status-bar label, hidden-token TUI, real download in Logs. Idea:
  `sumi tui --snapshot COLSxROWS VIEW` (TestBackend render) so agents check the TUI without driving the owner desktop.
  Briefs: no GUI driving on the owner desktop unless allowed.
- M2 follow-ups: conjoined-bubble split fallback (ogkalu text clusters); mirror third-party models on owner HF (14/18
  third-party); catalogue URL audit in CI/release; v2 timing on M52/Latitude (Y1); lglayout ram_mib still v1 figure;
  Linux .so.N lookup unverified on real Linux (Latitude).
- L1 started.

## U9 (queued, owner 2027-01-02)
- Linux keyring: switch to async-secret-service (zbus, pure Rust, no libdbus build dep); headless without a secret
  service -> clear error pointing to --env, never hang. Add a Linux build job to CI.
- download-models / TUI fetch ONNX Runtime for the platform into runtime/ort (JU and Latitude had to do it by hand).
- Tier pick on JU (4 vCPU, 8 GB, no GPU) reported as cpu-16g somewhere: find the path and fix the RAM check.
- TUI Models > Manage: queue downloads (click Get on many, they download in order) and delete installed models.
- lite-4g/mobile-8g: translate model not required; default translator external/online (D50).
- Future: target languages beyond English (English default).
- U9 task 7 (owner): Choose models > Translate section per language: one row per source (ja, zh, ko, es/fr/pt, ru, Other) with a dropdown of local models serving that language + endpoint profiles; same data as [translate.route]; shows the D50 online default on lite-4g/mobile-8g. Replaces the single Translate pick (misleading).
- Done: U9 (28bd54a..99dff1d); full report read; orchestrator gates green incl. full test + real protocol 39/39.
  Open: live TUI queue/delete/ORT fetch, hung keyring service, JU box, Linux CI on GitHub; D50 default = first profile
  alphabetically; Linux test builds need -j 1-2 on 4 GB boxes; .gitattributes eol=lf; CI ORT dry-run fetch.
- Done: B1 (9a2e863, a7e7846); full report read; orchestrator gates on a clean export green (real protocol 39/39 once
  the export had cli/runtime, models and assets linked). Corpus gate is now scripts/corpus-cmp.py.
  Open: owner labels for B1-5 (`sumi bench label full-gpu8 --pick`, 24 pages); `sumi bench baseline set full-gpu8`;
  PageInfo should expose font size + bubble rect for exact fit metrics; permanent judge profile (Qwen4);
  streams.rs ctrl-break test flaky under background terminals (skip without a console).
  Bench surfaced: dense signage 0 blocks at cpu-16g; 4-koma lettering at 5 px.
- Done: Y1 (fb0c112, b94ac99); full report + M52 update read. Latitude lite-4g 17.7 s, M52 mobile-8g 15.7 s (both
  identical output). Open: both still above 10-15 s target on lite (next lever = model: h672 export / fp16 ARM, not threads);
  serialise translate only for local Fume (online translators lose overlap); E9 16-thread spinning on PC unmeasured;
  lglayout/lgtextmask ram_mib still v1; Intel hybrid 10% cluster rule untested; nice-only background priority in Tachi.
