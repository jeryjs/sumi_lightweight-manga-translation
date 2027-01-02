# Decisions

Format: decision – why – rejected alternatives. All dated 2026-12-28 unless noted.

## D1 Project identity
- Sumi becomes **a self-hostable engine + server that brings Koharu-grade processing to the owner's
  TachiyomiSY fork, and to any client of its protocol**.
- Why: the original goal (about a year ago) was translation inside the Tachi fork, motivated by the
  **ExHentai** source. A prototype to judge pipeline quality turned into a Rust CLI/TUI that got
  published; Koharu then turned out to be a far more complete version of it. Remote GPU processing
  streamed into a reader is the gap no existing project fills (RESEARCH.md).
- The CLI stays in `cli/` for people who want a lighter pipeline; painted-SFX is its one pro.
- README (P2): a light self-deprecating joke – "forgot what I was doing and reinvented a whole
  pipeline; since it exists now, it stays on the side".

## D2 Sumi is its own engine; Koharu is a parts bin
- Sumi defines its **own stage traits and data model**. Koharu crates (MIT/Apache-2.0) fill gaps where
  they are better: multi-language, colour pages, detection, inpainting, rendering. Any other project's
  code/models may be used if superior.
- Owner is satisfied with the CLI's JP→EN output; Koharu is adopted for breadth and maturity, not to
  replace what already works.
- Koharu's desktop-app limitations (loopback-only MCP on 7878, no HTTP API, one open project, Tauri
  commands) **must not** shape Sumi. Real pipeline limits (native deps, GPU scheduling) are ours to
  solve; being a from-scratch app is the advantage.
- Depend on the lowest-level Koharu crates that build cleanly; skip `koharu-scene`/`koharu-pipeline` if
  they bring editor/desktop assumptions. Pin Koharu to an exact commit; upgrades are deliberate commits
  gated on sample-page benchmarks.
- Rejected: a thin API layer over Koharu desktop; re-implementing multi-language/colour in the CLI.

## D3 Tachi side lives in the SY fork
- Base `jeryjs/TachiyomiSY-with-discord-RPC`, branch `feat/sumi` off `master`, PR into `master`.
- Protocol is public so others (e.g. Yakuyomi) could add a Sumi backend.
- Rejected: contributing to Yakuyomi (Mihon base, their roadmap, license ambiguity); forking Yakuyomi
  (153 modified upstream files on Mihon would never merge with SY).

## D4 Upstream-merge friendliness
- Everything possible lives in a new module **`:translation`**. Upstream edits are minimal hooks marked
  `// Sumi -->` … `// Sumi <--` (same convention as the fork's 821 `// SY -->` markers).
- Development, experiments and tests are driven from the Sumi repo; only what must be in Tachi goes there.
- Name: `:translation` chosen by the owner for lack of a better one. Not `:sumi` – Sumi is one backend.

## D5 Server renders everything
- Plates, lettering and final pages are rendered on the server; the phone only composites what it
  receives. Streaming sends geometry + image patches, not text to lay out on-device.
- Why: one renderer, pixel-identical output; no Kotlin typesetting engine to maintain.
- Rejected: hybrid (phone draws live, server final replaces) – two renderers to keep in sync;
  phone-renders-all – quality limited by our own Kotlin layout.

## D6 Streaming
- Reader uses `stream:true` by default: in real time, and only if the matching flag is on, boxes are
  drawn, source text vanishes, translations appear as each block finishes. Rendered in the reader.
- `stream:false` = one-shot final image; used for background/queued translation.

## D7 Language scope
- JP→EN first. Protocol is language-agnostic from day one (BCP-47 fields, no JP assumptions).

## D8 Image acquisition
- **Default: the phone uploads the page bytes it already has.** Extensions descramble, stitch and add
  headers/cookies in OkHttp interceptors, so the phone's bytes are the real page.
- **Server-fetch** (opt-in): the phone sends the image URL + request headers/cookies; the server
  downloads it. Saves phone upload bandwidth and latency on permissive sources – ExHentai is the
  motivating case (serves images when headers/cookies match). Over time this saves a lot of mobile data.
- Blacklist is **per source id**, not per domain (a source owns its interceptors; domains only help
  for CDNs shared across sources, which is rare). A source is added after its **first deterministic
  server-fetch failure** (4xx, undecodable/scrambled image, size mismatch); network errors and timeouts
  never blacklist. Proactive blacklisting only with a reliable signal (open question R3).
- **IP spoofing is impossible** (TCP replies must reach the sender, HTTPS or not). No resolver for now.
- Sending headers/cookies to the server is an **opt-in privacy switch** (server is self-hosted anyway).

## D9 Compression (one shared setting)
- One compression block on the connection page, used for **both upload and download**: format
  **WebP / JPEG / Auto (smaller)**, quality slider, default **WebP 80**. No duplicated UI.
- Download endpoint accepts `format` and `quality` params and returns that encoding.
- UI note: over-compressing costs detection/OCR accuracy.
- **Owner ruling (2026-12-28): upload and download share ONE format + quality value. No separate sliders.**
  Connector format choices: WebP / JPEG / Auto (smaller), quality 1..100.
  **Default = WebP 95** (P0b2 on full-res pages: q80 lost SFX and raised CER ~2.3x vs q95 while saving only ~3–6% upload
  bytes under the passthrough rule). Settings note: lower values cost OCR/SFX accuracy.
  The value is chosen from the full-res rerun (R6). An automatic, setting-free rule is allowed: never upload a
  re-encode that is larger than the source bytes (send the original instead).
- **P0b evidence (superseded by the ruling above for the UI question):** re-encoding an already-lossy page only adds loss – WebP q80
  measurably hurt OCR and dropped SFX; q95 was neutral but *larger* than the source. Proposed amendment:
  upload **original bytes untouched by default** (passthrough); re-encode only when it actually shrinks the
  page meaningfully (e.g. PNG/huge sources), then at WebP ≥95. Download keeps its own default WebP 80–90.
  This means upload and download need separate values; keep one shared settings block (D9 UI) with two
  sliders, or a "Passthrough" option. Re-confirm on full-res ExHentai pages before locking.
- Default aims to match source quality at large size savings. If P0 shows 80 measurably hurts
  accuracy, raise it (95/90). Same for output.

## D10 Storage and lifecycle
- Translations are cached like downloads, in their own storage, never overwriting originals.
- Deleting a downloaded chapter deletes its translation.
- Setting "After translating: **Keep original** (default) / Delete original". Delete saves space but
  disables "show original" and re-translation needs a re-download (say so in the summary).

## D11 Chapter button (REVISED by owner 2026-12-28 – swipe mode dropped as bloat)
- No swipe, no global Download/Translate mode, no button-mode preference. Auto-translate-after-download covers the need.
- The existing download button shows state: any download state without a translation → the normal download icon;
  translated (downloaded or not) → a translated variant of the icon; translating → progress on the same button.
- Manual actions live in the button's existing menu: "Translate", "Delete translation" (plus a11y custom actions).
- Hidden entirely when the Translation master switch is off.

## D11-old Chapter button mode (superseded)
- Swiping the chapter **download** button switches a **persistent global mode** to Translate; every
  chapter list then renders the translate button, surviving restarts. Swiping the translate button
  switches back. It is app state, not a per-icon toggle.
- Accessibility/custom actions on each button expose both "Download" and "Translate" in any mode.
- Call sites: `MangaChapterListItem.kt`, `UpdatesUiItem.kt` (both use `ChapterDownloadIndicator`).

## D12 Errors
- Failed page/chapter: **tap to retry**; **long-press opens a dialog** with stage, error code, server
  message, source, page, request id, time, server version, and a Copy button.

## D13 Strings
- Reuse existing strings where they fit: SY `translated`, `token`, `data_saver_image_quality`,
  `data_saver_image_quality_summary`; base `action_retry`, `pref_category_connections`,
  `connected_to_wifi`. New strings go in a Sumi section.

## D14 References: ideas, not code
- Yakuyomi is **GPL-3.0** (confirmed by P0d from LICENSE-YAKUYOMI.md + yakuyomi-engine LICENSE; GitHub's
  Apache-2.0 metadata is misleading). Ideas only – no code, weights or prompt text. Copy ideas
  only until resolved: `TranslatingPageLoader` wrapper, queue, "materials" cache for re-render, "never
  replace a page with something worse".

## D16 Track Koharu, don't fork-and-forget (direction 2026-12-28; details after P1a/P1b)
- Sumi builds its own engine (P0a: Koharu's quality logic lives in koharu-pipeline, entangled with its editor model).
- Goal: **beat Koharu's quality with little effort** = Koharu's full detect/OCR/inpaint/placement quality + Sumi's
  extras (painted-SFX lettering, page/chapter translation context, reading order). Measured, not claimed: a fixed
  benchmark corpus compares Sumi vs koharu-pipeline output on every Koharu bump.
- Reuse must stay **pullable**: Koharu as a pinned git submodule (`third_party/koharu`); Sumi depends on its crates
  by path. Copying Koharu code into Sumi's tree is the last resort. Order of preference:
  1. call Koharu functions as-is; 2. upstream PR making them callable without koharu-scene; 3. small patch series on
  a fork branch rebased on each bump, each patch with an upstream PR link as its removal task; 4. verbatim vendored
  files + sync script + diff check (only if 1–3 fail).
- P1a outcome: mechanism = **fork patch series** (visibility-only patch, rebased on each bump; removal task = upstream
  PR) for PURE/LIGHT stages; placement is called through a temporary file-backed Session behind a feature flag
  (`placement_compat`) until an upstream in-memory `Project` builder exists (removal task). Vendoring only for pure files
  if rebases become painful. Runtime store-root/package-selection PR opened upstream first (owner authors it).
- Each Koharu bump is gated by contract tests in `sumi-koharu` (prototype checks + Koharu's own stage unit tests) plus the
  sample-page benchmark.
- All Koharu-facing code sits in one adapter crate (`sumi-koharu`), the only place an upstream change can break.
- Koharu's font set may be used regardless of missing licence metadata (owner ruling; R8 closed).

## D17 One app, lightweight first (2026-12-28)
- One binary `sumi` (TUI, run, doctor, models, serve). Engine = library crate in the same workspace; Koharu code runs
  in-process (no Koharu process/app). The earlier "CLI stays ORT, engine libtorch" split is withdrawn.
- Priority: small, fast, Koharu-or-better quality. Koharu's quality = its models + pure Rust post-processing, not libtorch.
  Runtime is chosen by measurement (P1d): ORT + Koharu models as ONNX + Koharu post-processing vs libtorch.
- Offline translation is required. Options: Fume (ORT, 438 MB) or local GGUF via llama.cpp (Koharu's path, heavier).
- Correction: earlier docs called Koharu translation "LLM-only/online"; it runs offline via local GGUF (llama.cpp).

## D18 Runtime = ONNX Runtime CUDA (2026-12-28, P1d evidence)
- Engine and CLI share one runtime: ORT (CUDA EP, CPU EP fallback). No libtorch. Koharu contributes models (as ONNX) and
  its pure Rust post-processing (layout types, inpaint tiers, windowing) via a torch-free feature-split patch (D16 order).
- Must-dos: FP32 Hayai OCR; split layout export; IOPaint-style windowed LaMa; bbox-limited mask upsample; CUDA EP memory cap.

## D19 Cross-page context is in v1 (2026-12-28)
- Designed up front, not bolted on. Spec: PROTOCOL.md "Cross-page context". Owner's idea (server assembles context from
  its cache via prev/next page sha256 links) kept in spirit; links are position keys (series, chapter, page) so the
  phone needs no storage and cross-chapter works for online chapters. Defaults (depth, wait cap, batch size) come from P1g.

- **P1g defaults:** depth 1, context = previous page's source text only (no translations, no lookahead), batch 1,
  `context_wait_ms` = 0 (a page never waits for another page's translate). Name drift (Yotsuba -> "Tsuba") is the main context failure;
  any fix must be automatic server-side, never a per-manga user setting (owner). Fume gets a previous-page context input (+7.4pp).

## D20 Models (2026-12-28, P1f)
- Defaults: layout koharu-layout-highres split ONNX; OCR charspot-v2-base (Hayai v2.7 FP32 optional download); inpaint
  ogkalu LaMa, auto-fallback to Liiesl int8 when VRAM is tight; font detection fp32 (never int8). Light/CPU tier:
  charspot-v2-small + hayai-inpaint-nano.
- Drop-in models are user-selectable in the sumi models dialog, with a hint per choice (size, speed, what improves).
  `/v1/info` lists installed models; the connector shows them, the server owns the choice.

- **Inpaint policy (I3b):** default whole-page ogkalu LaMa with a 4 GiB arena (fastest: 345 ms); auto-pick buckets
  when free VRAM is tight (+~280 ms/page, ~1.4 GB less); Liiesl int8 fixed-512 as the last fallback. Latency first (owner).

## D21 No forks, no upstream PRs (owner, 2026-12-28) – amends D16
- The owner will not open PRs to Koharu (or others) and keeps no forks on his account.
- With ORT (D18) Sumi links no Koharu crate. Reuse = **verbatim vendoring** (D16 option 4, now the chosen mechanism):
  - `crates/sumi-koharu/src/upstream/`: the pure files only (koharu-ml layout types + koharu-leptonica, inpaint
    flat/telea/tone/align/windows + helpers). Unmodified except a small, checked-in mechanical patch file
    (visibility, crate paths). `KOHARU_COMMIT` pins the source; NOTICE keeps Koharu's MIT/Apache notices.
  - A sync script fetches a chosen Koharu commit into scratch, copies the listed files, applies the patch, and fails
    if the patch no longer applies. Each bump = script + diff review + tests + 15-page benchmark, one commit.
  - Models come from Hugging Face as ONNX; nothing from koharu-runtime. Placement is not vendored (Sumi letterer, P1c).
- Dropped: Koharu fork, runtime PR (R7), placement_compat.
- **Done (I2, 56302a8 + 859097a):** `crates/sumi-koharu` = `upstream/` (17 pristine files) + `patches/koharu.patch` →
  patched `src/`; KOHARU_COMMIT 3983cf81…; `scripts/sync-koharu.py [commit] [--check]` fails loudly if the patch breaks.
  Our pure-Rust `processor.rs` replaces Koharu's torch pre/post (validated by P1d/P1f). imageproc is a git dep pinned to
  Koharu's fork rev (image-rs/imageproc#824) – removal task: switch to crates.io once released.

## D33 Locked model tiers (owner, 2026-12-29; evidence RESEARCH X2/X2b/HF-SCOUT)
- One supported model set per tier now; build and optimise only these. Alternate models (koharu-layout-3 + bubble
  detector, moji/deimv2, letter-seg, Hayai variants, etc.) stay documented as future user-selectable options once the
  pipeline matures (D20/D32 model menu). Tier auto-picked from free RAM/VRAM at load; user can override.
  | Tier | Devices | Detection | Text masks |
  | GPU >=8 GB | 5070 Ti | highres 1920 | full or chunked head |
  | GPU 4-8 GB | RTX 3050 | highres 1920 | chunked head (~3.5 GB VRAM, same quality) |
  | CPU/NPU 16 GB | X Elite, CPU-only PCs | own h1272 re-export | full head (chunking raises CPU RAM) |
  | Phone quality | M52, S24 Ultra | own h1032 re-export | chunked head (~21 s/page M52) |
  | Phone/4 GB fast | old phone, i5 server | ogkalu v4-s int8 + LGLayout | LGTextMask + box/ink fallback |
- Every tier gets a written RAM/VRAM budget and must pass the 15-page corpus before shipping.

## D34/D35 measured (E5, 88b09d6 + b62e4d3)
- Inpaint per tier: gpu/cpu-16g ogkalu whole-page; mobile-8g and lite-4g hayai-inpaint-nano 512 windows (Liiesl int8 if
  nano not installed). ureq: native-tls on Windows/macOS, rustls elsewhere (no OpenSSL; builds for aarch64-linux-android).
- `sumi serve` is the only server entry point; server config lives in [serve] in sumi.toml (no separate --config file).
- Budgets on the owner's PC (15 pages median): gpu-8g 0.85 s; gpu-4g 0.88 s; cpu-16g 12.3 s / 7.1 GB WS; mobile-8g 3.9 s /
  3.2 GB; lite-4g 1.6 s / 2.0 GB; Latitude proxy (2 threads, 3.5 GB cap) 3.7 s. M52 not measured yet.
- ju server (Hyper-V, 4 vCPU Xeon Gold 5218, ~8 GB free, no GPU): auto picks cpu-16g; recommend --tier mobile-8g.

## E6 measured (e7d4425): mobile-8g fits the M52
- mobile-8g and lite-4g use low-memory CPU sessions (memory patterns off; CPU arena off for detector graphs only);
  mobile-8g uses the FULL mask head (chunking on CPU costs ~3x head time, saves no RAM). Auto-pick floor MOBILE8_RAM 3200 MiB.
- M52 budgets: mobile-8g 31-34 s/page, 2.8 GB peak (misses 10-15 s target; h1032 main graph 19-22 s);
  lite-4g 11.1 s/page, 1.37 GB. h792 measured: 20.7 s, 1.9 GB, recall 0.901 (not adopted). int8 main graph breaks detection.
- Android test device: M52 only. WSA is not used (owner ruling, unstable and a poor proxy).

## D41 On-device performance is judged inside Tachi (owner, 2026-12-31)
- Phone performance work (Yakuyomi comparison, thread priority/caps, fp16, RAM, lag) happens while working on the
  Tachi app, profiled with the reader open under real-world load, not on a bare device with nothing else running.
- Hard rule: whatever Sumi does on a phone must never degrade the Tachiyomi reading experience (scroll, page turns,
  UI responsiveness). Translation yields to the reader.
- Yakuyomi notes (owner test): ~30 MB APK, ~250 MB models, claims ~250 MB RAM (its MODELS.md says 1.9-2.1 GB peak),
  under 15 s/page and smooth alongside the reader; no on-device translator. Its repo sample pages are a reference
  for the B1 bench corpus.

## D40 TUI shell + logging (owner-approved 2026-12-30, amended same day; design .references/reports/u0.md)
- Rewrite the TUI shell, keep the views: tab bar, overlay stack, focus ring, command palette, real text input, no
  blocking work on the UI thread, redraw on change only, one persistent engine.
- Logging: `tracing` in every crate via a leaf crate sumi-log (ring buffer + per-job index, rotating file, stderr outside
  the TUI). While the TUI runs, fd 1/2 are captured into the log (native ORT/CUDA prints too). Nothing may print to the
  terminal while the TUI is up. Machine outputs (--json, batch report, doctor, download-models, LISTENING) stay identical.
- Tabs: Logs and Status always; Requests ONLY when the API server is started from inside the TUI (in-process, fed by a
  typed JobEvent broadcast from state.rs emit()). Local TUI batches then share its GPU queue at LOWER priority.
- `sumi serve` NEVER uses the TUI: a pm2/systemd-friendly process with line-oriented output, no alternate screen,
  graceful shutdown on SIGINT/SIGTERM, LISTENING as the first stdout line. Its console output is colour-coded, themed
  from the config (NO_COLOR / non-TTY aware), attractive and feature-rich: startup banner (url, token, tier, models,
  device), one line per request with live stage and timings, periodic stats, optional JSON log format for machines.
- Translator: own overlay (Local / Endpoint profiles with presets, model fetch, Test). API keys default to the OS
  keyring; env var or plaintext only by explicit choice.

## D39 Page language: given, else majority script (owner, 2026-12-30)
- If the source language is provided (protocol source_lang, Tachi source/manga hint), use it.
- If auto: the page language = the script with the most blocks among the page's OCR'd blocks; tie-break ja > zh > ko >
  others. Only blocks in that language are translated; others are left untouched (e.g. 2 ja + 1 latin -> latin ignored).
- Detail (T1 suggestion, owner-approved): per block, script from the OCR string by Unicode range (kana/kanji -> ja; Han
  without kana -> zh; Hangul -> ko; Latin -> en/other), O(chars), inside the existing wanted()/has_japanese() filter pass.
  When source_lang IS given, additionally skip blocks whose script is the target language (e.g. Latin signage on ja->en).
  Auto replaces the CLI's hard ja default; OCR routing (D24) follows the decided page language.
- Must add no extra pass or latency: decide from text already produced by detection/OCR (script counting), not a
  separate language-ID model or second OCR run.

## D37 implemented (16ba9ec, 4983020)
- model-catalog.toml (repo root) is the single source of models (20 entries, sha256 per file, urls[] fallback, tiers[] +
  min_tier, budgets). [models] preset + per-stage overrides in sumi.toml replace [runtime].tier (no alias); --tier still
  overrides. TUI model screen (M); refresh validates then atomically replaces, falls back to the embedded copy.
- Agent rule: time limits given to subagents are stated in UTC (an owner-local time caused a VRAM-cap breach in M1).

## D38 mobile-8g uses h792 (owner, 2026-12-30; evidence RESEARCH E7)
- mobile-8g detection = own h792 re-export of koharu-layout-highres + full mask head (was h1032).
  M52: wall p50 17.0 s vs 30.7 s, 1.9 GB vs 2.8 GB peak; visible losses 3 small blocks + 1 over-erase on the corpus.
- h1032 stays available as an alternate for mobile-8g in the M1 model catalogue. Still above the 10-15 s target on a
  throttled M52; detector main graph and inpaint are the remaining costs.

## D38 implemented (56db4df)
- mobile-8g loads layout-h792 (reproducible: scripts/export-tier.py 792, main c54b13ee..., output-identical to the
  earlier hand export). MOBILE8_RAM 3200 -> 2300 MiB (M52 peak 1898 + ~400 margin). h1032 kept as a spec for the
  catalogue (alternate), not referenced by any tier.
- M52 shipped binary, 15 pages: mobile-8g 16.4 / 21.5 s p50/p90, 1898 MiB; lite-4g 11.0 / 14.8 s, 1366 MiB.

## D37 Model catalogue + selection in the Sumi CLI (owner, 2026-12-30) - implemented as M1
- Tier = preset and recommendation, not a hard-wired bundle. Models are chosen per stage (detect, mask, OCR, inpaint,
  translate); anything not overridden follows the preset.
- Catalogue file `model-catalog.toml`, shipped with each release and attached as a release asset. "Refresh model list"
  replaces the local copy with the one from the latest release. Per model: id, name, stage, description, notes (testing),
  size, measured requirements (RAM/VRAM, budgets per reference device), quality and speed (relative scores that read the
  same across device specs), tags, tiers[] (one model may serve several tiers), download urls[] (fallback order), hashes.
- Model selection UI (TUI): Preset first (auto | gpu-8g | gpu-4g | cpu-16g | mobile-8g | lite-4g | manual). Per stage it
  lists only models safe for the chosen preset and lower, with the recommended one pre-selected; "manual" shows all.
  Each model shows size, notes, weight, quality and speed. Below the list: estimated total resource use and notes for the
  current combination. Confirm -> the existing download dialog for whatever is missing.
- Translation stage also accepts an OpenAI-compatible endpoint (url, model, key) as a choice next to local models.
- Config: [models] in sumi.toml holds preset + per-stage overrides. Engine identity (D27) and /v1/info report the
  resolved set. The catalogue replaces per-tier code paths; adding a model = a catalogue entry.

## D36 Translation is the layer, Sumi is one backend (owner, 2026-12-30) - supersedes D31 REVISED for code names
- In TachiyomiSY, all code of the connector layer uses neutral Translation* naming (classes, files, functions, internal ids,
  logcat tags, resource section comments).
- "Sumi" appears only in code that exists specifically to talk to a Sumi server (backend client, protocol models, job client).
- Exception kept: the // Sumi --> upstream edit markers. No aliases or migration (unshipped). Implemented as P9b.

**D36 amended (owner, 2026-12-31):** the Sumi brand may appear in user-visible places as the backend's identity:
the Settings -> Connections tile (logo + name) and the translation notification small icon (Tachi 3a8ec83500), and
the Sumi repo README/app icon (8b1efee). Everything else stays neutral as before: pref keys, folders, channel IDs,
and reader/settings strings say "translation". Code markers stay `// Sumi -->`.

## D35 One executable: sumi serve (owner, 2026-12-30)
- sumi.exe is the only release executable. `sumi serve` runs the protocol v1 server via the sumi-server library.
- The standalone sumi-server binary and the CLI's old server.rs (127.0.0.1:7878, no auth) are deleted, no shims.
- Protocol tests and docs target `sumi serve`. Implemented as part of E5.

## D34 Tier names + latency target (owner, 2026-12-30) - supersedes D33 tier names
- Tiers: auto | gpu-8g | gpu-4g | cpu-16g | mobile-8g | lite-4g ("phone" -> mobile-8g, "lite" -> lite-4g).
- mobile-8g: above-average to high-end phones and 8 GB laptops with an average CPU. The M52 (SD778G, 8 GB) is the
  bare-minimum device that must pass this tier.
- lite-4g: potato devices - 4 GB phones and the Latitude home server (i5-3230M, 4 GB, no GPU).
- Target for EVERY tier: one page processed in <= 10-15 s on its reference device, excluding upload/download.
  Reference devices: gpu tiers = owner's 5070 Ti (gpu-4g also under a 4-8 GB VRAM cap); cpu-16g = desktop CPU-only;
  mobile-8g = M52; lite-4g = Latitude or an equivalent 4 GB / 2-core-class constrained run.
- Nothing shipped: no aliases for the old names.

## D33 measured (E4, b9d960d..6b6f438)
- Tier names: gpu-8g | gpu-4g | cpu-16g | phone | lite (--tier / [runtime].tier). gpu-8g uses the FULL head
  (chunking cost +61 ms and saved no VRAM: inpaint sets the peak); gpu-4g = chunk 16; phone = h1032 chunk 8.
- Auto-pick floors (free MiB at load, provisional): GPU >=7000 gpu-8g; >=3000 gpu-4g; else RAM >=6000 cpu-16g;
  >=2500 phone; else lite. Tier + detection file hashes are in the engine identity (D27); /v1/info models.detect lists
  installed tiers, * = active.
- Budgets (15 pages, Windows): gpu-8g 802 ms/page, VRAM peak 9.7 GB (whole-page LaMa); gpu-4g 833 ms; cpu-16g 11.0 s,
  7.4 GB WS; phone 10.4 s, 6.5 GB WS; lite 8.3 s, 5.3 GB WS (CPU LaMa dominates). Quality vs 1920: gpu tiers identical;
  cpu-16g recall 0.92 / OCR 0.99; phone 0.93 / 0.96; lite 0.72 / 0.96.

## D32 Best model wins, licence is the user's call (owner, 2026-12-29)
- Model selection ranks purely on quality and efficiency. Sumi supports the absolute best models found regardless of
  licence; which model a user installs is up to them. Licences may be noted, never used to exclude or down-rank.
  Supersedes licence-based rejections in D14/D20/RESEARCH (code reuse rules for GPL projects are unchanged).

## D31 REVISED (owner, 2026-12-29) - supersedes D31 below
- "Sumi" is fine as an internal, feature-facing name in code (classes, files, internal identifiers, // Sumi --> markers).
- Keep it out of anything persisted or user-visible that is hard to rename later: pref keys, on-disk folder names,
  notification channel ids, user-facing strings (use neutral "translation" there).
- Nothing has shipped: no backward compatibility or migration for old pref keys or the old translations/ folder.

## D31 No "Sumi" in Tachi outside the Sumi backend (original; superseded by D31 REVISED) (owner, 2026-12-29)
- The connector is backend-agnostic (D3/D4). "Sumi" may appear only in the Sumi backend implementation (client,
  protocol models, job client). Everything else is neutral: reader/stream/overlay classes, prefs, string keys
  (translation_*), storage/cache folder names, notification channels. Exception: the upstream
  edit markers stay // Sumi --> (internal, owner-approved).
- Renaming pass queued as P9 (after P7/P8, which touch the same files); keep pref keys migrated so settings survive.
  Markers are not renamed.

## D30 Translation storage + browse toggle (owner, 2026-12-29) - P8
- Online translations: app cache dir (cacheDir/translations), own size setting + "Clear translation cache" button in
  Translation settings; no upstream code.
- Downloaded translations mirror the download tree with a source-level suffix:
  downloads/<Source>.translation/<Manga>/<Chapter>/ (+ index.json with job ids, result hashes, chapter/manga ids).
  Names come from DownloadProvider's own naming functions; rename hooks keep trees in sync; ids are the fallback lookup.
  Rejected: manga-level suffix (sits among manga dirs scanned by Tachi); chapter-level (cleanupChapters deletes unmatched
  dirs). Must verify DownloadCache ignores unknown source dirs. Translated chapters stay folders even if downloads are CBZ.
- Prefetch-translate: pages ahead (number) + next chapter toggle (P7).
- Browse source long-press: "Add to / Remove from Auto-Translate" for that exact source+language. "Remove" only when
  explicitly ticked. "Add" while the list is empty narrows auto-translate to that source -> show a one-time note.

## D22 REVISED (owner, 2026-12-29) – supersedes the source rules below
- Auto-translate applies to BOTH reading and downloads. Setting title: "Sources to auto-translate".
- No source selected (default) → every source auto-translates, unless its content language already equals the target.
- Any source selected → ONLY those sources ever auto-translate (reading and downloads); all others are ignored.
- Per-manga switch in the reader's bottom sheet: Default / On / Off. It overrides the source list and the
  language skip (e.g. an "en" source that actually serves Japanese). It also applies to that series' downloads
  when the downloader can read it reliably; otherwise downloads follow the source rules.
- Manual "Translate" still ignores all filters.

## D29 Connector polish (owner, 2026-12-29) – part of P3e
- Auto-translate defaults ON (master switch is already off by default; enabling it signals intent).
- Source picker: grouped by source, each expandable to its languages; checking a source toggles all its languages,
  each language individually selectable. Plus a search field.
- Token format: `sumi-` prefix (server generates `sumi-<random>`; app accepts any value).
- Default port: 5031 ("SUMI" leetspeak); 7864 rejected. Both unassigned by IANA as far as checked; 5031 chosen.
- Setting "Show translate button in reader" (default on). Manual translate stays available in the page long-press
  menu regardless.
- Test data: owner added 2 ExHentai manga to the default library category for E-Hentai checks.

## D22 Auto-translate filters (original, superseded where it conflicts with D22 REVISED) (owner, 2026-12-28)
- Auto-translate only for **selected sources** (multi-select in Translation settings; default none).
- **Skip when the content is already in the target language.** Use the source's advertised language
  (`Source.lang`); "all"/multi sources fall back to the next rule or translate.
- **E-Hentai-based sources** expose the gallery's real language in metadata (SY's EH metadata/tags, e.g. language:english,
  translated) → use it per manga, overriding the source language.
- Manual "Translate" in the chapter menu ignores these filters.
- **Done (P3c, feat/sumi 747abab54c..04b1b946b9):** `AutoTranslateFilter.shouldAutoTranslate` compares first BCP-47 subtag;
  the manga hint beats the source language; all/multi/und fall through to the hint; unknown → translate.
  `MangaLanguageHint` reads SY's stored EH metadata (no network). Not yet checked on device.

## D23 Dependency direction (2026-12-28, after I3 review)
- Dependencies point only downward: `cli → sumi-engine → sumi-{runtime,translate,image,koharu,letter,sfx,text}`.
  No crate under `crates/` may depend on `cli`; enforced by a CI `cargo tree` check.
- Library crates never read `sumi.toml` or other global config; they take explicit settings. Only `cli` reads config.
- One pipeline: the CLI (run, TUI, serve) runs on sumi-engine; the old CLI pipeline is deleted (R2/R3).
- **Done (R1, 541be23..43ef52a):** sumi-image, sumi-runtime (`RuntimeSettings`, installed once per process by the host,
  CLI first), sumi-translate (`TranslateSettings` passed explicitly). Guard: `scripts/check-deps.py` in CI on every push/PR.
- Lesson: I3 imported from the CLI crate and it was accepted as a "removal task". Backwards dependencies are rejected
  at review, never deferred.

## D24 OCR routed by script/language (2026-12-28, R3-pre)
- ja → charspot-v2-base (Hayai optional); zh → Paddle PP-OCRv4 rec (kept, moved into the engine; not deleted in R3);
  ko/en → Hayai. Crops use a 4 px margin. Opus = offline zh→en fallback, moved intact to sumi-translate.

## D25 Protocol latency additions approved (owner, 2026-12-28)
- Kept: priority "stream", ?inline small patches, early blocks after detect, optimistic upload (skip HEAD).

## D26 Server stack (2026-12-28, I4)
- sumi-server: axum 0.8 on tokio/hyper; WebP via webp-turbo (pure Rust; libwebp-sys needed cl.exe). Real-server protocol
  tests via `--target`; owner: no accepted gaps – fixtures must use real pages.

## D27 Job id identity (2026-12-28, I4b)
- `engine_version` = sumi-server version + sha256 of a manifest (model file hashes, translate backend + model, source
  digest of sumi-server and its path deps). Any change invalidates cached job ids automatically; no manual bumps.

## D15 No technical debt
- Every shortcut gets a removal task in ROADMAP.md. Pin dependencies. Tests for protocol models, cache
  keys and blacklist logic come before UI.

## D28 Bubble units (E3, 761ad7a)
- One translation unit per bubble paragraph: Koharu Bubble::lettering columns that sit side by side (≥½ height overlap) merge; OCR per column, joined in reading order, translated once, union erased, one plate patch per unit.
- Joined balloons (stacked/offset lobes) stay separate units, each lettered inside its own Koharu room.
- Glyph-sized ink the layout missed inside a bubble is added to the erase mask of the nearest text being erased.
- No artificial delays anywhere: patches stream as soon as each unit finishes; client fades (ImageSwap.SWAP_FADE_MS / PATCH_FADE_MS) only smooth the swap.

## D42 Keep the name "Sumi" despite mangasumi.com (owner, 2026-12-31)
- Found 2026-12-31: mangasumi.com (Rainverse LLC) ships a commercial cloud manga translator called "Sumi" (iOS/iPad/Mac,
  Android since 2026-12-25, browser extensions, web; paid credits, Gemini/Grok/Qwen via OpenRouter). Details in RESEARCH.md.
- Owner decision: keep "Sumi". No rename sweep.
- Lesson: the earlier "name is unused" claim was never verified. Name, trademark and store checks must be run and
  recorded with links before being stated.
- Consequences: say "self-hosted" / "local" next to the name where people could confuse the two (README, release
  notes). Re-check if the project is ever published to an app store or crates.io under this name.


## D43 Custom instructions, capabilities and reasoning (owner, 2026-12-31; research: .references/reports/cr.md)
- Custom instructions: one global field, max 2000 chars, trimmed, at the end of the system prompt behind a guard sentence
  (style and wording only; never ids, block count, target language or reply format). Field options.instructions, part of
  the canonical options (job id). Server default [translate] instructions; explicit "" turns it off. Prompt-taking
  translators only, never Fume/Opus. Clients show it only when /v1/info advertises it for the routed translator.
- Capabilities: profile override > endpoint metadata (OpenRouter, llama-swap, llama.cpp /props, Ollama, LM Studio) >
  preset knowledge > colour-check probe (Test) > unknown (feature hidden). Absent metadata means unknown, never false.
  No bundled LiteLLM map.
- Reasoning: only the standard reasoning_effort, only when known supported; profile setting lowest (default) | off |
  provider; never provider-specific objects on unknown endpoints. The mode is part of the engine identity.
- Every step-down (response format, reasoning field, vision) is persisted per profile in the config, so a rejected call
  shape is never sent again for that profile; it resets when base_url or model changes.

## D44 Page image option (owner, 2026-12-31)
- Optional "send the current page image" (options.vision): current page only, never previous pages; long side 1024 px.
  Off by default and labelled not recommended (Koharu test and MangaVQA found no gain), but allowed. Shown only when the
  routed translator accepts images. Part of the canonical options. Per-bubble crops and VLM OCR rejected.

## D45 Connector onboarding (owner, 2026-12-31)
- sumi serve and the TUI print a pairing QR (address + token) next to the URL/token, plus a line pointing to a PNG of the
  same QR for terminals where it is not legible. Hidden token means no console QR.
- Tachi: a camera icon on the connection fields scans it and fills both fields (still visible and editable), then tests.
- A short guide under the master switch explains the setup and links to the Sumi guide page (one URL constant; repo guide
  until the github.io site exists).
- An Advanced settings switch hides the technical options; those rows carry an Advanced tag. Plain wording elsewhere.
- LAN auto-discovery is out of scope for Tachi. Sumi stays CLI-first; README, guides and site may lean into that.

## D46 Agent-first (owner, 2026-12-31)
- Every Sumi feature must be fully usable by coding agents (pi, Claude Code, Codex, Antigravity...): non-interactive,
  machine-readable, documented. One install path is a prompt the user pastes into their agent. Audit first (AG1).

## D47 Context depth default in Tachi (owner, 2026-12-31)
- The phone sends depth 1 by default. The setting is Advanced-only, with a note that higher values can confuse weaker
  models. Revisit if CD's measurements show a better default.

## D48 C2 A/B result: page image stays "not recommended" (2027-01-01; .references/reports/c2.md)
- Pre-registered gate failed on both translators. Gemma4-12B-MTP: judge net 42.2%, targeted -2 lines. gemini flash-lite:
  judge net 48.4% (52.6% over all 41 inputs), targeted +4 but a names/terms regression. Latency +0.44 s / +0.95 s.
- Exception worth knowing: on pages with OCR errors, flash-lite recovered the right text from the image (judge net
  68.8%, 4 fixes / 0 regressions). No gain on clean OCR. Keep the option, off by default, labelled not recommended.

## D43 amended: reasoning default when capability is unknown (owner, 2027-01-01)
- Unknown reasoning capability: send reasoning_effort "none" first; on a 400/422 naming reasoning, step down
  none -> minimal -> low -> field omitted; the working level is persisted per profile (reset on base_url/model change).
- Known capability: unchanged (lowest listed level; mandatory models untouched). reasoning = "provider" sends nothing.
- Safety net: an empty reply with finish_reason=length counts as a failed step; at "omitted", retry once with more
  max_tokens and log a warning. Reason: C2 found Gemma4 (llama-swap lists no efforts) spent every token on hidden reasoning.

## D49 Language sprint decisions (owner, 2027-01-01; research: .references/reports/ls1.md)
1. OCR by language: PP-OCRv5 rec latin / eslav / korean (Apache-2.0) in the catalogue, with line split; routed like
   ja->charspot, zh->Paddle.
2. D39 amended: the page vote uses the script reported by the routed OCR, not charspot guesses. Latin-only pages count
   as "already target" only when a language check on the text says so. A client-given language always wins.
3. Reading order: LTR for es/fr/pt/ru/ko; ja stays RTL and the ja corpus must stay identical.
4. Prompt names the real source and target; target_lang is implemented or /v1/info stops advertising what is unsupported.
   Local translator Gemma4 or Hy-MT2-7B; offline fallback NLLB-600M int8.
5. Fonts for non-English targets deferred until such a target ships.
6. First commit stops the live ko bug: ko routes to the new OCR; pages whose "ja" text is mostly stray single kana are
   skipped, not translated.
- Order after E9: language run (L1), then B1 build, then Y1.

## D22 amended (T6, owner, 2027-01-01)
- Auto-translate applies per trigger: While reading / After download (pref `pref_translation_auto_translate_triggers`, both
  default, empty = off). Per-manga Default/On/Off still overrides.

## D33 amended (M2, owner, 2027-01-01)
- lite-4g detector = neavo LGLayout/LGTextMask 20270101-v2 (20261229 deleted upstream). textmask orient output unused by design
  (Koharu typography decides vertical); confidence_weighted_argmax overlap implemented. Known v2 limit: wide-neck conjoined
  bubbles can merge (ch101_p018).

## D50 L1 outcomes and low-resource translation (owner, 2027-01-02)
- Latency first: no extra Korean re-read on every kana page; auto Korean misses pages without mixed kana, a given ko
  (Tachi source hint) covers them.
- Target: English only for now (unsupported targets get 400). Other targets are a future goal; English stays default.
- NLLB-600M not shipped. On lite-4g and mobile-8g the default translator is external/online; local Fume is opt-in
  there, so no heavy translate model is required on those tiers.
- Owner also pushes the branches; the orchestrator fetches before pushing.

## CPU defaults (Y1, 2027-01-02)
- Default threads = fastest-cluster cores (all cpuN in sysfs, parked included), capped at 8. CPUs with <= 4 logical cores:
  intra-op spinning off + translate before inpaint. Spinning off is harmful on real big cores (M52 32.4 vs 18.8 s), so
  it is never a blanket change.
