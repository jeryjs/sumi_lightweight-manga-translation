# Local manga translation pipeline — `sumi`

`sumi` (墨, "ink") is a fast, fully local manga page translator (JP → EN) that rewrites a page
in place: find the dialogue and the painted sound effects, read them, translate, erase the
original text with glyph-level inpainting that keeps the artwork, and letter the English back
in — dialogue in Anime Ace, SFX in Bangers display lettering (rotated for vertical SFX).

Native Rust + ONNX Runtime (CPU or CUDA), ~1.2 GB of free models, ≈3–4 s per page on an
RTX 5070 Ti Laptop with SFX + glyph masks on (≈1.4 s without them).

| | |
|---|---|
| executable | `sumi` |
| library crate | `sumi` |
| Cargo package | `manga-translate` (descriptive project name: local manga translation pipeline) |
| pipeline | sumi-engine: layout → OCR → translate → inpaint → letter → SFX |

## What it does

- **Dialogue** — sumi-engine: Koharu layout-highres (text, bubbles, SFX, glyph masks), OCR routed
  by language (charspot-v2 for Japanese, PaddleOCR PP-OCRv4 for Chinese), Fume page-context translator
  (local ONNX; Opus-MT for Chinese) or any OpenAI-compatible LLM, word-level lettering.
- **Painted SFX** — layout `sfx` blocks → curated SFX lexicon / romaji fallback (or LLM) → Bangers
  lettering with measured angle, size and colour.
- **Detail-preserving text removal** — glyph masks + LaMa-manga (whole page, or int8 when VRAM is tight).
- **Reading order** — top-to-bottom, right-to-left with row detection.
- **Swappable translator** — `--backend openai` uses any OpenAI-compatible `/chat/completions`
  endpoint configured under `[translate]` in `sumi.toml`; `local` (default) is fully offline.

## Layout

```
Cargo.toml, Cargo.lock, rust-toolchain.toml
src/                  crate `sumi`: engine front-end (engine.rs), models.rs, config.rs, server.rs, tui/
examples/             stage probes + bench_pages.rs (self-contained benchmark)
assets/fonts/         Anime Ace (dialogue), Bangers + OFL licence (SFX)
samples/              the three reference pages (page01..03)
docs/                 PIPELINE-MVP.md (architecture & known gaps), BENCH.md (benchmark + parity
                      report), BASELINE-REPORT.md (cloud baseline research), previews/, baseline/
models/               ONNX weights (gitignored; `sumi download-models`)
runtime/              ONNX Runtime + CUDA/cuDNN DLLs (gitignored, see below)
outputs/              translated pages, JSON + debug artifacts (gitignored)
```

## Quick start

```bash
cargo build --release                 # -> target/release/sumi(.exe)
target/release/sumi download-models   # fetches the model stack (~1.2 GB) into models/
target/release/sumi                   # opens the TUI
```

## TUI

Just run `sumi`. Drop pages or a chapter folder on the left pane (or click to browse), pick
an output folder on the right, adjust device / backend / stages / thresholds, then hit
**Translate** or press **Ctrl+Enter**. Mouse works everywhere; keys: `o` files, `f` folder,
`d` output, `s` start/stop API server, `t` cycle theme, `Esc` cancel, `q` quit.

`sumi config` edits `sumi.toml` in the same style (Ctrl+S saves).

## CLI

```
sumi INPUT... [-o OUTDIR]          # files or folders (searched recursively)
     [--lang ja|zh] [--device auto|cuda|cpu] [--backend local|openai]
     [--conf 0.30] [--sfx-conf 0.25] [--min-ocr-conf 0.5]
     [--no-sfx] [--no-layout-mask] [--no-uppercase]
     [--debug] [--meta] [--json] [--theme NAME] [--config FILE] [-v]
sumi tui [INPUT...]                # TUI with pages pre-loaded
sumi config                        # edit sumi.toml
sumi serve [--host 0.0.0.0] [--port 5031] # protocol v1 server; env HOST / PORT, or [serve] in sumi.toml
sumi download-models [KEY...]
```

By default each page produces only `<name>-translated.png`. `--debug` adds the
detect/mask/clean images, `--meta` adds `<name>.json`.

### For scripts and agents

`--json` prints one JSON object per page on stdout (logs go to stderr), then a summary line:

```json
{"ok":true,"secs":2.3,"page":{"output":"...","blocks":[...]}}
{"ok":false,"input":"bad.jpg","error":"..."}
{"done":true,"ok":1,"failed":1,"secs":4.1,"out_dir":"outputs"}
```

Exit codes: `0` ok, `1` fatal error, `2` bad arguments, `3` some pages failed.

### Protocol v1 server (`sumi serve`)

`sumi serve` runs the Sumi protocol v1 server (the API the Tachiyomi connector talks to; spec in
`protocol/`). Models load once; jobs share one GPU queue. `sumi serve --help` lists every flag
(`--tier auto|gpu-8g|gpu-4g|cpu-16g|mobile-8g|lite-4g`, `--backend`, `--no-gpu`, `--data-dir`, ...).

Listen address: host and port each come from `--host` / `--port`, else env `HOST` / `PORT`, else
`[serve]` in `sumi.toml`, else `0.0.0.0:5031`; the result and its source are printed at start
(`sumi serve bind: 0.0.0.0:5031 (host: default, port: env PORT)`). An invalid `HOST` / `PORT` is an
error. Every request needs `Authorization: Bearer <token>`: `--token` / `--token-file`, else a
generated `sumi-<random>` token saved in `DATA_DIR/token`, reused on later starts and printed at start.

```bash
curl -H "Authorization: Bearer $TOKEN" localhost:5031/v1/info
```

## Configuration (`sumi.toml`)

Optional, at the project root or via `--config`. CLI flags win. Start from
`sumi.toml.example` (the real file is gitignored so it can hold API keys):

```toml
[paths]
# root, ort_dylib, cudnn_bin
# hf_token = "hf_..."     # falls back to $HF_TOKEN

[runtime]
device = "auto"           # auto | cuda | cpu
gpu_mem_mb = 0            # CUDA arena cap, 0 = none
threads = 0               # CPU threads per model, 0 = tuned defaults
verbose = false

[translate]
backend = "local"         # local (Fume) | openai (any OpenAI-compatible endpoint)
base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
api_key = ""              # empty: uses $GEMINI_API_KEY / $GOOGLE_API_KEY
model = "gemini-3.5-flash-lite"

[output]
debug = false
meta = false

[ui]
theme = "system"          # system | ai | matcha | sakura | sumi

[serve]
# host = "0.0.0.0"        # sumi serve; --host and env HOST win
# port = 5031             # --port and env PORT win
```

Only standard env vars are read: `HF_TOKEN`, NVIDIA's `CUDA_PATH`, and `HOST` / `PORT` for `sumi serve`.

## Models & runtime DLLs

Models are free public ONNX exports from Hugging Face — specs in `crates/sumi-engine/src/models.rs`
(`layout-highres`, `ocr-charspot-base`, `ocr-charspot-small`, `inpaint-lama`, `inpaint-lama-int8`,
`translate`, `zh-ocr`, `zh-translate`).
`sumi download-models` lists each repo, skips files already present with the right size and
streams the rest.

GPU runtime DLLs live under `runtime/` (gitignored):

| path | what |
|---|---|
| `runtime/ort/onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `onnxruntime_providers_cuda.dll` | ONNX Runtime GPU 1.32 (loaded dynamically via `ort` `load-dynamic`) |
| `runtime/nvidia/cudnn/bin/*.dll` | cuDNN 9 |
| `runtime/nvidia/cu13/bin/x86_64/*.dll` | cuBLAS, NVRTC (CUDA 13 wheel layout) |
| CUDA Toolkit `bin/x64` | `cudart64_13.dll` etc. (found via `CUDA_PATH` or `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA`) |

`--device auto` (default) puts every engine stage on CUDA when available (zh Paddle OCR stays on
CPU); `--device cpu` needs only `runtime/ort/onnxruntime.dll`.

## Build notes (Windows)

- Requires Rust stable ≥ 1.92 (`rust-toolchain.toml`) and the MSVC toolchain.
- Git for Windows ships a GNU `link.exe` that shadows MSVC's linker, so `.cargo/config.toml`
  (gitignored, machine-specific) pins the MSVC linker and Windows SDK lib directories:

```toml
[target.x86_64-pc-windows-msvc]
linker = "C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.51.36231/bin/Hostx64/x64/link.exe"
rustflags = ["-L", "C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.51.36231/lib/x64",
             "-L", "C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/um/x64",
             "-L", "C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/ucrt/x64"]
```

## Development

```bash
cargo test --release --lib                              # unit tests
cargo clippy --release --lib --bins --examples
cargo run --release --example bench_pages -- --runs 3   # pipeline benchmark (add --fast)
cargo run --release --example dev_detect                # stage probes (dev_ocr, dev_fume, ...)
```

## Performance

RTX 5070 Ti Laptop (CUDA 13.5, cuDNN 9), 3 reference pages, models loaded once: about
**3.9–4.6 s/page** full pipeline (~1.7 s layout mask, ~1.0 s SFX, ~0.5 s OCR, ~0.4 s translate,
~0.2 s inpaint, ~0.1 s detect, ~0.004 s lettering); **~1.4 s/page** with
`--no-sfx --no-layout-mask --no-debug`; ~4.7 s model load; ~1.9 GB VRAM; peak working set
~3.5 GB. See `docs/BENCH.md` for the Python-vs-Rust comparison and parity report.

## Known gaps

See `docs/PIPELINE-MVP.md` → "Known gaps / next iterations" (stylised SFX OCR, oval-bubble
overflow, low-resolution OCR, CN/KR OCR models, …).

## Credits

- Models: perennialtech (Koharu layout-highres ONNX), muscgab (charspot-v2), ogkalu / Liiesl (LaMa manga),
  fumetodev (Fume), RapidOCR (PaddleOCR v4), Helsinki-NLP via Xenova (Opus-MT) — repos in
  `crates/sumi-engine/src/models.rs`.
- Fonts: Anime Ace (`assets/fonts/anime_ace.ttf`) for dialogue; Bangers (SIL OFL,
  `assets/fonts/Bangers-OFL.txt`) for SFX.
- Code: MIT (`LICENSE`).
