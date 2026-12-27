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
| pipeline | detect → OCR → translate → glyph masks → SFX → inpaint → letter |

## What it does

- **Dialogue** — RT-DETR text/bubble detector, manga-ocr (batched int8), Fume page-context
  translator (local ONNX) or any OpenAI-compatible LLM, word-level lettering that never breaks
  words, binary-search font fit, ink colour picked from the cleaned background.
- **Painted SFX (the moat)** — Moji RF-DETR `sfx` class → Koharu text/bubble filter → Baberu
  OCR → curated 235-entry SFX lexicon (or LLM) → Bangers lettering with outline, balanced
  2-line layout and 90° rotation for vertical SFX.
- **Detail-preserving text removal** — Koharu glyph masks erase only text pixels inside each
  translated block; LaMa-manga inpaints; artwork behind free text survives.
- **Reading order** — top-to-bottom, right-to-left with row detection.
- **Swappable translator** — `--backend openai` uses any OpenAI-compatible `/chat/completions`
  endpoint configured under `[translate]` in `sumi.toml`; `local` (default) is fully offline.

## Layout

```
Cargo.toml, Cargo.lock, rust-toolchain.toml
src/                  crate `sumi`: one module per stage (+ pipeline.rs, models.rs, main.rs)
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
target/release/sumi download-models   # fetches the 7 model repos (~1.2 GB) into models/
target/release/sumi samples/*.jpg -o outputs
```

Optional: `cp sumi.toml.example sumi.toml` to configure paths, device, GPU cap or a translator
endpoint (see [Configuration](#configuration-sumitoml)).

Per page it writes `<stem>-translated.png`, `<stem>.json` (blocks: kind, boxes, OCR text +
confidence, translation, typeset fit; devices; timings) and `<stem>-01-detect.png`,
`-02-mask.png`, `-03-clean.png` (unless `--no-debug`).

### Flags

```
sumi [--config FILE] INPUT... [-o OUTDIR] [--backend local|openai] [--conf 0.30]
     [--no-uppercase] [--no-debug] [--device auto|cuda|cpu] [--min-ocr-conf 0.5]
     [--no-sfx] [--sfx-conf 0.25] [--no-layout-mask] [--verbose]
sumi download-models [KEY...]    # detector, ocr, inpaint, translate, moji-detect, baberu-ocr, koharu-layout
```

### Configuration (`sumi.toml`)

There are no sumi-specific environment variables (only the standard `HF_TOKEN` and `CUDA_PATH`):
an optional `sumi.toml` at the project root (or any file
passed with `--config FILE`) holds the overrides. Every field is optional, missing files or
fields fall back to the defaults, and CLI flags win over the file. Start from
`sumi.toml.example` (the real `sumi.toml` is gitignored so it can hold API keys):

```toml
[paths]
# root = "Y:/manga"        # project root (models/, assets/, runtime/)
# ort_dylib = "..."        # default: <root>/runtime/ort/onnxruntime.dll
# cudnn_bin = "..."        # default: <root>/runtime/nvidia/cudnn/bin
# hf_token = "hf_..."      # gated/private model repos (download-models); falls back to $HF_TOKEN

[runtime]
device = "auto"            # auto | cuda | cpu          (--device overrides)
gpu_mem_mb = 0             # CUDA arena cap in MiB; 0 = no cap
verbose = false            # model load time, raw timings, non-fatal errors  (--verbose overrides)

[translate]
backend = "local"          # local (Fume ONNX) | openai (OpenAI-compatible endpoint)
base_url = "https://api.openai.com/v1"
api_key = ""
model = "gpt-4o-mini"
```

Unknown keys and invalid values are rejected with a clear error. The only environment variable
still read is NVIDIA's standard `CUDA_PATH` (fallback: `C:/Program Files/NVIDIA GPU Computing
Toolkit/CUDA`) to locate the CUDA Toolkit.

## Models & runtime DLLs

Models are free public ONNX exports from Hugging Face — see the table in `src/models.rs`
(`detector`, `ocr`, `inpaint`, `translate`, `moji-detect`, `baberu-ocr`, `koharu-layout`).
`sumi download-models` lists each repo, skips files already present with the right size and
streams the rest.

GPU runtime DLLs live under `runtime/` (gitignored):

| path | what |
|---|---|
| `runtime/ort/onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `onnxruntime_providers_cuda.dll` | ONNX Runtime GPU 1.32 (loaded dynamically via `ort` `load-dynamic`) |
| `runtime/nvidia/cudnn/bin/*.dll` | cuDNN 9 |
| `runtime/nvidia/cu13/bin/x86_64/*.dll` | cuBLAS, NVRTC (CUDA 13 wheel layout) |
| CUDA Toolkit `bin/x64` | `cudart64_13.dll` etc. (found via `CUDA_PATH` or `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA`) |

`--device auto` (default) puts inpaint, translate and layout-mask on CUDA when available and
keeps detect / OCR / Moji / Baberu on CPU; `--device cpu` needs only `runtime/ort/onnxruntime.dll`.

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

- Models: ogkalu (detector, manga-ocr, LaMa), fumetodev (Fume), adambarbato (Moji Detect),
  genshiai-daichi (Baberu OCR), erdeneetemp (Koharu layout) — repos listed in `src/models.rs`.
- Fonts: Anime Ace (`assets/fonts/anime_ace.ttf`) for dialogue; Bangers (SIL OFL,
  `assets/fonts/Bangers-OFL.txt`) for SFX.
- Code: MIT (`LICENSE`).
