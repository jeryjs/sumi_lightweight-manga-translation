---
name: sumi-maintainer
description: Maintain the sumi manga translator (Rust): build, test, verify output parity, version, changelog, commit and release. Use for any change to this repo.
---

# sumi maintainer

Local manga translation (JA/ZH->EN) in Rust. Package `manga-translate`, lib + binary `sumi`.
Repo: https://github.com/jeryjs/sumi_lightweight-manga-translation

## Workspace layout
The repo root is a Cargo workspace. The CLI crate lives in `cli/` (package `manga-translate`, bin/lib `sumi`); `target/` and `.cargo/` stay at the root. Run cargo commands from the root. Project-level specs for the Sumi engine and the TachiyomiSY translation connector live in `docs/` at the root (start at `docs/README.md`). Shared crates live under `crates/`: `sumi-letter` (typeset + shape + RGB image), `sumi-sfx` (SFX lexicon, measurement, lettering), `sumi-text` (blocks/reading order, prompts), `sumi-image` (PIL resize), `sumi-runtime` (ORT setup, hardware probe, http agent, HF downloader), `sumi-translate` (Fume, Opus-MT, OpenAI-compatible), `sumi-engine` (the only pipeline: layout, OCR routed by language — charspot ja / Paddle zh — inpaint, translate, letter, SFX, GPU queue, and every model spec in `models.rs`), `sumi-server`. The CLI is a front-end to sumi-engine (`cli/src/engine.rs`) and has no model code of its own.

Dependency direction (D23): `cli -> sumi-engine -> sumi-*`. Nothing under `crates/` may depend on `manga-translate` (`python scripts/check-deps.py`, run in CI). Library crates take explicit settings and never read `sumi.toml`: the CLI installs `config::runtime_settings` into sumi-runtime at the top of `main` and passes `config::translate_settings()` to `make_translator`.

## Layout
- `cli/src/`: `main.rs` (clap), `engine.rs` (EngineHost over sumi-engine's GpuQueue), `models.rs`
  (catalog + need per setting over `sumi_engine::models::SPECS`), `config.rs`, `server.rs`.
- `cli/src/tui/` mouse TUI (bare `sumi`) and `sumi config` editor; `cli/src/server.rs` = `sumi serve`.
- `cli/src/config.rs` = `cli/sumi.toml` (no SUMI_* env vars; only HF_TOKEN, GEMINI_API_KEY/GOOGLE_API_KEY, CUDA_PATH, and HOST/PORT for `sumi serve`).
- `cli/src/hardware.rs` cheap probe for defaults. Must never read config (it deadlocked once).
- Gitignored: `cli/models/` (`sumi download-models`), `cli/runtime/` (ORT GPU + cuDNN DLLs), `cli/outputs/`, `cli/sumi.toml`.

## Build and check
```bash
cargo fmt
cargo fmt --all -- --check
cargo clippy --release --workspace --all-targets -- -D warnings   # same flags as CI
cargo test --release --workspace
cargo build --release --locked
python scripts/check-deps.py
```
- Toolchain is pinned in `rust-toolchain.toml`; bump it deliberately, never float on `stable`.
- Windows can't overwrite a running `sumi.exe`: `taskkill //F //IM sumi.exe` before building.
- A release build takes ~40 s; give build commands >= 120 s timeouts.

## Running sumi (agents)
- Run it only through `bg_terminal` with short timeouts (~30 s for the 3 samples). Bare `sumi`
  in a terminal opens the TUI and traps a plain shell.
- Machine output: `sumi --json INPUT...` (NDJSON on stdout, logs on stderr).
  Exit codes: 0 ok, 1 fatal, 2 bad args, 3 some pages failed.
- `sumi doctor` shows hardware, defaults, model and runtime status.

## Verifying changes
- Engine corpus gate (any pipeline, performance or refactor change): the 15-page ja corpus
  (`cli/samples/` 3 pages + 12 `p0b2/samples/final/device` pages, `sumi --json --meta --lang ja --backend local`)
  must have 0 failures and a median s/page not worse than R2's 1.64 s (R3: 1.13 s), timed only
  when `nvidia-smi` shows an idle GPU. zh changes: the 8 r3-pre pages, 0 failures, OCR text unchanged.
- Lettering or visual work: write small JPEG previews (PIL, about 520 px wide) and look at them.
  Never open full-size PNGs. Check every sample page, not just the one you changed for.
- `--meta` writes per-block JSON (font_size, lines, shape traced/oval) for quick diagnosis.
- `-v` prints raw stage timings and fallback reasons.

## Versioning (strict SemVer)
- Patch = fixes only. Minor = new features or behaviour changes. Major is not planned.
- CI- or docs-only changes get no version bump.
- Every release: bump `cli/Cargo.toml`, add a `## [X.Y.Z] - YYYY-MM-DD` section to `cli/CHANGELOG.md`
  (Keep a Changelog: Added / Changed / Fixed / Removed; short, human, user-facing), and update
  the compare links at the bottom. Unreleased work goes under `## [Unreleased]`.

## Commits
- One short, casual line with a prefix (`feat:`, `fix:`, `perf:`, `refactor:`, `ci:`, `docs:`, `chore:`), no body,
  no bullet lists, no version numbers. Example: `perf: load models in parallel, startup 4.2s -> 1.8s`.
- Only claim checks in a commit that actually ran on the committed code.

## Releasing
```bash
git tag -s vX.Y.Z -m vX.Y.Z      # tags are signed (tag.gpgSign)
git push origin vX.Y.Z
```
- `.github/workflows/release.yml` (one job): checks the tag matches `cli/Cargo.toml` and has a
  CHANGELOG section, then clippy, tests, build, then zips `sumi.exe` + fonts and publishes a GitHub
  Release with the CHANGELOG section as notes.
- A manual run (`gh workflow run release.yml --ref main`) only checks and never publishes.
- Watch it with `gh run watch <id> --exit-status` in `bg_terminal`, then `gh release view vX.Y.Z`.

## Gotchas
- `cargo fmt` reformats code, so exact-text patches written before it ran stop matching.
  Re-read the file or use the edit tool.
- Files are CRLF after git checkouts; normalise before string matching in scripts.
- Don't pass `device_id` to the ORT CUDA provider (spurious ANSI warning).
- More CPU threads per model is slower on the dev laptop; keep `[runtime] threads = 0`.
- Running two sumi processes in parallel was ~2.5x slower and filled 12 GB VRAM. Parallel jobs are an open question.

## Roadmap ideas
- SFX: curved paths and a choice of SFX fonts (angle, size, position, colour, outline done in 0.4.0).
- Overlap the next page's CPU stages with the current page's GPU stages.
