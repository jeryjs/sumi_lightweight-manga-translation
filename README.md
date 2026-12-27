# manga-translate-lab

Local, light, fast manga page translator lab (JP/CN/KR -> EN, in-place lettering).
Reference inputs: `inputs/` (3 pages). Cloud baseline: `baseline/` + `notes/BASELINE-REPORT.md`.
Custom ONNX pipeline: `pipeline/` + `notes/PIPELINE-MVP.md`.

```bash
.venv/Scripts/python -m pipeline.download_models   # ~760 MB into models/
.venv/Scripts/python -m pipeline.cli inputs/page01-sailormoon.jpg -o outputs
# GPU (RTX): onnxruntime-gpu in the venv -> auto uses CUDA for inpaint+translate (~3x faster)
#   --device auto (default) | cuda | cpu   (env: MT_DEVICE, MT_GPU_MEM_MB)
# SFX lettering + glyph-level text removal are ON by default:
#   --no-sfx, --sfx-conf 0.25, --no-layout-mask, --min-ocr-conf 0.5
```

## Rust rewrite (`rust/`, binary `manga-rs`)

Same models, same ORT/CUDA DLLs, same CLI flags and JSON output — native and ~5-10% faster
end-to-end (lettering ~20-50x faster, model load ~0.7 s faster, ~5% less peak memory; the
rest is GPU inference identical on both sides). Output JSON matches the Python reference
exactly on the 3 reference pages. See `rust/README.md` (build, usage, module map) and
`notes/BENCH.md` (benchmarks + parity report).

```bash
cd rust && cargo build --release
./rust/target/release/manga-rs.exe inputs/*.jpg -o outputs-rs
```
