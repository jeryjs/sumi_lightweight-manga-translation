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
