# manga-translate-lab

Local, light, fast manga page translator lab (JP/CN/KR -> EN, in-place lettering).
Reference inputs: `inputs/` (3 pages). Cloud baseline: `baseline/` + `notes/BASELINE-REPORT.md`.
Custom ONNX pipeline: `pipeline/` + `notes/PIPELINE-MVP.md`.

```bash
.venv/Scripts/python -m pipeline.download_models   # ~760 MB into models/
.venv/Scripts/python -m pipeline.cli inputs/page01-sailormoon.jpg -o outputs
```
