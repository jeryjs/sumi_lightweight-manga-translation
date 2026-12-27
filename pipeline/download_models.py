"""Download the light ONNX model stack for the manga-translate-lab pipeline.

Sources (all free, small, ONNX-exported):
  detection   ogkalu/comic-text-and-bubble-detector   RT-DETR-v2 r50vd, 3 classes: 0 bubble, 1 text_bubble, 2 text_free
  ocr         ogkalu/manga-ocr-onnx                   manga-ocr int8 encoder/decoder (~117 MB)
  inpainting  ogkalu/lama-manga-onnx-dynamic          LaMa fine-tuned for anime/manga (~206 MB)
  translate   fumetodev/fumetotranslate-manga-ja-translator  JP->EN page-context translator, int8 (~448 MB)

Usage:  .venv/Scripts/python -m pipeline.download_models
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

SPECS = {
    "detector": dict(
        repo="ogkalu/comic-text-and-bubble-detector",
        local="detector",
        allow=["detector-v4-s_int8.onnx"],
    ),
    "ocr": dict(
        repo="ogkalu/manga-ocr-onnx",
        local="ocr-manga",
        allow=["encoder_model_int8.onnx", "decoder_model_int8.onnx", "vocab.txt"],
    ),
    "inpaint": dict(
        repo="ogkalu/lama-manga-onnx-dynamic",
        local="inpaint-lama",
        allow=["lama-manga-dynamic.onnx"],
    ),
    "translate": dict(
        repo="fumetodev/fumetotranslate-manga-ja-translator",
        local="fume-translate",
        allow=["int8/*", "run.py", "config.json"],
    ),
}


def ensure_all(only: list[str] | None = None, verbose: bool = True) -> None:
    from huggingface_hub import snapshot_download

    for key, spec in SPECS.items():
        if only and key not in only:
            continue
        dest = MODELS / spec["local"]
        if verbose:
            print(f"[download] {key}: {spec['repo']} -> {dest}")
        snapshot_download(
            repo_id=spec["repo"],
            local_dir=str(dest),
            allow_patterns=spec["allow"],
        )
        if verbose:
            print(f"[download] {key}: done")


if __name__ == "__main__":
    only = sys.argv[1:] or None
    ensure_all(only)
