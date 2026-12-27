"""CLI entry: python -m pipeline.cli INPUT... -o OUTDIR [--backend local|openai] [--no-debug]

Models are loaded once and reused across all input pages.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .detect import Detector
from .detect_moji import MojiDetector
from .inpaint import LaMaInpainter
from .layout_mask import KoharuLayout
from .ocr import MangaOCR
from .ocr_baberu import BaberuOCR
from .pipeline import process_page
from .translate import make_translator

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Local light manga translation pipeline (JP->EN)")
    ap.add_argument("inputs", nargs="+", help="input page images")
    ap.add_argument("-o", "--out", default=str(ROOT / "outputs"), help="output directory")
    ap.add_argument("--backend", choices=["local", "openai"], default="local",
                    help="translation backend: local fume translator (default) or any OpenAI-compatible endpoint")
    ap.add_argument("--conf", type=float, default=0.30, help="detector confidence threshold")
    ap.add_argument("--no-uppercase", action="store_true", help="keep translation casing instead of ALL CAPS comic style")
    ap.add_argument("--no-debug", action="store_true", help="skip debug artifacts (detect/mask/clean plate)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="onnxruntime device: auto (CUDA if available), cuda, or cpu (default auto)")
    ap.add_argument("--min-ocr-conf", type=float, default=0.5,
                    help="drop blocks whose mean OCR token probability is below this (default 0.5)")
    ap.add_argument("--no-sfx", action="store_true",
                    help="disable SFX (onomatopoeia) detection, translation and lettering")
    ap.add_argument("--sfx-conf", type=float, default=0.25,
                    help="Moji SFX detector confidence threshold (default 0.25)")
    ap.add_argument("--no-layout-mask", action="store_true",
                    help="disable Koharu glyph masks (fall back to rectangle inpaint masks)")
    args = ap.parse_args(argv)

    detector = Detector(device=args.device)
    ocr = MangaOCR(device=args.device)
    inpainter = LaMaInpainter(device=args.device)
    translator = make_translator(args.backend, device=args.device)
    moji = None if args.no_sfx else MojiDetector(device=args.device)
    sfx_ocr = None if args.no_sfx else BaberuOCR(device=args.device)
    layout = None
    if not args.no_layout_mask and KoharuLayout.available():
        layout = KoharuLayout(device=args.device)
    print(f"device[{args.device}]: detect={detector.device} ocr={ocr.device} "
          f"inpaint={inpainter.device} translate={getattr(translator, 'device', 'api')} "
          f"layout={getattr(layout, 'device', None)} moji={getattr(moji, 'device', None)} "
          f"sfx_ocr={getattr(sfx_ocr, 'device', None)}")

    for inp in args.inputs:
        t0 = time.time()
        info = process_page(
            inp, args.out, debug=not args.no_debug, backend=args.backend,
            conf=args.conf, uppercase=not args.no_uppercase,
            detector=detector, ocr=ocr, inpainter=inpainter, translator=translator,
            device=args.device, min_ocr_conf=args.min_ocr_conf,
            sfx=not args.no_sfx, sfx_conf=args.sfx_conf,
            moji=moji, sfx_ocr=sfx_ocr,
            layout_mask=not args.no_layout_mask, layout=layout,
        )
        dt = time.time() - t0
        print(f"\n=== {Path(inp).name} -> {info['output']}  ({dt:.1f}s, {info['size'][0]}x{info['size'][1]})")
        print("   timings:", info["timings_s"])
        for i, b in enumerate(info["blocks"]):
            if b["text"]:
                print(f"   #{i:<2} [{b['kind']:6}] {b['text']!r} -> {b['translation']!r}")
            else:
                print(f"   #{i:<2} [{b['kind']:6}] (skipped: no japanese text)")
    print("\nJSON:", args.out)


if __name__ == "__main__":
    main()
