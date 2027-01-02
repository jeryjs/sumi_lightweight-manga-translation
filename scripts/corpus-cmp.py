#!/usr/bin/env python3
"""Corpus gate: the engine's per-page blocks (boxes, OCR text, translations) of two corpus runs
must be identical. Compares every <page>.json of DIR_A (summary.json excluded) with DIR_B.

    python scripts/corpus-cmp.py BASE_DIR NEW_DIR      # exit 0 = identical, 1 = differences

Run it after any refactor that must not change output (e.g. the 15-page gpu-8g gate produced
by `cargo run --release -p sumi-engine --example corpus`).
"""

import glob
import json
import os
import sys


def blocks(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("blocks")


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    a, b = argv[1], argv[2]
    same = diff = 0
    for f in sorted(glob.glob(os.path.join(a, "*.json"))):
        n = os.path.basename(f)
        if n == "summary.json":
            continue
        g = os.path.join(b, n)
        if not os.path.exists(g):
            print("MISSING", n)
            diff += 1
            continue
        if blocks(f) == blocks(g):
            same += 1
        else:
            diff += 1
            print("DIFF", n)
    print("identical", same, "different", diff)
    if same + diff == 0:
        print("no page JSON in", a, file=sys.stderr)
        return 2
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
