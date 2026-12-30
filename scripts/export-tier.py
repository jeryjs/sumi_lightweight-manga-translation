"""D33/E4: reproduce Sumi's own koharu-layout-highres re-exports (h1272, h1032).

usage: python scripts/export-tier.py <1272|1032> <koharu-highres.safetensors> <models_dir>

Pipeline (X2, RESEARCH.md): export-layout.py main --dynamo (opset 23) -> layout_rewrite_attention.py
(std Attention -> fp16 com.microsoft.MultiHeadAttention, exact parity at 1920) ; export-layout.py head
-> layout_fp16_head.py. Toolchain pinned in scripts/requirements-export.txt (torch 2.16, rfdetr 1.12.1).
With these pins the export is byte-deterministic across machines/venvs (node stack traces are stripped). The mask
heads match the reference byte-for-byte; the main graphs were exported with the pre-2.16 toolchain and differ in
graph structure (h1032 c1f358fd..., h1272 db15dab4... now), with outputs identical: max |diff| 0.0 on ORT CPU and
identical 15-page corpus PNGs + block JSON (.references/reports/export-fix.md).
Source weights sha256 03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255.
Writes <models_dir>/layout-h<res>/ and compares sha256 with the reference export (models.rs LocalExport).
"""
import hashlib, os, subprocess, sys, tempfile

SRC = "03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255"
REF = {
    "1272": {"layout-h1272.onnx": "6114a75a739fa9d1d80ec4fd17837d956cd5016f3951f0b441ae417a96446c31",
             "layout-h1272-mask-head-fp16.onnx": "865c88174725f5464be05b0b606973b394c669344929edfb87fe93d975e22ad4"},
    "1032": {"layout-h1032.onnx": "b82b062b49e3bdc3e2baa55cb204894bb0e154f80dfc028fb5ae3013bf22c09b",
             "layout-h1032-mask-head-fp16.onnx": "5ffcd5186821101dcbd4dcd0515904bd7247c1816b9393f11e09a5bd7e8caa4c"},
}
HERE = os.path.dirname(os.path.abspath(__file__))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(*a):
    print("+", " ".join(a), flush=True)
    subprocess.run([sys.executable, *a], check=True)


def main():
    res, weights, models = sys.argv[1], sys.argv[2], sys.argv[3]
    if res not in REF:
        raise SystemExit("res must be 1272 or 1032 (multiples of 24, D33)")
    if sha(weights) != SRC:
        raise SystemExit("source weights hash mismatch")
    dst = os.path.join(models, f"layout-h{res}")
    os.makedirs(dst, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        main_raw, head_raw = os.path.join(t, "main.onnx"), os.path.join(t, "head.onnx")
        run(os.path.join(HERE, "export-layout.py"), "main", weights, "1920", res, main_raw, "--dynamo")
        run(os.path.join(HERE, "layout_rewrite_attention.py"), main_raw, os.path.join(dst, f"layout-h{res}.onnx"))
        run(os.path.join(HERE, "export-layout.py"), "head", weights, "1920", res, head_raw)
        run(os.path.join(HERE, "layout_fp16_head.py"), head_raw, os.path.join(dst, f"layout-h{res}-mask-head-fp16.onnx"))
    bad = 0
    for name, want in REF[res].items():
        got = sha(os.path.join(dst, name))
        print(("OK  " if got == want else "DIFF"), name, got)
        bad += got != want
    if bad:
        print("note: a main-graph DIFF vs the pre-2.16 reference is expected (see docstring); accept it only after "
              "max |diff| 0.0 vs the reference on ORT CPU plus identical 15-page corpus blocks")


if __name__ == "__main__":
    main()
