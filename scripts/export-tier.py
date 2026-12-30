"""Reproduce Sumi's own koharu-layout-highres re-exports (h1272 cpu-16g, h1032, h792 mobile-8g).

usage: python scripts/export-tier.py <side> <koharu-highres.safetensors> <models_dir>

<side> is any model with an export entry in model-catalog.toml (sides, files and sha256 are read from there,
so the catalogue is the single source of truth). Pipeline: export-layout.py main --dynamo (opset 23) ->
layout_rewrite_attention.py (std Attention -> fp16 com.microsoft.MultiHeadAttention, exact parity at 1920);
export-layout.py head -> layout_fp16_head.py. Toolchain pinned in scripts/requirements-export.txt (torch 2.16,
rfdetr 1.12.1); with these pins the export is byte-deterministic across machines/venvs (node stack traces are
stripped), and h792 matches its spec byte-for-byte.
The h1272/h1032 main graphs in the spec were exported with the pre-2.16 toolchain and differ in graph structure
(now h1032 c1f358fd..., h1272 db15dab4...) with identical outputs: max |diff| 0.0 on ORT CPU and identical 15-page
corpus PNGs + block JSON (.references/reports/export-fix.md). Their mask heads match byte-for-byte.
Source weights sha256 03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255.
Writes <models_dir>/<dir>/ and compares sha256 with the catalogue.
"""
import hashlib, os, subprocess, sys, tempfile, tomllib

SRC = "03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255"
HERE = os.path.dirname(os.path.abspath(__file__))
CATALOG = os.path.join(HERE, "..", "model-catalog.toml")
# Spec main graphs made with the pre-2.16 toolchain (see docstring): a DIFF there is expected.
LEGACY_MAIN = {"1272", "1032"}


def specs():
    """{side: (dir, [(file, sha256), ...], source_sha256)} for catalogue models with an export entry."""
    with open(CATALOG, "rb") as f:
        cat = tomllib.load(f)
    out = {}
    for m in cat["model"]:
        e = m.get("export")
        if e:
            out[str(e["side"])] = (m["dir"], [(x["path"], x["sha256"]) for x in m["files"]], e["source_sha256"])
    return out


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
    ref = specs()
    if res not in ref:
        raise SystemExit(f"side must be one of {', '.join(sorted(ref, key=int))} (export entries in model-catalog.toml)")
    folder, files, src = ref[res]
    if src != SRC or sha(weights) != SRC:
        raise SystemExit("source weights hash mismatch")
    dst = os.path.join(models, folder)
    os.makedirs(dst, exist_ok=True)
    (main_name, _), (head_name, _) = files
    with tempfile.TemporaryDirectory() as t:
        main_raw, head_raw = os.path.join(t, "main.onnx"), os.path.join(t, "head.onnx")
        run(os.path.join(HERE, "export-layout.py"), "main", weights, "1920", res, main_raw, "--dynamo")
        run(os.path.join(HERE, "layout_rewrite_attention.py"), main_raw, os.path.join(dst, main_name))
        run(os.path.join(HERE, "export-layout.py"), "head", weights, "1920", res, head_raw)
        run(os.path.join(HERE, "layout_fp16_head.py"), head_raw, os.path.join(dst, head_name))
    bad = []
    for name, want in files:
        got = sha(os.path.join(dst, name))
        print(("OK  " if got == want else "DIFF"), name, got)
        if got != want:
            bad.append(name)
    if bad == [main_name] and res in LEGACY_MAIN:
        print("note: main-graph DIFF vs the pre-2.16 spec export is expected (see docstring); accept it only after "
              "max |diff| 0.0 vs the spec file on ORT CPU plus identical 15-page corpus blocks")
    elif bad:
        raise SystemExit(f"sha256 mismatch vs model-catalog.toml: {', '.join(bad)}")


if __name__ == "__main__":
    main()