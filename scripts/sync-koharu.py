#!/usr/bin/env python3
"""Sync the vendored Koharu pure files into crates/sumi-koharu.

    scripts/sync-koharu.py [COMMIT] [--check]

COMMIT defaults to the hash in crates/sumi-koharu/KOHARU_COMMIT. `main` /
`HEAD` / `origin/main` resolve the current remote main HEAD.

The script:
  1. fetches COMMIT from https://github.com/koharu-rs/koharu.git into
     %TEMP%/sumi-research/sync-koharu/ (never inside the repo),
  2. extracts the listed pure files and copies them byte-identically into
     crates/sumi-koharu/upstream/,
  3. applies every crates/sumi-koharu/patches/*.patch to a scratch copy and
     fails loudly if a patch does not apply,
  4. writes the patched files into crates/sumi-koharu/src/,
  5. runs `cargo test -p sumi-koharu` (unless --check).

--check does steps 1-4 in scratch and reports the diff sizes without touching
the repo or running cargo.
"""

from __future__ import annotations

import argparse
import difflib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

KOHARU_URL = "https://github.com/koharu-rs/koharu.git"
REPO = Path(__file__).resolve().parents[1]
CRATE = REPO / "crates" / "sumi-koharu"
UPSTREAM = CRATE / "upstream"
PATCHES = CRATE / "patches"
PIN_FILE = CRATE / "KOHARU_COMMIT"

# Koharu repo path -> sumi-koharu src path. Everything else is copied to the
# same path under upstream/.
FILES = {
    "crates/koharu-ml/src/koharu_layout_highres/config.rs": "src/koharu_layout_highres/config.rs",
    "crates/koharu-ml/src/koharu_layout_highres/layout.rs": "src/koharu_layout_highres/layout.rs",
    "crates/koharu-ml/src/koharu_layout_highres/measure.rs": "src/koharu_layout_highres/measure.rs",
    "crates/koharu-ml/src/koharu_layout_highres/order.rs": "src/koharu_layout_highres/order.rs",
    "crates/koharu-ml/src/koharu_layout_highres/outlined.rs": "src/koharu_layout_highres/outlined.rs",
    "crates/koharu-ml/src/koharu_layout_highres/rooms.rs": "src/koharu_layout_highres/rooms.rs",
    "crates/koharu-ml/src/koharu_layout_highres/suppress.rs": "src/koharu_layout_highres/suppress.rs",
    "crates/koharu-leptonica/src/lib.rs": "src/koharu_leptonica/mod.rs",
    "crates/koharu-leptonica/src/binarize.rs": "src/koharu_leptonica/binarize.rs",
    "crates/koharu-leptonica/src/colorseg.rs": "src/koharu_leptonica/colorseg.rs",
    "crates/koharu-leptonica/src/skew.rs": "src/koharu_leptonica/skew.rs",
    "crates/koharu-leptonica/src/strokes.rs": "src/koharu_leptonica/strokes.rs",
    "crates/koharu-pipeline/src/stages/inpaint/flat.rs": "src/stages/inpaint/flat.rs",
    "crates/koharu-pipeline/src/stages/inpaint/telea.rs": "src/stages/inpaint/telea.rs",
    "crates/koharu-pipeline/src/stages/inpaint/tone.rs": "src/stages/inpaint/tone.rs",
    "crates/koharu-pipeline/src/stages/inpaint/align.rs": "src/stages/inpaint/align.rs",
    "crates/koharu-pipeline/src/stages/inpaint/windows.rs": "src/stages/inpaint/windows.rs",
}


def fail(message: str) -> None:
    sys.stdout.flush()
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def git(*args: str, cwd: Path | None = None, capture: bool = True) -> subprocess.CompletedProcess[bytes]:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    return result


def run_git(*args: str, cwd: Path | None = None) -> bytes:
    result = git(*args, cwd=cwd)
    if result.returncode != 0:
        fail(f"git {' '.join(args)} failed:\n{result.stderr.decode(errors='replace')}")
    return result.stdout


def scratch_root() -> Path:
    temp = os.environ.get("TEMP") or tempfile.gettempdir()
    root = Path(temp) / "sumi-research" / "sync-koharu"
    root.mkdir(parents=True, exist_ok=True)
    return root


def fetch_commit(commit: str) -> str:
    cache = scratch_root() / "koharu.git"
    if not cache.exists():
        cache.mkdir(parents=True)
        run_git("init", "-q", cwd=cache)
        run_git("remote", "add", "origin", KOHARU_URL, cwd=cache)
    else:
        has_origin = git("remote", "get-url", "origin", cwd=cache)
        if has_origin.returncode != 0:
            run_git("remote", "add", "origin", KOHARU_URL, cwd=cache)

    if commit in ("main", "HEAD", "origin/main"):
        run_git("fetch", "--depth", "1", "origin", "main", cwd=cache)
        return run_git("rev-parse", "FETCH_HEAD", cwd=cache).decode().strip()

    present = git("cat-file", "-e", f"{commit}^{{commit}}", cwd=cache)
    if present.returncode != 0:
        fetched = git("fetch", "--depth", "1", "origin", commit, cwd=cache)
        if fetched.returncode != 0:
            fail(
                f"could not fetch Koharu commit {commit}:\n"
                f"{fetched.stderr.decode(errors='replace')}"
            )
    return run_git("rev-parse", f"{commit}^{{commit}}", cwd=cache).decode().strip()


def extract(cache: Path, sha: str, path: str) -> bytes:
    result = git("show", f"{sha}:{path}", cwd=cache)
    if result.returncode != 0:
        fail(
            f"Koharu {sha[:12]} has no {path} (upstream renamed or removed a vendored file?):\n"
            f"{result.stderr.decode(errors='replace')}"
        )
    return result.stdout


def line_delta(old: bytes | None, new: bytes) -> tuple[int, int]:
    if old is None:
        lines = new.decode("utf-8", errors="replace").splitlines()
        return (len(lines), 0)
    old_lines = old.decode("utf-8", errors="replace").splitlines()
    new_lines = new.decode("utf-8", errors="replace").splitlines()
    added = removed = 0
    for line in difflib.unified_diff(old_lines, new_lines, lineterm=""):
        if line.startswith(("+++", "---", "@@", "diff ", "index ")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return (added, removed)


def report(label: str, changed: list[tuple[str, bytes | None, bytes]]) -> int:
    if not changed:
        print(f"{label}: no diff")
        return 0
    added = removed = 0
    for _, old, new in changed:
        a, r = line_delta(old, new)
        added += a
        removed += r
    print(f"{label}: {len(changed)} file(s) differ, +{added}/-{removed} lines")
    for path, old, new in changed[:10]:
        a, r = line_delta(old, new)
        print(f"  {path}: +{a}/-{r}")
    if len(changed) > 10:
        print(f"  ... and {len(changed) - 10} more")
    return len(changed)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commit", nargs="?", default=None, help="Koharu commit, branch or 'main'")
    parser.add_argument("--check", action="store_true", help="report diffs and patch status without writing or testing")
    args = parser.parse_args()

    if args.commit is None:
        if not PIN_FILE.exists():
            fail(f"missing {PIN_FILE}")
        commit = PIN_FILE.read_text(encoding="utf-8").strip().split()[0]
    else:
        commit = args.commit

    sha = fetch_commit(commit)
    cache = scratch_root() / "koharu.git"
    print(f"Koharu {commit} -> {sha}")

    fetched: dict[str, bytes] = {}
    for path in FILES:
        fetched[path] = extract(cache, sha, path)

    # 1. pristine upstream files
    upstream_changed: list[tuple[str, bytes | None, bytes]] = []
    for path, data in fetched.items():
        dest = UPSTREAM / path
        old = dest.read_bytes() if dest.exists() else None
        if old != data:
            upstream_changed.append((path, old, data))
    report("upstream/", upstream_changed)

    # 2. patch in scratch; fail loudly if any patch does not apply
    patchtree = scratch_root() / f"patches-{sha[:12]}"
    if patchtree.exists():
        shutil.rmtree(patchtree)
    patchtree.mkdir(parents=True)
    for path, data in fetched.items():
        dest = patchtree / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    run_git("init", "-q", cwd=patchtree)

    patch_files = sorted(PATCHES.glob("*.patch"))
    if not patch_files:
        fail(f"no patch files in {PATCHES}")
    for patch in patch_files:
        result = subprocess.run(
            ["git", "-c", "core.autocrlf=false", "apply", "-p1", "--whitespace=nowarn", str(patch)],
            cwd=patchtree,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if result.returncode != 0:
            fail(
                f"patch {patch.name} does not apply to Koharu {sha[:12]}:\n"
                f"{result.stderr.decode(errors='replace')}{result.stdout.decode(errors='replace')}"
            )
        print(f"patch {patch.name}: applied")

    # 3. compare patched result with committed src/
    src_changed: list[tuple[str, bytes | None, bytes]] = []
    patched: dict[str, bytes] = {}
    for path, dest_rel in FILES.items():
        data = (patchtree / path).read_bytes()
        patched[dest_rel] = data
        dest = CRATE / dest_rel
        old = dest.read_bytes() if dest.exists() else None
        if old != data:
            src_changed.append((dest_rel, old, data))
    report("src/", src_changed)

    if args.check:
        print("--check: repo untouched, cargo test skipped")
        return

    # 4. write changed files only
    for path, _, data in upstream_changed:
        dest = UPSTREAM / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    for rel, _, data in src_changed:
        dest = CRATE / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    # 5. tests
    print("running: cargo test -p sumi-koharu")
    result = subprocess.run(["cargo", "test", "-p", "sumi-koharu"], cwd=REPO)
    if result.returncode != 0:
        fail("cargo test -p sumi-koharu failed")
    print("ok")


if __name__ == "__main__":
    main()
