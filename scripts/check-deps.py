#!/usr/bin/env python3
"""D23 guard: no workspace crate under crates/ may depend on the CLI package (manga-translate),
directly or transitively, through any dependency kind (normal, dev, build).

    python scripts/check-deps.py                    # runs cargo metadata
    python scripts/check-deps.py --metadata FILE    # checks a saved cargo metadata JSON
"""

import json
import os
import subprocess
import sys

CLI = "manga-translate"


def load(argv):
    if len(argv) == 3 and argv[1] == "--metadata":
        with open(argv[2], encoding="utf-8") as f:
            return json.load(f)
    out = subprocess.run(
        ["cargo", "metadata", "--format-version", "1"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        stdin=subprocess.DEVNULL,
    ).stdout
    return json.loads(out)


def main(argv):
    meta = load(argv)
    root = os.path.normcase(os.path.abspath(meta["workspace_root"]))
    pkgs = {p["id"]: p for p in meta["packages"]}
    cli = {i for i, p in pkgs.items() if p["name"] == CLI}
    if not cli:
        print(f"check-deps: package {CLI} not found in the workspace", file=sys.stderr)
        return 2
    graph = {n["id"]: [d["pkg"] for d in n["deps"]] for n in meta["resolve"]["nodes"]}

    def under_crates(pid):
        manifest = os.path.normcase(os.path.abspath(pkgs[pid]["manifest_path"]))
        rel = os.path.relpath(os.path.dirname(manifest), root)
        return rel.split(os.sep)[0] == "crates"

    libs = sorted((i for i in meta["workspace_members"] if under_crates(i)), key=lambda i: pkgs[i]["name"])
    bad = []
    for start in libs:
        parent = {start: None}
        queue = [start]
        while queue:
            cur = queue.pop(0)
            if cur in cli:
                chain = []
                while cur is not None:
                    chain.append(pkgs[cur]["name"])
                    cur = parent[cur]
                bad.append(" -> ".join(reversed(chain)))
                break
            for nxt in graph.get(cur, []):
                if nxt not in parent:
                    parent[nxt] = cur
                    queue.append(nxt)
    if bad:
        print(f"check-deps: FAIL, crates under crates/ must not depend on {CLI} (D23):", file=sys.stderr)
        for b in bad:
            print(f"  {b}", file=sys.stderr)
        return 1
    names = ", ".join(pkgs[i]["name"] for i in libs)
    print(f"check-deps: OK, {len(libs)} crates under crates/ ({names}); none depends on {CLI}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
