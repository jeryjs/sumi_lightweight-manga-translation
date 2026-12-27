"""Benchmark: Python reference pipeline vs Rust rewrite on the 3 reference pages.

Both sides run the exact same ONNX models with the same `--device auto` policy and the same
flags, as fresh processes over the same inputs. For every run we record:
  * process wall time (includes model loading / CUDA warm-up)
  * per-stage seconds from the JSON each CLI writes (summed over pages)
  * peak working set of the child process (polled)

Usage:  .venv/Scripts/python bench/run_bench.py [--runs 3]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
RUST = ROOT / "rust" / "target" / "release" / "manga-rs.exe"
PAGES = sorted((ROOT / "inputs").glob("*.jpg"))
STAGES = ["detect", "ocr", "translate", "mask_model", "sfx", "inpaint", "typeset"]

# ---------------------------------------------------------------- peak memory ----
class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", ctypes.c_uint32),
        ("cntThreads", ctypes.c_uint32),
        ("th32ParentProcessID", ctypes.c_uint32),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", ctypes.c_uint32),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


def _win_process_tree(root_pid: int) -> dict[int, int]:
    """Sum working set (bytes) over `root_pid` and all descendants (venv python is a launcher)."""
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if snap in (None, ctypes.c_void_p(-1).value):
        return {}
    procs: list[tuple[int, int]] = []
    try:
        pe = _PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = k32.Process32FirstW(ctypes.c_void_p(snap), ctypes.byref(pe))
        while ok:
            procs.append((int(pe.th32ProcessID), int(pe.th32ParentProcessID)))
            ok = k32.Process32NextW(ctypes.c_void_p(snap), ctypes.byref(pe))
    finally:
        k32.CloseHandle(ctypes.c_void_p(snap))
    children: dict[int, list[int]] = {}
    for pid, ppid in procs:
        children.setdefault(ppid, []).append(pid)
    total = 0
    stack = [root_pid]
    seen = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, ()))
        total += _single_ws_bytes(pid) or 0
    return {"tree_ws": total} if total else {}


def _single_ws_bytes(pid: int) -> int | None:
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x0400 | 0x0010, False, pid)  # QUERY_INFORMATION | VM_READ
    if not handle:
        return None
    try:
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        if psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle), ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
    finally:
        k32.CloseHandle(ctypes.c_void_p(handle))
    return None


def _tree_ws_bytes(proc: subprocess.Popen) -> int:
    if os.name == "nt":
        try:
            return int(_win_process_tree(proc.pid).get("tree_ws", 0))
        except Exception:
            return 0
    try:
        return _single_ws_bytes(proc.pid) or 0
    except Exception:
        return 0


def run_once(cmd: list[str], out_dir: Path, keep_out: bool) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    peak = 0
    stop = threading.Event()

    def poll():
        nonlocal peak
        while not stop.is_set():
            v = _tree_ws_bytes(proc)
            if v:
                peak = max(peak, v)
            stop.wait(0.05)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    _, err = proc.communicate()
    wall = time.perf_counter() - t0
    stop.set()
    th.join(timeout=1)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{err.decode('utf-8', 'replace')}")
    infos = [json.loads((out_dir / f"{p.stem}.json").read_text(encoding="utf-8")) for p in PAGES]
    timings = {k: 0.0 for k in STAGES}
    for info in infos:
        for k, v in info["timings_s"].items():
            timings[k] = timings.get(k, 0.0) + v
    res = {
        "wall": wall,
        "timings": timings,
        "page_wall": sum(timings.values()),
        "pages": len(infos),
        "peak": peak,
    }
    if not keep_out:
        shutil.rmtree(out_dir, ignore_errors=True)
    return res


def summarize(runs: list[dict]) -> dict:
    med = lambda xs: statistics.median(xs)
    out = {
        "wall": med([r["wall"] for r in runs]),
        "page_wall": med([r["page_wall"] for r in runs]),
        "peak": med([r["peak"] for r in runs]),
        "pages": runs[0]["pages"],
    }
    out["timings"] = {k: med([r["timings"].get(k, 0.0) for r in runs]) for k in STAGES}
    out["wall_range"] = (min(r["wall"] for r in runs), max(r["wall"] for r in runs))
    return out


def fmt_row(name: str, s: dict) -> str:
    t = s["timings"]
    cells = [name, f"{s['wall']:.2f} ({s['wall_range'][0]:.2f}-{s['wall_range'][1]:.2f})"]
    for k in STAGES:
        v = t.get(k, 0.0) / s["pages"]
        cells.append(f"{v:.2f}" if v > 0 else "-")
    cells.append(f"{s['page_wall'] / s['pages']:.2f}")
    cells.append(f"{s['peak'] / 1e6:.0f}")
    return "| " + " | ".join(cells) + " |"


def fmt_speedup(name: str, py: dict, rs: dict) -> str:
    cells = [name, f"{py['wall'] / rs['wall']:.2f}x"]
    for k in STAGES:
        a, b = py["timings"].get(k, 0.0), rs["timings"].get(k, 0.0)
        cells.append(f"{a / b:.2f}x" if a > 0 and b > 0 else "-")
    cells.append(f"{py['page_wall'] / rs['page_wall']:.2f}x")
    cells.append(f"{py['peak'] / rs['peak']:.2f}x")
    return "| " + " | ".join(cells) + " |"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    scenarios = [
        ("full (default flags: SFX + glyph masks + debug artifacts)", []),
        ("fast (--no-sfx --no-layout-mask --no-debug)", ["--no-sfx", "--no-layout-mask", "--no-debug"]),
    ]
    header = (
        "| | process wall s (min-max) | "
        + " | ".join(STAGES)
        + " | page total s | peak WS MB |"
    )
    tmp = Path(os.environ.get("TEMP", "C:/tmp")) / "manga-bench"
    for title, extra in scenarios:
        print(f"\n### {title}\n")
        print(header)
        print("|---" * (len(STAGES) + 4) + "|")
        py_runs, rs_runs = [], []
        for i in range(args.runs):
            py_runs.append(
                run_once(
                    [str(PYTHON), "-m", "pipeline.cli"] + extra + [str(p) for p in PAGES]
                    + ["-o", str(tmp / f"py{i}")],
                    tmp / f"py{i}",
                    keep_out=False,
                )
            )
            rs_runs.append(
                run_once(
                    [str(RUST)] + extra + [str(p) for p in PAGES] + ["-o", str(tmp / f"rs{i}")],
                    tmp / f"rs{i}",
                    keep_out=False,
                )
            )
        pys, rss = summarize(py_runs), summarize(rs_runs)
        print(fmt_row(f"Python (.venv, onnxruntime-gpu 1.32, {args.runs} runs)", pys))
        print(fmt_row(f"Rust manga-rs (ort rc.15, same ORT 1.32 dll, {args.runs} runs)", rss))
        print(fmt_speedup("speed-up (Python / Rust)", pys, rss))


if __name__ == "__main__":
    main()
