"""Shared ONNX Runtime session factory: CUDA (RTX) acceleration with CPU fallback.

Device selection (highest priority first):
  explicit `device=` argument  ->  env MT_DEVICE  ->  "auto" (cuda if the GPU provider
  actually works, otherwise cpu).  Values: "auto" | "cuda" | "cpu".

On Windows, onnxruntime-gpu needs the CUDA / cuDNN DLL directories on the DLL search path.
The CUDA Toolkit installer does not add bin/x64 to PATH and pip's nvidia-cudnn-cu13 wheel
drops its DLLs inside site-packages; we add both (and any nvidia-*/bin dirs) at import.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_DLL_DIRS_ADDED = False
_CUDA_STATE: bool | None = None


def _candidate_dll_dirs():
    sp = Path(sys.prefix) / "Lib" / "site-packages"
    nv = sp / "nvidia"
    if nv.is_dir():
        for d in nv.glob("*/bin"):
            yield d
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        yield Path(cuda_path) / "bin" / "x64"
        yield Path(cuda_path) / "bin"
    for pat in (
        r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13*/bin/x64",
        r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13*/bin",
        r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12*/bin",
    ):
        for p in glob.glob(pat):
            yield Path(p)


def setup_dll_dirs() -> list[str]:
    """Make CUDA/cuDNN DLLs findable on Windows. Returns the dirs that were added."""
    global _DLL_DIRS_ADDED
    added: list[str] = []
    for d in _candidate_dll_dirs():
        if not d.is_dir():
            continue
        added.append(str(d))
        if _DLL_DIRS_ADDED:
            continue
        try:
            os.add_dll_directory(str(d))
        except Exception:
            pass
        os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    _DLL_DIRS_ADDED = True
    return added


def cuda_available() -> bool:
    """True if onnxruntime-gpu's CUDAExecutionProvider can actually be created."""
    global _CUDA_STATE
    if _CUDA_STATE is not None:
        return _CUDA_STATE
    _CUDA_STATE = False
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return False
        setup_dll_dirs()
        so = ort.SessionOptions()
        so.log_severity_level = 4
        # a 1-node identity graph: session creation loads the CUDA/cuDNN runtime
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
        node = helper.make_node("Identity", ["x"], ["y"])
        g = helper.make_graph([node], "probe", [x], [y])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        sess = ort.InferenceSession(m.SerializeToString(), so,
                                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        _CUDA_STATE = "CUDAExecutionProvider" in sess.get_providers()
    except Exception:
        _CUDA_STATE = False
    return _CUDA_STATE


def resolve_device(device: str | None = None, stage: str = "default") -> str:
    """Return 'cuda' or 'cpu'.

    "auto" is stage-aware because the stages do not behave alike (measured on RTX 5070 Ti
    Laptop + CUDA 13.5, 423-451px pages):
      * inpaint  (LaMa fp32 convs)        : ~8x faster on GPU   -> GPU
      * translate (Fume int8 beam search) : ~2.5x faster on GPU -> GPU
      * detect   (RT-DETR int8, 0.1 s)    : same speed on GPU; float rounding flips
                                            borderline boxes -> keep CPU
      * ocr      (manga-ocr int8)         : no gain on CUDA (decode loop is latency-bound),
                                            8 CPU threads is faster -> keep CPU
    "cuda" forces every stage onto CUDA; "cpu" forces everything on CPU.
    """
    d = (device or os.environ.get("MT_DEVICE") or "auto").strip().lower()
    if d == "auto":
        if not cuda_available():
            return "cpu"
        return "cpu" if stage in ("detect", "ocr") else "cuda"
    return "cuda" if d in ("cuda", "gpu") and cuda_available() else "cpu"


def make_session(model_path, device: str | None = None, threads: int = 4,
                 graph_opt: bool = True, stage: str = "default"):
    """Create an InferenceSession on the chosen device (CUDA EP with CPU fallback)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    if graph_opt:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    dev = resolve_device(device, stage=stage)
    if dev == "cuda":
        setup_dll_dirs()
        opts = {
            # NB: do NOT pass device_id here — ORT 1.32 then logs a spurious
            # "No registered plugin EP device found" warning; 0 is the default anyway.
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": "1",
        }
        mem_mb = os.environ.get("MT_GPU_MEM_MB")
        if mem_mb:
            opts["gpu_mem_limit"] = int(float(mem_mb) * 1024 * 1024)
        try:
            return ort.InferenceSession(str(model_path), so,
                                        providers=[("CUDAExecutionProvider", opts), "CPUExecutionProvider"])
        except Exception:
            # CUDA runtime missing / OOM at init: fall back silently to CPU
            pass
    return ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])


def session_device(sess) -> str:
    """'cuda' if the session's active providers include CUDA."""
    try:
        provs = sess.get_providers()
    except Exception:
        return "cpu"
    return "cuda" if "CUDAExecutionProvider" in provs else "cpu"
