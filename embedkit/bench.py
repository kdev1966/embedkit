"""Micro-benchmarks (EK-6): load time, median inference time and peak RAM per installed model.

Each model is measured in its own process so that peak RAM is not polluted by the others.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

from . import EmbedkitError, store
from .registry import Manifest, Registry


def _peak_rss_mb() -> float | None:
    if sys.platform == "win32":
        return _windows_peak_mb()
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(
        peak / 2**20 if sys.platform == "darwin" else peak / 1024, 1
    )  # bytes on macOS, KiB on Linux


def _windows_peak_mb() -> float | None:
    """Peak working set of this process (GetProcessMemoryInfo), in MiB."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD
    ]  # fmt: skip
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    process = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
        return None
    return round(counters.PeakWorkingSetSize / 2**20, 1)


def _dummy_tensor(shape: list, onnx_type: str, size: int) -> np.ndarray:
    dims = [
        d if isinstance(d, int) and d > 0 else (1 if i == 0 else 3 if i == 1 else size)
        for i, d in enumerate(shape)
    ]
    rng = np.random.default_rng(0)
    if "uint8" in onnx_type:
        return rng.integers(0, 256, dims, dtype=np.uint8)
    return rng.standard_normal(dims).astype(np.float32)


def _sequence_inputs(io_in: dict, specs: list) -> dict[str, np.ndarray]:
    """Inputs of a sequence model (tokens, masks, scalars): every dynamic dim after the
    batch is ``io.input.length``; int64 values come from ``ranges``, floats from ``values``."""
    length = int(io_in["length"])
    ranges = io_in.get("ranges") or {}
    values = io_in.get("values") or {}
    rng = np.random.default_rng(0)
    feed = {}
    for name, shape, typ in specs:
        dims = [
            d if isinstance(d, int) and d > 0 else (1 if i == 0 else length)
            for i, d in enumerate(shape)
        ]
        if "int64" in typ:
            low, high = ranges.get(name, [0, 2])
            feed[name] = rng.integers(low, high, dims, dtype=np.int64)
        elif "bool" in typ:
            feed[name] = np.ones(dims, dtype=bool)
        else:
            feed[name] = np.full(dims, float(values.get(name, 0.0)), dtype=np.float32)
    return feed


def _dummy_inputs(m: Manifest, specs: list) -> tuple[np.ndarray | dict, list[int]]:
    """Random input(s) for every model input, and the shape of the first one."""
    io_in = m.io.get("input", {})
    if specs and "length" in io_in:
        feed = _sequence_inputs(io_in, specs)
        return feed, list(feed[specs[0][0]].shape)
    size = int(io_in.get("size", 224) or 224)
    if not specs:  # OpenCV DNN: one float NCHW input
        x = _dummy_tensor([1, 3, size, size], "tensor(float)", size)
        return x, list(x.shape)
    if str(m.io.get("input", {}).get("layout", "")).startswith("hwc"):
        specs = [
            (name, [size, size, 3] if k == 0 else shape, typ)
            for k, (name, shape, typ) in enumerate(specs)
        ]
    feed = {name: _dummy_tensor(shape, typ, size) for name, shape, typ in specs}
    first = feed[specs[0][0]]
    return (feed if len(feed) > 1 else first), list(first.shape)


def measure(m: Manifest, runs: int = 5, engine: str = "auto") -> dict:
    """Measure one model in the current process (call through `run_isolated` for clean RAM)."""
    if m.runtime not in ("onnx", "opencv_dnn"):
        raise EmbedkitError(
            f"Bench non disponible pour le runtime « {m.runtime} » ({m.id})."
        )
    from .runtimes.onnx import OnnxModel

    started = time.perf_counter()
    model = OnnxModel(
        store.model_path(m), "opencv" if m.runtime == "opencv_dnn" else engine
    ).load()
    load_s = time.perf_counter() - started
    x, first_shape = _dummy_inputs(m, model.input_specs())
    model.run(x)  # warm-up
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        model.run(x)
        times.append(time.perf_counter() - t)
    return {
        "id": m.id,
        "engine": model.engine,
        "input": first_shape,
        "load_s": round(load_s, 2),
        "infer_ms": round(1000 * float(np.median(times)), 1),
        "peak_ram_mb": _peak_rss_mb(),
        "runs": runs,
    }


def run_isolated(
    m: Manifest,
    runs: int = 5,
    engine: str = "auto",
    models_path: list[str] | None = None,
) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "embedkit.bench",
        m.id,
        "--runs",
        str(runs),
        "--engine",
        engine,
    ]
    for p in models_path or []:
        cmd += ["--models-path", p]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("{")]
    if out.returncode != 0 or not lines:
        err = (out.stderr.strip().splitlines() or ["erreur inconnue"])[-1]
        return {"id": m.id, "error": err}
    return json.loads(lines[-1])


def _child(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--engine", default="auto")
    ap.add_argument("--models-path", action="append", default=[])
    a = ap.parse_args(argv)
    try:
        print(json.dumps(measure(Registry(a.models_path).get(a.id), a.runs, a.engine)))
    except EmbedkitError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_child(sys.argv[1:]))
