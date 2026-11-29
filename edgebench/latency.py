"""Measure inference latency (and optionally power) of a detector.

Backends
  ort-cpu   ONNX Runtime, CPU execution provider (FP32)
  ort-cuda  ONNX Runtime, CUDA execution provider (FP32, or FP16 if you pass an FP16 ONNX)
  ort-trt   ONNX Runtime, TensorRT execution provider (FP32 or FP16)
  trtexec   NVIDIA trtexec (FP32 / FP16 / INT8 with a calibration cache); the usual path on Jetson

What is timed: one ``session.run`` per iteration with a fixed random input at batch 1, after
warm-up. For the ONNX Runtime GPU backends this includes the host-to-device input copy and the
device-to-host output copy. Pre-processing (decode, resize) and post-processing are NOT included;
they are the same Python code on every device and would hide the runtime differences.

Example
  python -m edgebench.latency --model models/rfdetr_small.onnx --backend ort-trt --precision fp16 \
      --label "RF-DETR-S" --power nvidia-smi --out results/laptop_ort-trt_fp16.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

from . import env as envmod
from .power import PowerSampler

ORT_BACKENDS = ("ort-cpu", "ort-cuda", "ort-trt")
ALL_BACKENDS = ORT_BACKENDS + ("trtexec",)


# --------------------------------------------------------------------------- statistics
def summarize(times_ms: list[float], batch: int = 1) -> dict:
    """Latency statistics in ms, and throughput in images per second."""
    if not times_ms:
        raise ValueError("no timings")
    arr = np.asarray(times_ms, dtype=np.float64)
    mean = float(arr.mean())
    return {
        "n": int(arr.size),
        "mean_ms": round(mean, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
        "std_ms": round(float(statistics.pstdev(arr.tolist())), 3),
        "fps": round(1000.0 * batch / mean, 2),
    }


# --------------------------------------------------------------------------- ONNX Runtime
_ORT_DTYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(uint8)": np.uint8,
}


def load_gpu_libs() -> None:
    """Make pip-installed CUDA libraries visible to ONNX Runtime.

    CUDA/cuDNN that come from pip (PyTorch wheels, nvidia-* packages) are not on the system
    loader path. Importing torch loads its bundled copies into the process; without torch,
    onnxruntime.preload_dlls() looks for the nvidia-* packages instead.
    """
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass


def make_session(model: str, backend: str, precision: str, cache_dir: str = ".trt_cache"):
    if backend != "ort-cpu":
        load_gpu_libs()
    if backend == "ort-trt":
        try:
            # The pip TensorRT package loads libnvinfer from its own folder on import, which makes
            # it visible to ONNX Runtime's TensorRT provider (it must be TensorRT 10 for ORT 1.2x/1.3x).
            import tensorrt  # noqa: F401
        except ImportError:
            pass
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if backend == "ort-cpu":
        if precision != "fp32":
            raise ValueError("ort-cpu supports fp32 only (quantized CPU models are out of scope)")
        providers = ["CPUExecutionProvider"]
    elif backend == "ort-cuda":
        # Precision follows the ONNX file: pass an FP16 model for fp16.
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif backend == "ort-trt":
        if precision == "int8":
            raise NotImplementedError(
                "INT8 needs a calibration table; use the trtexec backend with --calib (see docs/DEVICES.md)"
            )
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        trt_opts = {
            "trt_fp16_enable": precision == "fp16",
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_dir),
        }
        providers = [("TensorrtExecutionProvider", trt_opts), "CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        raise ValueError(f"unknown ONNX Runtime backend: {backend}")

    sess = ort.InferenceSession(model, so, providers=providers)
    wanted = providers[0] if isinstance(providers[0], str) else providers[0][0]
    active = sess.get_providers()
    # A silent fallback to CPU would produce wrong numbers under the wrong label: fail instead.
    if not active or active[0] != wanted:
        raise RuntimeError(f"{wanted} was requested but the session runs on {active}")
    return sess


def random_feeds(sess, batch: int = 1, input_shape: list[int] | None = None, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    inputs = sess.get_inputs()
    if input_shape is not None and len(inputs) != 1:
        raise ValueError("--input-shape only works for single-input models")
    feeds = {}
    for inp in inputs:
        if input_shape is not None:
            shape = list(input_shape)
        else:
            shape = []
            for i, d in enumerate(inp.shape):
                if isinstance(d, int) and d > 0:
                    shape.append(d)
                elif i == 0:
                    shape.append(batch)
                else:
                    raise ValueError(
                        f"input '{inp.name}' has a dynamic dimension {inp.shape}; pass --input-shape"
                    )
        dtype = _ORT_DTYPES.get(inp.type)
        if dtype is None:
            raise ValueError(f"unsupported input type {inp.type} for '{inp.name}'")
        if np.issubdtype(dtype, np.floating):
            feeds[inp.name] = rng.random(shape, dtype=np.float32).astype(dtype)
        else:
            feeds[inp.name] = np.zeros(shape, dtype=dtype)
    return feeds


def time_ort(sess, feeds: dict, warmup: int, iters: int, min_seconds: float = 0.0) -> list[float]:
    for _ in range(warmup):
        sess.run(None, feeds)
    times: list[float] = []
    start = time.perf_counter()
    while len(times) < iters or (time.perf_counter() - start) < min_seconds:
        t0 = time.perf_counter()
        sess.run(None, feeds)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


# --------------------------------------------------------------------------- trtexec
_TRT_STAT_RE = re.compile(
    r"(?P<key>Latency|GPU Compute Time|Host Latency):\s*min = (?P<min>[\d.]+) ms, max = (?P<max>[\d.]+) ms, "
    r"mean = (?P<mean>[\d.]+) ms, median = (?P<median>[\d.]+) ms(?P<rest>.*)"
)
_TRT_PCT_RE = re.compile(r"percentile\((?P<p>[\d.]+)%\) = (?P<v>[\d.]+) ms")
_TRT_QPS_RE = re.compile(r"Throughput:\s*(?P<qps>[\d.]+) qps")


def parse_trtexec(output: str) -> dict:
    """Parse the performance summary that trtexec prints at the end of a run."""
    stats: dict[str, dict] = {}
    for line in output.splitlines():
        m = _TRT_STAT_RE.search(line)
        if m and m.group("key") not in stats:
            entry = {
                "min_ms": float(m.group("min")),
                "max_ms": float(m.group("max")),
                "mean_ms": float(m.group("mean")),
                "p50_ms": float(m.group("median")),
            }
            for pm in _TRT_PCT_RE.finditer(m.group("rest")):
                entry[f"p{float(pm.group('p')):g}_ms"] = float(pm.group("v"))
            stats[m.group("key")] = entry
    q = _TRT_QPS_RE.search(output)
    if not stats:
        raise ValueError("could not find a latency summary in the trtexec output")
    # "Latency" (end-to-end incl. transfers) is the headline; fall back to "Host Latency".
    head = stats.get("Latency") or stats.get("Host Latency") or stats["GPU Compute Time"]
    result = dict(head)
    if q:
        result["fps"] = float(q.group("qps"))
    else:
        result["fps"] = round(1000.0 / head["mean_ms"], 2)
    if "GPU Compute Time" in stats:
        result["gpu_compute_p50_ms"] = stats["GPU Compute Time"]["p50_ms"]
    return result


def run_trtexec(model: str, precision: str, warmup_ms: int, duration_s: int,
                calib: str | None = None, save_engine: str | None = None,
                trtexec_bin: str = "trtexec") -> tuple[dict, str]:
    exe = shutil.which(trtexec_bin) or (
        "/usr/src/tensorrt/bin/trtexec" if Path("/usr/src/tensorrt/bin/trtexec").exists() else None
    )
    if exe is None:
        raise RuntimeError("trtexec not found (on Jetson it is /usr/src/tensorrt/bin/trtexec)")
    cmd = [exe, f"--warmUp={warmup_ms}", f"--duration={duration_s}", "--useSpinWait"]
    cmd.append(f"--loadEngine={model}" if model.endswith((".engine", ".plan")) else f"--onnx={model}")
    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        if not calib:
            raise ValueError("INT8 without a calibration cache gives meaningless accuracy; pass --calib")
        cmd += ["--int8", "--fp16", f"--calib={calib}"]
    if save_engine:
        cmd.append(f"--saveEngine={save_engine}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"trtexec failed ({proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return parse_trtexec(proc.stdout), " ".join(cmd)


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="ONNX file (or .engine/.plan for trtexec)")
    ap.add_argument("--backend", required=True, choices=ALL_BACKENDS)
    ap.add_argument("--precision", default="fp32", choices=("fp32", "fp16", "int8"))
    ap.add_argument("--label", required=True, help="model name shown in the results table")
    ap.add_argument("--device", default=None, help="device name for the table (default: GPU or CPU name)")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--input-shape", type=int, nargs="+", default=None, help="e.g. 1 3 512 512")
    ap.add_argument("--warmup", type=int, default=50, help="warm-up iterations (ONNX Runtime)")
    ap.add_argument("--iters", type=int, default=300, help="minimum timed iterations (ONNX Runtime)")
    ap.add_argument("--min-seconds", type=float, default=None,
                    help="minimum timed duration; defaults to 10 s when --power is used, else 0")
    ap.add_argument("--duration", type=int, default=15, help="timed seconds (trtexec)")
    ap.add_argument("--calib", default=None, help="INT8 calibration cache (trtexec)")
    ap.add_argument("--save-engine", default=None, help="save the built engine (trtexec)")
    ap.add_argument("--power", default=None, choices=("nvidia-smi", "tegrastats"),
                    help="sample power during the timed run")
    ap.add_argument("--trt-cache", default=".trt_cache", help="engine cache dir (ort-trt)")
    ap.add_argument("--out", default=None, help="write the result JSON here")
    args = ap.parse_args(argv)

    env = envmod.collect()
    min_seconds = args.min_seconds if args.min_seconds is not None else (10.0 if args.power else 0.0)

    with PowerSampler(args.power) as power:
        if args.backend == "trtexec":
            if args.batch != 1:
                raise SystemExit("trtexec backend: batch is taken from the ONNX/engine; keep --batch 1")
            latency, command = run_trtexec(args.model, args.precision, warmup_ms=2000,
                                           duration_s=args.duration, calib=args.calib,
                                           save_engine=args.save_engine)
            latency["n"] = None
        else:
            sess = make_session(args.model, args.backend, args.precision, args.trt_cache)
            feeds = random_feeds(sess, args.batch, args.input_shape)
            times = time_ort(sess, feeds, args.warmup, args.iters, min_seconds)
            latency = summarize(times, args.batch)
            command = None
            env["ort_providers_used"] = sess.get_providers()
            env["input_shapes"] = {k: list(v.shape) for k, v in feeds.items()}

    result = {
        "label": args.label,
        "device": args.device or (env.get("cpu") if args.backend == "ort-cpu" else env.get("gpu") or env.get("cpu")),
        "backend": args.backend,
        "precision": args.precision,
        "batch": args.batch,
        "model_file": Path(args.model).name,
        "latency": latency,
        "power": None,
        "accuracy": None,
        "env": env,
    }
    if command:
        result["command"] = command
    if args.power:
        watts = power.mean_watts
        result["power"] = {
            "source": args.power,
            "scope": "GPU board only" if args.power == "nvidia-smi" else "whole Jetson module input",
            "mean_w": round(watts, 2) if watts is not None else None,
            "samples": len(power.samples),
            "mj_per_frame": round(1000.0 * watts / latency["fps"], 1) if watts else None,
        }

    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(f"{result['label']} | {result['device']} | {args.backend} {args.precision} | "
          f"p50 {latency['p50_ms']} ms | {latency['fps']} FPS"
          + (f" | {result['power']['mean_w']} W" if result["power"] else ""))
    return result


if __name__ == "__main__":
    main()
