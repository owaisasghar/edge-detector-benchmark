"""Collect the environment details that go next to every measurement."""

from __future__ import annotations

import platform
import subprocess
from datetime import datetime, timezone


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_name(cpuinfo_text: str | None = None) -> str:
    """CPU name from /proc/cpuinfo.

    x86 has "model name"; Raspberry Pi has "Model" (board name); other ARM boards may only have
    "Hardware". The bare x86 "model" line is a number and is never used.
    """
    if cpuinfo_text is None:
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                cpuinfo_text = f.read()
        except OSError:
            cpuinfo_text = ""
    fields: dict[str, str] = {}
    for line in cpuinfo_text.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields.setdefault(key.strip().lower(), value.strip())
    for key in ("model name", "hardware"):
        if fields.get(key):
            return fields[key]
    model = fields.get("model", "")
    if model and not model.isdigit():
        return model
    return platform.processor() or platform.machine()


def gpu_name() -> str | None:
    out = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    return out.splitlines()[0].strip() if out else None


def collect() -> dict:
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": cpu_name(),
        "gpu": gpu_name(),
    }
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
        info["ort_providers_available"] = ort.get_available_providers()
    except ImportError:
        pass
    trt = _run(["trtexec", "--version"])
    if trt:
        info["trtexec"] = trt.splitlines()[-1]
    return info
