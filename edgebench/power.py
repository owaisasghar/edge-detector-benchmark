"""Power sampling during a timed run.

Two sources:
  * ``nvidia-smi``: GPU board power on desktop/laptop NVIDIA GPUs (GPU only, not the whole system).
  * ``tegrastats``: whole-module input power on NVIDIA Jetson.

Both report an average in watts. Energy per frame is average power / FPS, so it is only
meaningful when the device is doing nothing else. Always record which source was used.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time

# Jetson rails differ between boards; the first one found wins.
_TEGRA_RAILS = ("VDD_IN", "POM_5V_IN", "VIN_SYS_5V0")
_TEGRA_RE = {rail: re.compile(rf"{rail}\s+(\d+)mW") for rail in _TEGRA_RAILS}


def parse_tegrastats_line(line: str) -> float | None:
    """Return total input power in watts from one tegrastats line, or None."""
    for rail in _TEGRA_RAILS:
        m = _TEGRA_RE[rail].search(line)
        if m:
            return int(m.group(1)) / 1000.0
    return None


class PowerSampler:
    """Context manager that samples power in a background thread.

    ``source`` is "nvidia-smi", "tegrastats" or None (disabled).
    """

    def __init__(self, source: str | None, interval_s: float = 0.1):
        self.source = source
        self.interval_s = interval_s
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None

    def __enter__(self):
        if self.source is None:
            return self
        if self.source == "nvidia-smi":
            if shutil.which("nvidia-smi") is None:
                raise RuntimeError("nvidia-smi not found")
            target = self._poll_nvidia_smi
        elif self.source == "tegrastats":
            if shutil.which("tegrastats") is None:
                raise RuntimeError("tegrastats not found (run on a Jetson, may need sudo)")
            target = self._poll_tegrastats
        else:
            raise ValueError(f"unknown power source: {self.source}")
        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._proc is not None:
            self._proc.terminate()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _poll_nvidia_smi(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=True,
                ).stdout.strip().splitlines()[0]
                self.samples.append(float(out))
            except (subprocess.SubprocessError, ValueError, IndexError):
                pass
            time.sleep(self.interval_s)

    def _poll_tegrastats(self):
        ms = max(int(self.interval_s * 1000), 100)
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(ms)], stdout=subprocess.PIPE, text=True
        )
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            watts = parse_tegrastats_line(line)
            if watts is not None:
                self.samples.append(watts)

    @property
    def mean_watts(self) -> float | None:
        return sum(self.samples) / len(self.samples) if self.samples else None
