"""Write a result file by hand, for devices this harness cannot drive directly.

Typical use: Raspberry Pi 5 + Hailo-8, measured with `hailortcli benchmark` (see docs/DEVICES.md).
Always say where the numbers came from with --source; they go into the table footnotes.

  python -m edgebench.record --label "YOLOv8s (Hailo)" --device "Raspberry Pi 5 + Hailo-8" \
      --backend hailort --precision int8 --fps 214.5 --p50-ms 9.1 --power-w 3.1 \
      --power-scope "Hailo-8 chip (hailortcli --measure-power)" \
      --source "hailortcli benchmark model.hef, HailoRT 4.20" --out results/pi5_hailo_int8.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import env as envmod


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--precision", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--p50-ms", type=float, default=None)
    ap.add_argument("--p95-ms", type=float, default=None)
    ap.add_argument("--power-w", type=float, default=None)
    ap.add_argument("--power-scope", default=None, help="what the power number covers")
    ap.add_argument("--map50", type=float, default=None, help="mAP@50 in percent, if measured")
    ap.add_argument("--map50-95", type=float, default=None)
    ap.add_argument("--source", required=True, help="tool, version and command that produced the numbers")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    result = {
        "label": a.label,
        "device": a.device,
        "backend": a.backend,
        "precision": a.precision,
        "batch": 1,
        "latency": {"p50_ms": a.p50_ms, "p95_ms": a.p95_ms, "fps": a.fps},
        "power": None,
        "accuracy": None,
        "manual": True,
        "source": a.source,
        "env": {"timestamp_utc": envmod.collect()["timestamp_utc"]},
    }
    if a.power_w is not None:
        result["power"] = {
            "source": "manual",
            "scope": a.power_scope or "unspecified",
            "mean_w": a.power_w,
            "mj_per_frame": round(1000.0 * a.power_w / a.fps, 1),
        }
    if a.map50 is not None:
        result["accuracy"] = {"map50": a.map50, "map50_95": a.map50_95}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")
    return result


if __name__ == "__main__":
    main()
