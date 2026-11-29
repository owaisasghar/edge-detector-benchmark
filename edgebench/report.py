"""Build the results table from results/*.json.

  python -m edgebench.report                      # print the Markdown table
  python -m edgebench.report --readme README.md   # replace the table between the README markers
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

START = "<!-- results:start -->"
END = "<!-- results:end -->"
HEADER = ("| Device | Runtime | Precision | p50 latency (ms) | p95 latency (ms) | FPS "
          "| Power (W) | Energy (mJ/frame) | mAP@50 (%) |\n"
          "|---|---|---|---:|---:|---:|---:|---:|---:|")


def _fmt(v, nd=1):
    if v is None:
        return "–"
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v)


def load(results_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(results_dir.glob("*.json")):
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise SystemExit(f"{p}: invalid JSON ({e})")
    return rows


def table(rows: list[dict]) -> str:
    if not rows:
        return "_No measurements yet._"
    rows = sorted(rows, key=lambda r: (r.get("device", ""), r.get("backend", ""), r.get("precision", "")))
    lines = [HEADER]
    notes = []
    for r in rows:
        lat = r.get("latency") or {}
        pw = r.get("power") or {}
        acc = r.get("accuracy") or {}
        mark = ""
        if r.get("manual"):
            notes.append(f"{r['device']} / {r['backend']}: entered by hand from {r.get('source')}")
            mark = f" [{len(notes)}]"
        if acc.get("smoke_test_only"):
            notes.append(f"{r['device']} / {r['backend']} {r['precision']}: mAP from a partial smoke test")
            mark += f" [{len(notes)}]"
        lines.append(
            f"| {r.get('device', '?')}{mark} | {r.get('backend', '?')} | {r.get('precision', '?')} "
            f"| {_fmt(lat.get('p50_ms'), 2)} | {_fmt(lat.get('p95_ms'), 2)} | {_fmt(lat.get('fps'))} "
            f"| {_fmt(pw.get('mean_w'))} | {_fmt(pw.get('mj_per_frame'))} | {_fmt(acc.get('map50'))} |"
        )
    scopes = sorted({(r.get("power") or {}).get("scope") for r in rows} - {None})
    out = "\n".join(lines)
    if scopes:
        out += "\n\nPower covers: " + "; ".join(scopes) + ". Compare energy only between rows with the same scope."
    if notes:
        out += "\n\n" + "\n".join(f"[{i}] {n}" for i, n in enumerate(notes, 1))
    return out


def update_readme(readme: Path, text: str) -> None:
    src = readme.read_text(encoding="utf-8")
    if START not in src or END not in src:
        raise SystemExit(f"{readme} has no {START} / {END} markers")
    head, rest = src.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{text}\n{END}{tail}", encoding="utf-8")


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--readme", default=None)
    args = ap.parse_args(argv)
    text = table(load(Path(args.results)))
    if args.readme:
        update_readme(Path(args.readme), text)
    print(text)
    return text


if __name__ == "__main__":
    main()
