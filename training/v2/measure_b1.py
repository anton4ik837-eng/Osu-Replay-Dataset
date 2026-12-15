"""Measure how often B1 (local GGUF) passes the contract validator.

Usage:
  E:\\Python312\\python.exe training/v2/measure_b1.py
  E:\\Python312\\python.exe training/v2/measure_b1.py --limit 4 --json

Picks evidence files from dataset/evidence (2 standard + 2 mania by default),
runs coach_engine.analyze(..., engine_mode="auto") and prints which engine
answered each case plus the B1 pass rate.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from coach_engine import analyze  # noqa: E402


def _load(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _pick(evidence_dir: Path, per_mode: int) -> list[Path]:
    picked: list[Path] = []
    for mode in ("standard", "mania"):
        files = sorted((evidence_dir / mode).rglob("*.json.gz"))
        picked.extend(files[:per_mode])
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", default=str(REPO_ROOT / "dataset" / "evidence"))
    parser.add_argument("--per-mode", type=int, default=2, help="cases per playmode")
    parser.add_argument("--json", action="store_true", help="print machine-readable summary")
    args = parser.parse_args()

    cases = _pick(Path(args.evidence_dir), args.per_mode)
    if not cases:
        raise SystemExit("no evidence files found")

    results = []
    for path in cases:
        evidence = _load(path)
        result = analyze(evidence, question="Разбери этот скор и дай конкретный план.", engine_mode="auto")
        results.append(
            {
                "replay_id": path.name[: -len(".json.gz")],
                "playmode": (evidence.get("meta") or {}).get("playmode"),
                "engine": result.get("engine"),
                "ok": result.get("ok"),
                "validation": result.get("validation"),
            }
        )

    b1 = sum(1 for r in results if r["engine"] == "b1_local_gguf" and r["ok"])
    total = len(results)
    if args.json:
        print(json.dumps({"b1_pass": b1, "total": total, "share": b1 / total, "cases": results}, ensure_ascii=False, indent=2))
        return
    for r in results:
        print(f"{r['replay_id']:<16} {r['playmode']:<9} engine={r['engine']:<14} ok={r['ok']} validation={r['validation']}")
    print(f"\nB1 pass: {b1}/{total} ({b1 / total:.0%})")


if __name__ == "__main__":
    main()
