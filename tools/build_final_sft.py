"""Assemble and validate the final 1.5B SFT corpus from all collected sources."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training" / "v2"))
sys.path.insert(0, str(ROOT / "tools"))

from contract_validator import validate_coach_response  # noqa: E402
from generate_collected_teacher import normalize_evidence  # noqa: E402

REGISTRY = str(ROOT / "training" / "v2" / "drill_registry.json")
SOURCES = [
    "training/v2/train_1p5b_morning.jsonl",
    "training/v2/raw_deep_all.jsonl",
    "training/v2/raw_live_deep_v7.jsonl",
    "training/v2/raw_live_deep_v8.jsonl",
    "training/v2/raw_collected_deep.jsonl",
    "training/v2/raw_collected_deep_b2.jsonl",
]


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="training/v2/train_1p5b_final.jsonl")
    args = p.parse_args()
    out = Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output
    seen: set[tuple[str, str, str]] = set()
    kept = invalid = dup = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for rel in SOURCES:
            path = ROOT / rel
            if not path.is_file():
                print("SKIP missing", rel, flush=True)
                continue
            file_kept = 0
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                ev = row.get("evidence") or {}
                if isinstance(ev, dict) and (ev.get("replay_stats") or str((ev.get("meta") or {}).get("playmode")) == "osu"):
                    ev = normalize_evidence(ev)
                elif isinstance(ev, dict):
                    mode = str((ev.get("meta") or {}).get("playmode") or "")
                    ev = {**ev, "meta": {**(ev.get("meta") or {}), "playmode": "mania" if mode == "mania" else "standard"}}
                text = str(row.get("teacher_response") or "")
                ok, _ = validate_coach_response(text, ev, REGISTRY)
                if not ok:
                    invalid += 1
                    continue
                meta = ev.get("meta") or {}
                digest = hashlib.sha1(json.dumps({
                    "map": meta.get("map_id") or meta.get("map_name"),
                    "version": meta.get("map_version"),
                    "summary": ev.get("summary"),
                }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
                key = (str(row.get("player") or ""), str(row.get("question") or "").strip().lower(), digest)
                if key in seen:
                    dup += 1
                    continue
                seen.add(key)
                row["evidence"] = ev
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                file_kept += 1
            print("SOURCE", rel, "kept", file_kept, flush=True)
    print(json.dumps({"total": kept, "invalid": invalid, "duplicates": dup, "output": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
