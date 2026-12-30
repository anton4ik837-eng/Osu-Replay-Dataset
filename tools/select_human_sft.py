#!/usr/bin/env python3
"""Select a drill-balanced 320-row subset of the humanized SFT corpus."""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

V2 = Path(__file__).resolve().parents[1] / "training" / "v2"
SRC = V2 / "train_1p5b_human.jsonl"
OUT = V2 / "train_1p5b_human_320.jsonl"
TARGET = 320


def drill_of(row: dict) -> str:
    m = re.findall(r"D-(?:STD|MN)-[A-Z]+-\d{2}", str(row.get("teacher_response") or ""))
    return m[0] if m else "NONE"


def main() -> None:
    rng = random.Random(20261230)
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[drill_of(row)].append(row)
    groups.pop("NONE", None)
    keys = sorted(groups)
    per = TARGET // len(keys)
    chosen: list[dict] = []
    for key in keys:
        pool = groups[key]
        rng.shuffle(pool)
        picked: list[dict] = []
        seen_q: set[str] = set()
        for row in pool:
            q = str(row.get("question") or "").lower().strip()
            if q in seen_q and len(seen_q) < min(per, 12):
                continue
            seen_q.add(q)
            picked.append(row)
            if len(picked) >= per:
                break
        if len(picked) < per:
            chosen_q = {str(r.get("question") or "").lower().strip() for r in picked}
            for row in pool:
                if row in picked:
                    continue
                picked.append(row)
                if len(picked) >= per:
                    break
        chosen.extend(picked)
    rng.shuffle(chosen)
    with OUT.open("w", encoding="utf-8") as f:
        for row in chosen:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("WROTE", OUT, "rows", len(chosen), "unique_questions", len({r["question"] for r in chosen}))
    print("DRILLS", {k: sum(1 for r in chosen if drill_of(r) == k) for k in keys})


if __name__ == "__main__":
    main()
