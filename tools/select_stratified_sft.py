"""Select a balanced, CPU-feasible SFT subset from the full validated corpus."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "training/v2/train_1p5b_final.jsonl"
OUTPUT = ROOT / "training/v2/train_1p5b_final_320.jsonl"


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=320)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rows = [json.loads(l) for l in SOURCE.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    by_player: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_player[str(row.get("player") or "unknown")].append(row)
    # Round-robin across players, shuffling within each player, to avoid one account dominating.
    for items in by_player.values():
        rng.shuffle(items)
    picked: list[dict] = []
    i = 0
    names = sorted(by_player)
    while len(picked) < min(args.limit, len(rows)) and any(by_player[n] for n in names):
        name = names[i % len(names)]
        if by_player[name]:
            picked.append(by_player[name].pop())
        i += 1
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as fh:
        for row in picked:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    causes = sorted({str(r.get("root_cause") or "") for r in picked if r.get("root_cause")})
    print(json.dumps({
        "rows": len(picked), "players": len(by_player), "root_causes": len(causes),
        "output": str(OUTPUT),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
