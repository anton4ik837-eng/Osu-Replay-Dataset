"""Filter Beam Contributor teacher answers with the contract validator and append chat rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training" / "v2"))

from filter_distillation import filter_rows  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", default="training/v2/raw_beam_responses.jsonl")
    parser.add_argument("--chat", default="training/v2/raw_chat_teacher_beam.jsonl")
    parser.add_argument("--output", default="training/v2/train_beam_mixed.jsonl")
    parser.add_argument("--bad-log", default="training/v2/bad_rows_beam.jsonl")
    parser.add_argument("--drill-registry", default="training/v2/drill_registry.json")
    args = parser.parse_args()

    replay_path = ROOT / args.replay
    chat_path = ROOT / args.chat
    out_path = ROOT / args.output
    bad_path = ROOT / args.bad_log
    registry_path = ROOT / args.drill_registry

    replay_rows = load_jsonl(replay_path)
    clean, bad = filter_rows(replay_rows, str(registry_path))
    chat_rows = [r for r in load_jsonl(chat_path) if r.get("kind") == "chat"]
    # Keep one row per (replay_id, question) and avoid duplicate chat questions.
    seen = set()
    merged = []
    for row in clean + chat_rows:
        key = (row.get("kind") or "replay", row.get("replay_id"), row.get("question"))
        if key in seen:
            continue
        seen.add(key)
        merged.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n", encoding="utf-8")
    bad_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bad) + "\n", encoding="utf-8")
    print(json.dumps({
        "replay_raw": len(replay_rows),
        "replay_clean": len(clean),
        "replay_bad": len(bad),
        "chat": len(chat_rows),
        "total": len(merged),
        "output": str(out_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
