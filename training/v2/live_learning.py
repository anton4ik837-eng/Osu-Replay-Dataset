"""Collect validated live coach answers as SFT examples for later retraining.

Answers are appended to live_coach_log.jsonl in a format directly compatible with
train_sft.py (`evidence`, `question`, `teacher_response`). Training is offline:
this module only accumulates examples, it never updates model weights at runtime.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_LOG = Path(__file__).with_name("live_coach_log.jsonl")
DEFAULT_SFT = Path(__file__).with_name("train_live.jsonl")
ALLOWED_ENGINES = {"b1", "b1_local_gguf", "b1_http"}


def _log_path(path: Path | str | None = None) -> Path:
    if path is not None:
        return Path(path)
    env = os.environ.get("COACH_V2_LIVE_LOG")
    return Path(env) if env else DEFAULT_LOG


def _digest(row: dict[str, Any]) -> str:
    payload = json.dumps(
        [row.get("player"), row.get("question"), row.get("evidence"), row.get("teacher_response")],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _b1_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only genuine B1 generations; old logs remain untouched on disk."""
    return [row for row in rows if str(row.get("engine") or "") in ALLOWED_ENGINES]


def log_coach_answer(
    *,
    evidence: dict[str, Any],
    question: str | None,
    answer_text: str,
    engine: str,
    player: str | None = None,
    validation: str = "ok",
    source: str = "live_discord",
    path: Path | str | None = None,
) -> bool:
    """Append one validated answer; returns False if it is empty or already logged."""
    if engine not in ALLOWED_ENGINES:
        return False
    if not isinstance(evidence, dict) or not evidence or not answer_text or len(answer_text.strip()) < 80:
        return False
    log_path = _log_path(path)
    row = {
        "schema": "osu-coach-live-v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "player": player or (evidence.get("meta") or {}).get("player"),
        "playmode": (evidence.get("meta") or {}).get("playmode"),
        "replay_count": (evidence.get("meta") or {}).get("replay_count") or 1,
        "engine": engine,
        "validation": validation,
        "source": source,
        "question": question,
        "evidence": evidence,
        "teacher_response": answer_text,
    }
    digest = _digest(row)
    existing = _read_rows(log_path)
    if any(_digest(item) == digest for item in existing):
        return False
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return True


def count_examples(path: Path | str | None = None) -> int:
    return len(_b1_rows(_read_rows(_log_path(path))))


def stats(path: Path | str | None = None) -> dict[str, Any]:
    rows = _b1_rows(_read_rows(_log_path(path)))
    engines: dict[str, int] = {}
    players: set[str] = set()
    replay_total = 0
    last_timestamp = None
    for row in rows:
        engine = str(row.get("engine") or "unknown")
        engines[engine] = engines.get(engine, 0) + 1
        player = row.get("player")
        if player:
            players.add(str(player))
        count = row.get("replay_count")
        if isinstance(count, int):
            replay_total += count
        if row.get("timestamp"):
            last_timestamp = row["timestamp"]
    return {
        "examples": len(rows),
        "unique_players": len(players),
        "replays_total": replay_total,
        "engines": engines,
        "last_timestamp": last_timestamp,
        "log_path": str(_log_path(path)),
    }


def build_sft_dataset(
    *,
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
    min_chars: int = 80,
) -> int:
    """Export accumulated live answers into a train_sft.py-compatible JSONL."""
    rows = _b1_rows(_read_rows(_log_path(input_path)))
    out = Path(output_path) if output_path is not None else DEFAULT_SFT
    kept = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            evidence = row.get("evidence")
            text = row.get("teacher_response") or row.get("answer_text") or row.get("response")
            if not isinstance(evidence, dict) or not evidence:
                continue
            if not isinstance(text, str) or len(text.strip()) < min_chars:
                continue
            item = {
                "evidence": evidence,
                "question": row.get("question"),
                "teacher_response": text,
            }
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
            kept += 1
    return kept


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Inspect or export live coach learning examples")
    parser.add_argument("--input")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--build-sft", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.build_sft:
        count = build_sft_dataset(input_path=args.input, output_path=args.output)
        print(f"SFT examples exported: {count}")
    info = stats(args.input)
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
