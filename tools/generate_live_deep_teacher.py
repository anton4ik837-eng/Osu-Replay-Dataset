"""Regenerate deep mechanism-level teacher answers for real live Discord questions."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training" / "v2"))

from contract_validator import validate_coach_response  # noqa: E402
from generate_deep_teacher import build_user  # noqa: E402
from generate_subq_dataset import _call_subq  # noqa: E402
from root_causes import select_root_cause  # noqa: E402

LIVE = ROOT / "training/v2/live_coach_log.jsonl"
OUT = ROOT / "training/v2/raw_live_deep.jsonl"
REGISTRY = str(ROOT / "training/v2/drill_registry.json")


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(OUT))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output
    reg = json.loads((ROOT / "training/v2/drill_registry.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in LIVE.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Deduplicate identical (player, question) repeats, keeping the latest evidence.
    dedup: dict[tuple[str, str], dict] = {}
    for row in rows:
        dedup[(str(row.get("player")), str(row.get("question")))] = row
    tasks = []
    for row in dedup.values():
        ev = row.get("evidence") or {}
        playmode = (ev.get("meta") or {}).get("playmode") or row.get("playmode") or "standard"
        question = str(row.get("question") or "")
        allow = [d["id"] for d in reg["drills"] if d.get("playmode") == playmode]
        tasks.append((row, playmode, question, build_user(ev, playmode, question, allow)))

    ok = bad = err = 0
    with out.open("w", encoding="utf-8", newline="\n") as fh, ThreadPoolExecutor(max_workers=2) as pool:
        futs = {
            pool.submit(_call_subq, [
                {"role": "system", "content": __import__("generate_subq_dataset").SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ], timeout=120.0, retries=4): (row, playmode, question)
            for row, playmode, question, user in tasks
        }
        for fut in as_completed(futs):
            row, playmode, question = futs[fut]
            ev = row.get("evidence") or {}
            try:
                text = fut.result()
                good, _ = validate_coach_response(text, ev, REGISTRY)
                if good:
                    cause = select_root_cause(ev, question)
                    fh.write(json.dumps({
                        "replay_id": f"live_{row.get('timestamp', '')[:19]}",
                        "playmode": playmode,
                        "player": row.get("player"),
                        "question": question,
                        "evidence": ev,
                        "teacher_response": text,
                        "root_cause": cause["id"] if cause else "",
                        "source": "live_discord_deep",
                        "provider": "deep-teacher",
                    }, ensure_ascii=False) + "\n")
                    fh.flush()
                    ok += 1
                else:
                    bad += 1
            except Exception as exc:  # noqa: BLE001
                err += 1
                print("[err]", row.get("player"), str(exc)[:120], file=sys.stderr)
    print(json.dumps({"tasks": len(tasks), "written": ok, "invalid": bad, "errors": err, "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
