"""Evaluate a coach GGUF on real evidence: contract validity, clean text, exercise clarity, latency."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training" / "v2"))

from coach_engine import LocalGGUFRunner, _load_prompt, _load_registry, analyze  # noqa: E402
from contract_validator import validate_coach_response  # noqa: E402

QUESTIONS = {
    "standard": [
        "Почему я рано жму стримы?",
        "Как улучшить наведение и реже промахиваться по дальним нотам?",
        "Почему я теряю точность и как выровнять тайминг?",
        "Почему я теряю комбо на концах карт?",
    ],
    "mania": [
        "Как перестать зажиматься на джеках и длинных нотах?",
        "Почему руки работают неравномерно и крайние пальцы ошибаются?",
    ],
}
BAD_MENTION = re.compile(r"@\d|<@|@everyone|@here")
DRILL_ID = re.compile(r"\bD-(?:STD|MN)-[A-Z]+-\d{2}\b")


def load_evidence(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8-sig"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--print-samples", type=int, default=2)
    parser.add_argument("--raw", action="store_true", help="evaluate raw B1 text without align_drills_to_question")
    args = parser.parse_args()
    raw_runner = LocalGGUFRunner(args.gguf) if args.raw else None
    raw_registry = _load_registry(None) if args.raw else None
    raw_prompt = _load_prompt(None) if args.raw else None

    all_files = sorted((ROOT / "dataset" / "evidence").rglob("*.json.gz"))
    std = [p for p in all_files if "_std_" in p.name.lower() or "std_" in p.name.lower()]
    mn = [p for p in all_files if "mania_" in p.name.lower()]
    chosen = (std[: max(1, args.limit // 2)] + mn[: max(1, args.limit - args.limit // 2)])[: args.limit]
    if not chosen:
        chosen = all_files[: args.limit]

    results = []
    for idx, path in enumerate(chosen):
        ev = load_evidence(path)
        mode = (ev.get("meta") or {}).get("playmode") or "standard"
        q = QUESTIONS.get(mode, QUESTIONS["standard"])[idx % len(QUESTIONS.get(mode, QUESTIONS["standard"]))]
        t0 = time.time()
        if raw_runner is not None:
            text = raw_runner.generate(ev, q, raw_registry, raw_prompt,
                                       timeout=float(os.environ.get("COACH_V2_B1_DEADLINE", "28")))
            ok, reason = validate_coach_response(text, ev, raw_registry)
            out = {"engine": "b1_local_gguf", "ok": ok, "validation": reason, "text": text}
        else:
            out = analyze(ev, question=q, engine_mode="b1", gguf_path=args.gguf)
            text = str(out.get("text") or "")
        elapsed = time.time() - t0
        results.append({
            "file": path.name,
            "mode": mode,
            "question": q,
            "engine": out.get("engine"),
            "ok": bool(out.get("ok")),
            "validation": out.get("validation"),
            "mention_leak": bool(BAD_MENTION.search(text)),
            "drill_ids": sorted(set(DRILL_ID.findall(text))),
            "seconds": round(elapsed, 2),
            "text": text,
        })

    n = len(results)
    print(json.dumps({
        "gguf": args.gguf,
        "cases": n,
        "valid": sum(1 for r in results if r["ok"]),
        "b1_used": sum(1 for r in results if r["engine"] == "b1_local_gguf"),
        "mention_leaks": sum(1 for r in results if r["mention_leak"]),
        "with_drill": sum(1 for r in results if r["drill_ids"]),
        "avg_sec": round(sum(r["seconds"] for r in results) / max(1, n), 2),
        "max_sec": max(r["seconds"] for r in results) if results else 0,
    }, ensure_ascii=False))
    for r in results[: args.print_samples]:
        print("---", r["file"], r["question"], "ok=", r["ok"], "engine=", r["engine"], "sec=", r["seconds"])
        print(r["text"][:900])


if __name__ == "__main__":
    main()
