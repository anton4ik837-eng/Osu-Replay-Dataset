"""Generate validated deep teacher answers for bot-collected replay evidence."""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training" / "v2"))
sys.path.insert(0, str(ROOT / "tools"))

from contract_validator import validate_coach_response  # noqa: E402
from generate_deep_teacher import build_user  # noqa: E402
from generate_subq_dataset import SYSTEM_PROMPT, _call_subq  # noqa: E402
from root_causes import select_root_cause  # noqa: E402

INDEX = Path(r"F:\osu-verify-bot\metadata\bot_collected_index.jsonl")
REGISTRY = str(ROOT / "training" / "v2" / "drill_registry.json")

STD_QUESTIONS = [
    "как перестать рано жать стримы?",
    "как улучшить наведение и реже промахиваться по дальним нотам?",
    "почему я теряю точность и как выровнять тайминг?",
    "как научиться играть флоу и не зажиматься?",
    "как перестать терять комбо на концах карт?",
]
MANIA_QUESTIONS = [
    "как перестать зажиматься на джеках и длинных нотах?",
    "почему руки работают неравномерно и крайние пальцы ошибаются?",
    "как улучшить точность на плотных паттернах?",
]


def normalize_evidence(ev: dict) -> dict:
    """Bring collector evidence to the coach evidence contract used by validator and SFT."""
    meta = dict(ev.get("meta") or {})
    mode = str(meta.get("playmode") or "standard")
    meta["playmode"] = "mania" if mode == "mania" else "standard"
    stats = ev.get("replay_stats") or {}
    summary = dict(ev.get("summary") or {})
    if stats.get("ur") is not None:
        summary["ur"] = stats["ur"]
    mean = stats.get("mean_offset_ms")
    bias = "early" if mean is not None and mean < -5 else ("late" if mean is not None and mean > 5 else "balanced")
    out = {
        "meta": meta,
        "summary": summary,
        "tapping": {
            "mean_offset_ms": mean,
            "std_dev_ms": stats.get("std_dev_ms"),
            "bias": bias,
            "finger_ratio_k1_k2": stats.get("finger_ratio_k1_k2"),
            "stamina_decay_slope": stats.get("stamina_decay_slope"),
        },
        "aim": {
            "avg_snap_error_px": stats.get("avg_snap_error_px"),
            "cursor_speed_variance": stats.get("cursor_speed_variance"),
            "overshoot_ratio": stats.get("overshoot_ratio"),
            "undershoot_ratio": stats.get("undershoot_ratio"),
        },
        "critical_incidents": [
            {k: v for k, v in it.items() if v is not None}
            for it in (ev.get("incidents") or [])[:5]
        ],
        "focus_window_ms": ev.get("focus_window_ms"),
    }
    if meta["playmode"] == "mania":
        out["mania"] = {
            "key_count": stats.get("key_count"),
            "column_bias_ms": stats.get("column_bias_ms"),
            "column_ur": stats.get("column_ur"),
            "ln_release_mean_offset_ms": stats.get("ln_release_mean_offset_ms"),
            "hand_balance_ratio": stats.get("hand_balance_ratio"),
        }
    return out


def choose_question(ev: dict, idx: int) -> str:
    meta = ev.get("meta") or {}
    mode = meta.get("playmode") or "standard"
    pool = MANIA_QUESTIONS if mode == "mania" else STD_QUESTIONS
    tapping = ev.get("tapping") or {}
    aim = ev.get("aim") or {}
    if mode == "standard":
        bias = tapping.get("bias")
        if bias in ("early", "late") and abs(float(tapping.get("mean_offset_ms") or 0)) > 8:
            return STD_QUESTIONS[0] if bias == "early" else STD_QUESTIONS[2]
        snap = aim.get("avg_snap_error_px")
        if snap is not None and float(snap) > 60:
            return STD_QUESTIONS[1]
    return pool[idx % len(pool)]


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="training/v2/raw_collected_deep.jsonl")
    p.add_argument("--limit", type=int, default=140)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    out = Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output
    reg = json.loads((ROOT / "training" / "v2" / "drill_registry.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in INDEX.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_player: dict[str, list[dict]] = defaultdict(list)
    seen_sha: set[str] = set()
    for row in rows:
        ev_path = row.get("evidence_path")
        sha = row.get("sha256")
        if not ev_path or not sha or sha in seen_sha or not Path(ev_path).is_file():
            continue
        seen_sha.add(sha)
        by_player[str(row.get("username") or row.get("osu_id"))].append(row)
    # Round-robin across players so one account does not dominate the corpus.
    picked: list[dict] = []
    names = sorted(by_player)
    i = 0
    while len(picked) < args.limit and any(by_player[n] for n in names):
        name = names[i % len(names)]
        if by_player[name]:
            picked.append(by_player[name].pop(0))
        i += 1
    print(f"PLAYERS {len(names)} SELECTED {len(picked)}", flush=True)

    tasks = []
    for idx, row in enumerate(picked):
        raw_ev = json.loads(gzip.open(row["evidence_path"], "rt", encoding="utf-8").read())
        ev = normalize_evidence(raw_ev)
        mode = (ev.get("meta") or {}).get("playmode") or "standard"
        question = choose_question(ev, idx)
        allow = [d["id"] for d in reg["drills"] if d.get("playmode") == mode]
        user = build_user(ev, mode, question, allow)
        tasks.append((row, ev, mode, question, user))

    ok = bad = err = 0
    with out.open("w", encoding="utf-8", newline="\n") as fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_call_subq, [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ], timeout=120.0, retries=3): (row, ev, mode, question)
            for row, ev, mode, question, user in tasks
        }
        for fut in as_completed(futs):
            row, ev, mode, question = futs[fut]
            try:
                text = fut.result()
                good, _ = validate_coach_response(text, ev, REGISTRY)
                if good:
                    cause = select_root_cause(ev, question)
                    fh.write(json.dumps({
                        "replay_id": f"bot_{row['sha256'][:12]}",
                        "playmode": mode,
                        "player": row.get("username"),
                        "question": question,
                        "evidence": ev,
                        "teacher_response": text,
                        "root_cause": cause["id"] if cause else "",
                        "source": "bot_collected_deep",
                        "provider": "deep-teacher",
                    }, ensure_ascii=False) + "\n")
                    fh.flush()
                    ok += 1
                else:
                    bad += 1
            except Exception as exc:
                err += 1
                print("[err]", row.get("username"), str(exc)[:100], file=sys.stderr)
    print(json.dumps({"written": ok, "invalid": bad, "errors": err, "output": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
