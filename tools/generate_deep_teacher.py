"""Generate mechanism-level teacher answers grounded in coach_root_causes.json."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training" / "v2"))

from contract_validator import validate_coach_response  # noqa: E402
from generate_subq_dataset import SYSTEM_PROMPT, _call_subq, _compact_evidence  # noqa: E402
from root_causes import select_root_cause  # noqa: E402

QUESTION_SETS = {
    "standard": [
        "Я рано начинаю стримы, почему так происходит и что делать?",
        "Пальцы залипают на быстрых сериях, почему я опаздываю?",
        "Как мне реже промахиваться по дальним нотам, почему не дохожу?",
        "Я перелетаю на резких углах, в чём причина?",
        "Паникую на плотных участках карты, почему не успеваю читать?",
        "Почему точность проседает к концу карты?",
        "Почему разброс ударов большой, хотя средний тайминг ровный?",
        "Как выровнять тайминг и убрать ранние нажатия?",
        "Не получается читать паттерн заранее на плотной карте, что делать?",
        "Флоу-альт в хиддене рассыпается, почему?",
        "Контроль хайбпм джампов и ритма один-три, что тренировать?",
        "Я не умею играть, с чего начать и что улучшать?",
        "Изи мод или без модов — что лучше для тренировки?",
    ],
    "mania": [
        "На джеках пальцы зажимаются и нота уходит поздно, почему?",
        "Я раньше отпускаю длинные ноты, в чём причина?",
        "Руки работают неравномерно, крайние пальцы ошибаются — почему?",
        "Не могу синхронизировать левую и правую руку на аккордах, в чём дело?",
        "На низком BPM точность скачет и руки не совпадают, что делать?",
        "Триллы и крайние пальцы срываются, почему?",
    ],
}


def load_evidence(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8-sig"))


def build_user(evidence: dict[str, Any], playmode: str, question: str, allow: list[str]) -> str:
    base = (
        f"Вопрос игрока: {question}\n"
        f"Режим: {playmode}\n"
        f"Разрешённые drill ID: {', '.join(allow)}\n\n"
        f"coach_evidence.json:\n{json.dumps(_compact_evidence(evidence), ensure_ascii=False, indent=2)}"
    )
    cause = select_root_cause(evidence, question)
    if cause:
        base += (
            f"\n\nМеханизм из базы первопричин (используй как основу для «Почему так происходит», "
            f"перескажи живым языком и привяжи к цифрам из evidence, не выдумывая новых): {cause['mechanism']}\n"
            f"Рекомендуемое действие: {cause['action']}"
        )
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=180)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", default="training/v2/raw_deep_teacher.jsonl")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    done = set()
    out = ROOT / args.output
    if args.resume and out.is_file():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    row = json.loads(line)
                    done.add((row.get("replay_id"), row.get("question")))
                except Exception:
                    pass

    reg = json.loads((ROOT / "training/v2/drill_registry.json").read_text(encoding="utf-8"))
    files = sorted((ROOT / "dataset/evidence").rglob("*.json.gz"))
    std = [p for p in files if "std_" in p.name.lower()]
    mn = [p for p in files if "mania_" in p.name.lower()]
    # Spread evenly across the dataset instead of taking the first N files.
    step = lambda arr, n: [arr[int(i * len(arr) / n)] for i in range(n)] if arr else []
    chosen = step(std, args.limit // 2) + step(mn, args.limit - args.limit // 2)

    tasks = []
    cause_counts: dict[str, int] = {}
    for path in chosen:
        ev = load_evidence(path)
        playmode = (ev.get("meta") or {}).get("playmode") or "standard"
        allow = [d["id"] for d in reg["drills"] if d.get("playmode") == playmode]
        questions = QUESTION_SETS.get(playmode, QUESTION_SETS["standard"])
        # Pick the question whose grounded root cause is least represented so far.
        scored = []
        for q in questions:
            cause = select_root_cause(ev, q)
            cid = cause["id"] if cause else "none"
            scored.append((cause_counts.get(cid, 0), len(tasks) % len(questions), q, cause, cid))
        _, _, question, cause, cid = min(scored, key=lambda x: (x[0], x[1]))
        cause_counts[cid] = cause_counts.get(cid, 0) + 1
        tasks.append((path.name, ev, playmode, question, build_user(ev, playmode, question, allow), cause))
    print("[coverage]", json.dumps(cause_counts, ensure_ascii=False), flush=True)

    tasks = [t for t in tasks if (t[0], t[3]) not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = bad = err = 0
    with out.open("a" if args.resume else "w", encoding="utf-8", newline="\n") as fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_call_subq, [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ], timeout=120.0, retries=4): (rid, ev, playmode, q, cause)
            for rid, ev, playmode, q, user, cause in tasks
        }
        for fut in as_completed(futs):
            rid, ev, playmode, q, cause = futs[fut]
            try:
                text = fut.result()
                good, _ = validate_coach_response(text, ev, str(ROOT / "training/v2/drill_registry.json"))
                if good:
                    fh.write(json.dumps({
                        "replay_id": rid,
                        "playmode": playmode,
                        "question": q,
                        "evidence": ev,
                        "teacher_response": text,
                        "root_cause": cause["id"] if cause else "",
                        "provider": "deep-teacher",
                    }, ensure_ascii=False) + "\n")
                    fh.flush()
                    ok += 1
                else:
                    bad += 1
            except Exception as exc:  # noqa: BLE001
                err += 1
                if err <= 5:
                    print("[err]", rid, str(exc)[:120], file=sys.stderr)
    print(json.dumps({"tasks": len(tasks), "written": ok, "invalid": bad, "errors": err, "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
