from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from contract_validator import validate_coach_response


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _dominant_tag(evidence: dict[str, Any]) -> str | None:
    counts: dict[str, int] = {}
    for incident in evidence.get("critical_incidents") or []:
        tag = incident.get("auto_tag")
        if tag:
            counts[tag] = counts.get(tag, 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _verdict_tag_conflict(response_text: str, evidence: dict[str, Any]) -> str | None:
    tag = _dominant_tag(evidence)
    if not tag:
        return None
    verdict = ""
    for line in response_text.splitlines():
        if line.startswith("Вердикт:"):
            verdict = line.lower()
            break
    # if verdict names a known tag different from dominant, reject
    known = [
        "underaim", "overaim", "reading_panic", "finger_lock", "stamina_drain",
        "jack_lock", "ln_early_release", "ln_miss_tail", "hand_desync", "outer_finger_weakness",
    ]
    mentioned = [t for t in known if t in verdict]
    if mentioned and tag not in mentioned:
        return f"verdict tag conflict: dominant={tag} mentioned={','.join(mentioned)}"
    return None


def filter_rows(rows: list[dict[str, Any]], drill_registry: dict[str, Any] | str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clean = []
    bad = []
    for i, row in enumerate(rows):
        evidence = row.get("evidence") or row.get("input_evidence") or row.get("coach_evidence")
        response = row.get("response") or row.get("teacher_response") or row.get("output") or row.get("answer")
        if not isinstance(evidence, dict) or not isinstance(response, str):
            bad.append({"index": i, "reason": "missing evidence/response", "row": row})
            continue
        ok, reason = validate_coach_response(response, evidence, drill_registry)
        if not ok:
            bad.append({"index": i, "reason": reason, "response": response})
            continue
        conflict = _verdict_tag_conflict(response, evidence)
        if conflict:
            bad.append({"index": i, "reason": conflict, "response": response})
            continue
        clean.append(row)
    return clean, bad


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="raw_teacher_responses.jsonl")
    parser.add_argument("--output", required=True, help="train_clean.jsonl")
    parser.add_argument("--bad-log", default=None, help="bad_rows.jsonl (default: <output_dir>/bad_rows.jsonl)")
    parser.add_argument("--drill-registry", default=str(Path(__file__).with_name("drill_registry.json")))
    args = parser.parse_args()

    rows = _load_jsonl(Path(args.input))
    clean, bad = filter_rows(rows, args.drill_registry)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in clean) + ("\n" if clean else ""), encoding="utf-8")
    bad_path = Path(args.bad_log) if args.bad_log else out.parent / "bad_rows.jsonl"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bad) + ("\n" if bad else ""), encoding="utf-8")

    print(json.dumps({"input": len(rows), "clean": len(clean), "bad": len(bad), "output": str(out), "bad_log": str(bad_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
