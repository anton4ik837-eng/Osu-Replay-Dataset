from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DRILL_BY_TAG = {
    "underaim": ["D-STD-AIM-01"],
    "overaim": ["D-STD-AIM-02"],
    "reading_panic": ["D-STD-READ-01"],
    "finger_lock": ["D-STD-RHY-01", "D-STD-TAP-01"],
    "stamina_drain": ["D-STD-TAP-01", "D-STD-RHY-01"],
    "jack_lock": ["D-MN-JACK-01", "D-MN-ACC-01"],
    "ln_early_release": ["D-MN-LN-01"],
    "ln_miss_tail": ["D-MN-LN-01"],
    "hand_desync": ["D-MN-IND-01", "D-MN-ACC-01"],
    "outer_finger_weakness": ["D-MN-IND-01", "D-MN-ACC-01"],
}

TAG_REASON = {
    "underaim": "курсор движется к цели, но не дотягивает до hit radius.",
    "overaim": "курсор перелетает цель, поэтому попадание срывается после прохода.",
    "reading_panic": "резкая смена направления перед нотой указывает на позднее чтение паттерна.",
    "finger_lock": "нажатие запаздывает при уже наведённом попадании.",
    "stamina_drain": "offset монотонно уходит в late, что похоже на потерю выносливости.",
    "jack_lock": "быстрые повторы в одной колонке уходят в late/пропуски, что похоже на зажатие или потерю контроля.",
    "ln_early_release": "длинная нота отпущена раньше окна релиза.",
    "ln_miss_tail": "удержание длинной ноты сорвалось до завершения хвоста.",
    "hand_desync": "разница оффсетов между руками на аккордах слишком большая.",
    "outer_finger_weakness": "крайние пальцы дают систематически худшую точность/пропуски.",
}

STANDARD_FORBIDDEN = {"колонк", "длинн", "ln", "long note"}
MANIA_FORBIDDEN = {"аим", "курсор", "сенс", "мыш", "планшет"}


def _load_registry(path: Path | None = None) -> dict[str, dict[str, Any]]:
    registry_path = path or Path(__file__).with_name("drill_registry.json")
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    return {item["id"]: item for item in data.get("drills", [])}


def _fmt(value: Any) -> str:
    if value is None:
        return "нет данных"
    if isinstance(value, float):
        text = f"{value:.2f}".rstrip("0").rstrip(".")
        return text or "0"
    return str(value)


def _confidence(evidence: dict[str, Any]) -> str:
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim") or {}
    mania = evidence.get("mania") or {}
    incidents = evidence.get("critical_incidents") or []
    has_summary = summary.get("accuracy") is not None or summary.get("score") is not None
    metric_count = sum(1 for v in list(tapping.values()) + list((aim or {}).values()) + list((mania or {}).values()) if v is not None)
    if not has_summary or (metric_count == 0 and not incidents):
        return "Недостаточно данных"
    if has_summary and metric_count >= 4 and len(incidents) >= 3:
        return "Высокая"
    if has_summary and (metric_count >= 2 or incidents):
        return "Средняя"
    return "Недостаточно данных"


def _dominant_tag(incidents: list[dict[str, Any]]) -> str | None:
    counts: dict[str, int] = {}
    for incident in incidents:
        tag = incident.get("auto_tag")
        if tag:
            counts[tag] = counts.get(tag, 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _missing(evidence: dict[str, Any]) -> list[str]:
    missing = []
    playmode = ((evidence.get("meta") or {}).get("playmode"))
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim") or {}
    mania = evidence.get("mania") or {}
    if summary.get("ur") is None:
        missing.append("UR")
    if tapping.get("mean_offset_ms") is None or tapping.get("std_dev_ms") is None:
        missing.append("тайминг-статистика (mean/std offset)")
    if playmode == "standard" and aim.get("avg_snap_error_px") is None:
        missing.append("aim-ошибка курсора")
    if playmode == "mania" and not mania.get("column_bias_ms"):
        missing.append("смещения по колонкам")
    if not (evidence.get("critical_incidents") or []):
        missing.append("critical_incidents")
    return missing


def _verdict(playmode: str | None, tag: str | None) -> str:
    if not tag:
        return "По доступным данным явный паттерн ошибки не подтверждён."
    if playmode == "mania":
        return f"Основной паттерн ошибки в mania: {tag}."
    return f"Основной паттерн ошибки в standard: {tag}."


def build_b0_answer(evidence: dict[str, Any], question: str | None = None) -> str:
    registry = _load_registry()
    incidents = evidence.get("critical_incidents") or []
    meta = evidence.get("meta") or {}
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim") or {}
    mania = evidence.get("mania") or {}
    playmode = meta.get("playmode")
    tag = _dominant_tag(incidents)
    confidence = _confidence(evidence)
    missing = _missing(evidence)

    evidence_lines = [
        f"- accuracy={_fmt(summary.get('accuracy'))}, miss={_fmt(summary.get('count_miss'))}, combo={_fmt(summary.get('combo'))}/{_fmt(summary.get('max_combo'))}, UR={_fmt(summary.get('ur'))}.",
        f"- timing: mean_offset_ms={_fmt(tapping.get('mean_offset_ms'))}, std_dev_ms={_fmt(tapping.get('std_dev_ms'))}, bias={_fmt(tapping.get('bias'))}.",
    ]
    if playmode == "standard":
        evidence_lines.append(
            f"- aim: avg_snap_error_px={_fmt(aim.get('avg_snap_error_px'))}, overshoot_ratio={_fmt(aim.get('overshoot_ratio'))}, undershoot_ratio={_fmt(aim.get('undershoot_ratio'))}."
        )
    else:
        evidence_lines.append(
            f"- mania: key_count={_fmt(mania.get('key_count'))}, ln_release_mean_offset_ms={_fmt(mania.get('ln_release_mean_offset_ms'))}, hand_balance_ratio={_fmt(mania.get('hand_balance_ratio'))}, column_bias_ms={_fmt(mania.get('column_bias_ms'))}."
        )

    if incidents:
        top = incidents[0]
        if playmode == "mania":
            evidence_lines.append(
                f"- top incident: t={_fmt(top.get('time_ms'))}ms, column={_fmt(top.get('column'))}, type={_fmt(top.get('object_type'))}, tag={_fmt(top.get('auto_tag'))}, judgement={_fmt(top.get('judgement'))}, offset_ms={_fmt(top.get('offset_ms'))}, release_offset_ms={_fmt(top.get('release_offset_ms'))}."
            )
        else:
            evidence_lines.append(
                f"- top incident: t={_fmt(top.get('time_ms'))}ms, type={_fmt(top.get('object_type'))}, tag={_fmt(top.get('auto_tag'))}, judgement={_fmt(top.get('judgement'))}, offset_ms={_fmt(top.get('offset_ms'))}, cursor_distance_px={_fmt(top.get('cursor_distance_px'))}, hit_radius_px={_fmt(top.get('hit_radius_px'))}."
            )
    if missing:
        evidence_lines.append(f"- не хватает данных: {', '.join(missing)}.")

    why = TAG_REASON.get(tag, "Нужен более полный разбор по таймингам и инцидентам, чтобы уверенно назвать причину.")
    drill_ids = DRILL_BY_TAG.get(tag, ["D-STD-RHY-01"] if playmode == "standard" else ["D-MN-ACC-01"])
    drills = []
    for drill_id in drill_ids[:2]:
        drill = registry.get(drill_id)
        if drill and drill.get("playmode") == playmode:
            drills.append(f"{drill_id} — {drill['method']}")
    if not drills:
        fallback = "D-STD-RHY-01" if playmode == "standard" else "D-MN-ACC-01"
        drill = registry.get(fallback)
        if drill:
            drills.append(f"{fallback} — {drill['method']}")

    lines = [
        f"Вердикт: {_verdict(playmode, tag)}",
        "Доказательства:",
        *evidence_lines[:4],
        f"Почему: {why}",
        "Упражнение: " + " | ".join(drills),
        f"Уверенность: {confidence}",
    ]
    if question:
        lines.insert(1, f"Вопрос: {question.strip()}")
    return "\n".join(lines)


def generate_verdict(evidence: dict[str, Any], question: str | None = None) -> str:
    """Compatibility alias for dataset generation."""
    return build_b0_answer(evidence, question=question)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--question")
    args = parser.parse_args()
    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    print(build_b0_answer(evidence, question=args.question))


if __name__ == "__main__":
    main()
