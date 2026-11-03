#!/usr/bin/env python3
"""Evidence-based replay coach. No beatmap-dependent skill claims are fabricated."""
import argparse
import json
import math
import statistics
from pathlib import Path

BUTTON_KEYS = ("left1", "right1", "left2", "right2", "smoke")


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def extract_onsets(frames):
    """One onset per frame, so simultaneous key chords are not double-counted."""
    previous = {key: False for key in BUTTON_KEYS}
    times = []
    for frame in frames:
        buttons = frame.get("buttons")
        if not isinstance(buttons, dict):
            continue
        pressed = any(bool(buttons.get(k, False)) and not previous[k] for k in BUTTON_KEYS)
        for key in BUTTON_KEYS:
            previous[key] = bool(buttons.get(key, False))
        if pressed and finite(frame.get("time")):
            times.append(float(frame["time"]))
    return sorted(times)


def interval_stats(times):
    gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
    if not gaps:
        return {"count": 0, "median_ms": None, "iqr_ms": None, "p90_ms": None, "cv": None}
    mean = statistics.fmean(gaps)
    sd = statistics.pstdev(gaps)
    return {
        "count": len(gaps),
        "median_ms": round(statistics.median(gaps), 2),
        "iqr_ms": round(percentile(gaps, .75) - percentile(gaps, .25), 2),
        "p90_ms": round(percentile(gaps, .90), 2),
        "cv": round(sd / mean, 4) if mean else None,
    }


def make_sections(times, duration_ms, window_ms=8000):
    if not times:
        return []
    end = max(float(duration_ms or 0), times[-1] + 1)
    sections = []
    start = 0.0
    while start < end:
        stop = min(start + window_ms, end)
        local = [t for t in times if start <= t < stop]
        stats = interval_stats(local)
        sections.append({
            "start_ms": round(start), "end_ms": round(stop),
            "press_onsets": len(local), "intervals": stats,
        })
        start += window_ms
    return sections


def score_summary(event):
    score = event.get("score_result") or {}
    counts = score.get("counts") or {}
    accuracy = score.get("accuracy")
    if not finite(accuracy):
        return {"available": False}
    misses = counts.get("count_miss", 0)
    total = score.get("total_hits")
    miss_rate = 100 * misses / total if finite(misses) and finite(total) and total else None
    return {
        "available": True,
        "accuracy_percent": round(accuracy * 100, 3),
        "rank": score.get("rank"),
        "passed": score.get("passed"),
        "max_combo": score.get("max_combo"),
        "total_hits": total,
        "misses": misses,
        "miss_rate_percent": round(miss_rate, 3) if miss_rate is not None else None,
        "judgements": counts,
    }


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def map_aware_summary(matched):
    if not isinstance(matched, dict) or matched.get("schema_version") != 1:
        return None
    rows = matched.get("rows") or []
    valid = [row for row in rows if not row.get("miss") and finite(row.get("offset_ms"))]
    if not valid:
        return {
            "mode": matched.get("mode"), "matched_count": 0,
            "object_count": matched.get("object_count"), "note": "No object-to-input pairs were matched."
        }
    offsets = [float(row["offset_ms"]) for row in valid]
    absolute = [abs(value) for value in offsets]
    early = sum(value < 0 for value in offsets)
    late = sum(value > 0 for value in offsets)
    result = {
        "mode": matched.get("mode"), "object_count": matched.get("object_count"),
        "matched_count": len(valid), "miss_count": matched.get("miss_count"),
        "unmatched_press_count": matched.get("unmatched_press_count"),
        "median_abs_offset_ms": round(statistics.median(absolute), 2),
        "p90_abs_offset_ms": round(percentile(absolute, .90), 2),
        "mean_signed_offset_ms": round(statistics.fmean(offsets), 2),
        "offset_stddev_ms": round(statistics.pstdev(offsets), 2),
        "early_count": early, "late_count": late,
        "early_ratio": round(early / len(offsets), 4),
        "late_ratio": round(late / len(offsets), 4),
    }
    aim = [float(row["aim_error_px"]) for row in valid if finite(row.get("aim_error_px"))]
    if aim:
        result["aim_error_px"] = {
            "median": round(statistics.median(aim), 2),
            "p90": round(percentile(aim, .90), 2),
            "mean": round(statistics.fmean(aim), 2),
            "samples": len(aim),
        }

    ordered = sorted(valid, key=lambda row: row["time"])
    stream_runs, burst_runs, current = [], [], []
    for row in ordered:
        if not current:
            current = [row]
            continue
        gap = float(row["time"]) - float(current[-1]["time"])
        if 75 <= gap <= 250:
            current.append(row)
        else:
            if len(current) >= 4:
                stream_runs.append(current)
            elif 2 <= len(current) <= 3:
                burst_runs.append(current)
            current = [row]
    if len(current) >= 4:
        stream_runs.append(current)
    elif 2 <= len(current) <= 3:
        burst_runs.append(current)

    def run_stats(runs):
        output = []
        for run in runs:
            values = [float(row["offset_ms"]) for row in run]
            output.append({
                "start_ms": run[0]["time"], "end_ms": run[-1]["time"],
                "notes": len(run), "mean_abs_offset_ms": round(statistics.fmean(abs(v) for v in values), 2),
                "offset_stddev_ms": round(statistics.pstdev(values), 2),
                "drift_ms": round(values[-1] - values[0], 2),
            })
        return output

    result["stream_runs"] = run_stats(stream_runs)
    result["burst_runs"] = run_stats(burst_runs)
    sections = {}
    for row in valid:
        bucket = int(float(row["time"]) // 8000)
        sections.setdefault(bucket, []).append(row)
    result["sections_8s"] = [
        {"start_ms": bucket * 8000, "end_ms": (bucket + 1) * 8000,
         "objects": len(items),
         "mean_abs_offset_ms": round(statistics.fmean(abs(float(row["offset_ms"])) for row in items), 2),
         "offset_stddev_ms": round(statistics.pstdev(float(row["offset_ms"]) for row in items), 2)}
        for bucket, items in sorted(sections.items()) if len(items) >= 5
    ]
    return result


def load_video_knowledge(path):
    if not path.is_file():
        return []
    rows = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        item = json.loads(raw)
        if item.get("schema_version") != 1:
            raise ValueError(f"{path}:{line_no}: unsupported coach knowledge schema.")
        source = item.get("source") or {}
        if source.get("usage_permission") is not True or not source.get("video_id"):
            continue
        if item.get("skill") not in {
            "timing_level", "rhythm_stability", "aim_control",
            "reading_consistency", "stream_stability", "burst_control", "general"
        }:
            continue
        if not item.get("coach_claim") or not item.get("concept"):
            continue
        rows.append(item)
    return rows


def select_video_knowledge(knowledge, weaknesses, limit=5):
    if not knowledge or not weaknesses:
        return []
    triggers = {}
    for weakness in weaknesses:
        area = str(weakness.get("area", "")).lower()
        matched = set()
        if "offset" in area or "тайминг" in area or "попадания по времени" in area:
            matched.add("timing_level")
        if "ритм" in area or "интервал" in area or "частот" in area:
            matched.add("rhythm_stability")
        if "aim" in area or "курсор" in area:
            matched.add("aim_control")
        if "чтени" in area or "reading" in area:
            matched.add("reading_consistency")
        if "стрим" in area:
            matched.add("stream_stability")
        if "бурст" in area or "burst" in area:
            matched.add("burst_control")
        for skill in matched:
            triggers.setdefault(skill, []).append(str(weakness.get("area", "")))
    if not triggers:
        return []
    ranked = sorted(
        (item for item in knowledge if item.get("skill") in triggers or item.get("skill") == "general"),
        key=lambda item: ({"high": 0, "medium": 1, "low": 2}.get(item.get("confidence"), 3),
                          item.get("source", {}).get("video_id", ""),
                          item.get("source", {}).get("timestamp_seconds", 0))
    )
    selected = []
    seen = set()
    for item in ranked:
        skill = item.get("skill", "general")
        relevant = triggers.get(skill) or [area for areas in triggers.values() for area in areas]
        source = item.get("source") or {}
        key = (source.get("video_id"), source.get("timestamp_seconds"), item.get("concept"))
        if key in seen:
            continue
        seen.add(key)
        selected.append({
            "skill": skill,
            "concept": item.get("concept"),
            "coach_claim": item.get("coach_claim"),
            "rationale": item.get("rationale", ""),
            "practical_application": item.get("practical_application", ""),
            "triggered_by": relevant[:3],
            "source": {
                "url": source.get("url"),
                "video_id": source.get("video_id"),
                "timestamp_seconds": source.get("timestamp_seconds"),
            },
            "note": "Экспертная справка из проверенного видео; сверяй её с измерениями именно этого реплея."
        })
        if len(selected) >= limit:
            break
    return selected


def coach(event, matched=None, video_knowledge=None):
    frames = event.get("frames") or []
    if not frames:
        raise ValueError("No replay frames found.")
    times = extract_onsets(frames)
    overall = interval_stats(times)
    duration = event.get("duration_ms")
    if not finite(duration):
        duration = max((f.get("time", 0) for f in frames if finite(f.get("time"))), default=0)
    sections = make_sections(times, duration)
    score = score_summary(event)
    strengths, weaknesses, advice = [], [], []
    cv = overall["cv"]
    map_aware = map_aware_summary(matched)
    if map_aware and map_aware.get("matched_count", 0) >= 8:
        timing_std = map_aware.get("offset_stddev_ms")
        median_abs = map_aware.get("median_abs_offset_ms")
        if timing_std is not None and timing_std <= 25:
            strengths.append({"area": "Стабильность hit offset", "evidence": f"Стандартное отклонение offset: {timing_std:.1f} мс на {map_aware['matched_count']} сопоставленных объектах."})
        elif timing_std is not None and timing_std >= 55:
            weaknesses.append({"area": "Нестабильность hit offset", "evidence": f"Стандартное отклонение offset: {timing_std:.1f} мс; сравни участки карты и одинаковые ритмические рисунки."})
            advice.append("Раздели ошибки тайминга на постоянный сдвиг и колебания: сначала проверь знак и величину среднего offset, затем сравни одинаковые паттерны.")
        if median_abs is not None and median_abs >= 45:
            weaknesses.append({"area": "Большая ошибка попадания по времени", "evidence": f"Медиана абсолютного hit offset: {median_abs:.1f} мс."})
        if map_aware.get("aim_error_px"):
            aim = map_aware["aim_error_px"]
            advice.append(f"Ошибка курсора относительно центра цели: медиана {aim['median']:.1f} px, P90 {aim['p90']:.1f} px по {aim['samples']} попаданиям. Сравни с размером круга (CS) и отдельно проверь крупные прыжки.")
        for run in (map_aware.get("stream_runs", []) if map_aware.get("mode") == "standard" else []):
            if run["offset_stddev_ms"] >= 55:
                weaknesses.append({"area": "Стабильность стрима", "evidence": f"Стрим {run['start_ms']/1000:.1f}–{run['end_ms']/1000:.1f} с: {run['notes']} нот, SD offset {run['offset_stddev_ms']:.1f} мс, drift {run['drift_ms']:+.1f} мс."})
                advice.append(f"Перепроверь стрим {run['start_ms']/1000:.1f}–{run['end_ms']/1000:.1f} с отдельно: сравни вход, середину и последние ноты.")
        map_sections = map_aware.get("sections_8s", [])
        if len(map_sections) >= 3:
            best = min(map_sections, key=lambda item: item["mean_abs_offset_ms"])
            worst = max(map_sections, key=lambda item: item["mean_abs_offset_ms"])
            if worst["mean_abs_offset_ms"] >= best["mean_abs_offset_ms"] * 1.7 and worst["mean_abs_offset_ms"] - best["mean_abs_offset_ms"] >= 15:
                weaknesses.append({"area": "Участок с ухудшением тайминга", "evidence": f"{worst['start_ms']/1000:.0f}–{worst['end_ms']/1000:.0f} с: средняя |offset| {worst['mean_abs_offset_ms']:.1f} мс; лучший участок {best['start_ms']/1000:.0f}–{best['end_ms']/1000:.0f} с: {best['mean_abs_offset_ms']:.1f} мс."})
                advice.append(f"Разбери участок {worst['start_ms']/1000:.0f}–{worst['end_ms']/1000:.0f} с в сравнении с лучшим участком этой же карты.")

    if len(times) >= 12 and cv is not None:
        if cv <= .25:
            strengths.append({
                "area": "Ровность нажатий",
                "evidence": f"CV интервалов между нажатиями: {cv:.3f} — интервалы в целом ровные.",
            })
        elif cv >= .55:
            weaknesses.append({
                "area": "Разброс интервалов ввода",
                "evidence": f"CV интервалов: {cv:.3f}; частота нажатий заметно меняется; это не измеренная ошибка попаданий.",
            })
            advice.append("Разбери фрагменты с одинаковым ритмическим рисунком. Общий разброс может быть вызван сменой паттернов карты, поэтому не пытайся механически выровнять все нажатия подряд.")
        else:
            strengths.append({
                "area": "Ритм",
                "evidence": f"CV интервалов: {cv:.3f}; выраженного разброса по всей карте нет, но есть запас для стабильности.",
            })
    elif len(times) < 12:
        weaknesses.append({
            "area": "Недостаточно данных для оценки ритма",
            "evidence": f"Найдено всего {len(times)} отдельных нажатий; статистика интервалов ненадёжна.",
        })

    if overall["p90_ms"] is not None and overall["median_ms"] is not None:
        ratio = overall["p90_ms"] / max(overall["median_ms"], 1)
        if ratio >= 2.5:
            weaknesses.append({
                "area": "Длинные паузы между нажатиями",
                "evidence": f"90-й перцентиль интервала {overall['p90_ms']:.1f} мс против медианы {overall['median_ms']:.1f} мс.",
            })
            advice.append("Проверь участки с длинными паузами: это могут быть реальные пропуски активности или особенности карты; сравни их с объектами карты прежде чем менять технику.")
        else:
            strengths.append({
                "area": "Непрерывность ввода",
                "evidence": f"90-й перцентиль интервала {overall['p90_ms']:.1f} мс; длинные разрывы не доминируют в статистике.",
            })

    active_sections = [s for s in sections if s["press_onsets"] >= 5 and s["intervals"]["cv"] is not None]
    if len(active_sections) >= 3:
        ranked = sorted(active_sections, key=lambda s: s["intervals"]["cv"])
        best, worst = ranked[0], ranked[-1]
        if worst["intervals"]["cv"] >= max(.35, best["intervals"]["cv"] * 1.8):
            weaknesses.append({
                "area": "Изменение частоты ввода по ходу карты",
                "evidence": f"В сегменте {worst['start_ms']/1000:.0f}–{worst['end_ms']/1000:.0f} с CV {worst['intervals']['cv']:.3f}; лучший сегмент {best['start_ms']/1000:.0f}–{best['end_ms']/1000:.0f} с CV {best['intervals']['cv']:.3f}.",
            })
            advice.append(f"Перепроверь участок {worst['start_ms']/1000:.0f}–{worst['end_ms']/1000:.0f} с: там частота нажатий меняется сильнее, чем в лучшей части. Разбери его отдельно на повторяемые короткие фрагменты.")
        else:
            strengths.append({
                "area": "Стабильность между сегментами",
                "evidence": "Разброс интервалов в активных сегментах не показывает резкого ухудшения к концу.",
            })

    if score.get("available"):
        miss_rate = score.get("miss_rate_percent")
        if miss_rate is not None and miss_rate > 2:
            weaknesses.append({
                "area": "Промахи в этом прохождении",
                "evidence": f"{score['misses']} промахов из {score['total_hits']} судейств ({miss_rate:.2f}%).",
            })
            advice.append("Сопоставь промахи с конкретными объектами карты и их таймингом. Без карты нельзя определить, вызваны ли они чтением, скоростью, aim или ошибкой ввода.")
        elif miss_rate is not None:
            strengths.append({
                "area": "Контроль промахов",
                "evidence": f"Доля промахов в этом результате: {miss_rate:.2f}%.",
            })

    if not advice:
        advice.append("Сохрани текущий темп и проверь следующий реплей на более сложном участке: этот файл не даёт достаточных оснований назначать узкую тренировку.")

    mode = event.get("mode")
    if mode == "standard":
        unavailable = ["Точность aim относительно объектов", "Реальные ранние/поздние hit offsets", "Reading и сложность паттернов", "Отдельная стабильность streams и bursts"]
    else:
        unavailable = ["Реальные ранние/поздние hit offsets по каждой lane", "Reading и сложность lane-паттернов", "Отдельная стабильность jack/stream-паттернов"]
    return {
        "report_version": "0.1.0",
        "replay_id": event.get("replay_id"),
        "mode": mode,
        "verdict": "Экспериментальный разбор наблюдаемого ввода; не калиброванный рейтинг навыков.",
        "recorded_result": score,
        "overall_input": {
            "press_onsets": len(times),
            "intervals": overall,
            "duration_ms": round(float(duration)),
        },
        "sections": sections,
        "map_aware": map_aware,
        "what_works": strengths,
        "what_needs_work": weaknesses,
        "recommendations": advice,
        "interpretation_notes": [
            "Интервалы между нажатиями зависят от ритма и плотности карты; их разброс сам по себе не равен ошибке тайминга.",
            "Сравнение 8-секундных сегментов показывает изменение ввода внутри этого реплея, а не объективный уровень игрока.",
        ],
        "not_evaluated_without_beatmap": unavailable,
        "coach_video_references": select_video_knowledge(video_knowledge or [], weaknesses),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-file", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--matched-file", type=Path, help="Optional object-level match JSON. Auto-detected next to processed/events.")
    args = parser.parse_args()
    event = json.loads(args.event_file.read_text(encoding="utf-8"))
    if event.get("replay_id") != args.event_file.stem:
        raise ValueError("Replay ID does not match event filename.")
    matched_path = args.matched_file
    if matched_path is None:
        data_root = args.event_file.resolve().parents[2]
        candidate = data_root / "processed" / "matched" / (args.event_file.stem + ".json")
        if candidate.exists():
            matched_path = candidate
    matched = json.loads(matched_path.read_text(encoding="utf-8")) if matched_path and matched_path.exists() else None
    knowledge_path = args.event_file.resolve().parents[2] / "training" / "coach_video_knowledge.jsonl"
    video_knowledge = load_video_knowledge(knowledge_path)
    report = coach(event, matched, video_knowledge)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    try:
        main()
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise SystemExit(f"REPLAY COACH FAILED: {error}")
