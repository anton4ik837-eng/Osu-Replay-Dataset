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


def coach(event):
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
        "what_works": strengths,
        "what_needs_work": weaknesses,
        "recommendations": advice,
        "interpretation_notes": [
            "Интервалы между нажатиями зависят от ритма и плотности карты; их разброс сам по себе не равен ошибке тайминга.",
            "Сравнение 8-секундных сегментов показывает изменение ввода внутри этого реплея, а не объективный уровень игрока.",
        ],
        "not_evaluated_without_beatmap": unavailable,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-file", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    event = json.loads(args.event_file.read_text(encoding="utf-8"))
    if event.get("replay_id") != args.event_file.stem:
        raise ValueError("Replay ID does not match event filename.")
    report = coach(event)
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
