#!/usr/bin/env python3
"""Evaluate the recorded result and observable input behaviour of one replay.

This script uses only the Python standard library. It does not pretend to infer
aim accuracy or hit offsets without the matching beatmap.
"""
import argparse
import json
import math
from pathlib import Path

try:
    from .replay_ids import is_valid_replay_id
except ImportError:
    from replay_ids import is_valid_replay_id


COUNT_KEYS = ("count_300", "count_100", "count_50", "count_geki", "count_katu", "count_miss")
BUTTON_KEYS = ("left1", "right1", "left2", "right2", "smoke")


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def get_accuracy(event, result):
    value = result.get("accuracy")
    if finite(value):
        return float(value)
    counts = result.get("counts") or {}
    c300 = counts.get("count_300") or 0
    c100 = counts.get("count_100") or 0
    c50 = counts.get("count_50") or 0
    miss = counts.get("count_miss") or 0
    if event.get("mode") == "standard":
        total = c300 + c100 + c50 + miss
        return (300 * c300 + 100 * c100 + 50 * c50) / (300 * total) if total else None
    geki = counts.get("count_geki") or 0
    katu = counts.get("count_katu") or 0
    total = geki + c300 + katu + c100 + c50 + miss
    return (320 * geki + 300 * c300 + 200 * katu + 100 * c100 + 50 * c50) / (320 * total) if total else None


def input_metrics(event):
    frames = event.get("frames") or []
    previous = {key: False for key in BUTTON_KEYS}
    press_times = []
    for frame in frames:
        buttons = frame.get("buttons")
        if not isinstance(buttons, dict):
            continue
        pressed = False
        for key in BUTTON_KEYS:
            current = bool(buttons.get(key, False))
            if current and not previous[key]:
                pressed = True
            previous[key] = current
        if pressed and finite(frame.get("time")):
            press_times.append(float(frame["time"]))

    gaps = [b - a for a, b in zip(press_times, press_times[1:]) if b > a]
    output = {"press_onsets": len(press_times)}
    if gaps:
        ordered = sorted(gaps)
        middle = len(ordered) // 2
        median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        mean = sum(gaps) / len(gaps)
        variance = sum((x - mean) ** 2 for x in gaps) / len(gaps)
        output.update({
            "median_press_interval_ms": round(median, 3),
            "press_interval_iqr_ms": round(
                ordered[int(0.75 * (len(ordered) - 1))] - ordered[int(0.25 * (len(ordered) - 1))], 3
            ),
            "press_interval_cv": round(math.sqrt(variance) / mean, 4) if mean else None,
        })
    else:
        output.update({
            "median_press_interval_ms": None,
            "press_interval_iqr_ms": None,
            "press_interval_cv": None,
        })
    return output


def evaluate(event):
    result = event.get("score_result")
    if not isinstance(result, dict):
        raise ValueError(
            "This event file predates score-result extraction. Run git pull after the "
            "GitHub Actions extraction workflow finishes, then retry."
        )
    accuracy = get_accuracy(event, result)
    counts = result.get("counts") or {}
    cleaned_counts = {key: counts.get(key) for key in COUNT_KEYS}
    total_hits = result.get("total_hits")
    misses = counts.get("count_miss")
    miss_rate = (100.0 * misses / total_hits) if finite(misses) and finite(total_hits) and total_hits else None
    return {
        "replay_id": event.get("replay_id"),
        "mode": event.get("mode"),
        "recorded_result": {
            "rank": result.get("rank"),
            "passed": result.get("passed"),
            "accuracy_percent": round(accuracy * 100, 4) if accuracy is not None else None,
            "total_score": result.get("total_score"),
            "total_hits": total_hits,
            "miss_rate_percent": round(miss_rate, 4) if miss_rate is not None else None,
            "max_combo": result.get("max_combo"),
            "perfect_combo": result.get("perfect_combo"),
            "mods": result.get("mods"),
            "judgements": cleaned_counts,
        },
        "input_behaviour": input_metrics(event),
        "scope": {
            "recorded_result": "Actual score data stored in the .osr file.",
            "input_behaviour": "Descriptive replay-frame statistics, not a calibrated skill rating.",
            "not_evaluated": [
                "Aim hit error and hit timing offsets require the matching beatmap.",
                "Player skill/rank cannot be inferred from one replay without map difficulty context and reviewed labels.",
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-file", required=True, type=Path)
    args = parser.parse_args()
    event = json.loads(args.event_file.read_text(encoding="utf-8"))
    if event.get("replay_id") != args.event_file.stem or not is_valid_replay_id(event.get("replay_id"), event.get("mode")):
        raise ValueError("Replay ID or filename format is invalid.")
    print(json.dumps(evaluate(event), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise SystemExit(f"REPLAY EVALUATION FAILED: {error}")
