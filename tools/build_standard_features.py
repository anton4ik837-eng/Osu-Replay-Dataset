#!/usr/bin/env python3
"""Join extracted Standard replay events to checksum-verified .osu maps.

Only unmodded Standard plays are feature-extracted in this first pass. Unsupported
mods or absent/mismatched maps are reported, never silently approximated.
"""
import hashlib
import bisect
import json
import math
import statistics
from pathlib import Path

EVENTS = Path("processed/events")
MAPS = Path("beatmaps")
OUT = Path("processed/features")
WINDOW = 150.0


def parse_osu(path):
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig", errors="replace")
    md5 = hashlib.md5(raw).hexdigest()
    mode = None
    cs = ar = od = None
    timing_points = []
    objects = []
    section = ""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if section == "General" and line.startswith("Mode:"):
            mode = int(line.split(":", 1)[1])
        elif section == "Difficulty":
            if ":" in line:
                k, v = line.split(":", 1)
                if k in ("CircleSize", "ApproachRate", "OverallDifficulty"):
                    try:
                        value = float(v)
                        if k == "CircleSize": cs = value
                        elif k == "ApproachRate": ar = value
                        else: od = value
                    except ValueError:
                        pass
        elif section == "TimingPoints":
            parts = line.split(",")
            if len(parts) >= 2:
                try:
                    beat = float(parts[1])
                    uninherited = len(parts) < 7 or parts[6].strip() == "1"
                    if beat > 0 and uninherited:
                        timing_points.append((float(parts[0]), beat))
                except ValueError:
                    pass
        elif section == "HitObjects":
            parts = line.split(",")
            if len(parts) >= 5:
                try:
                    x, y, t, kind = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                    if kind & 8:
                        continue
                    objects.append((t, x, y, "slider" if kind & 2 else "circle"))
                except ValueError:
                    pass
    timing_points.sort()
    objects.sort()
    if not timing_points:
        timing_points = [(0.0, 500.0)]
    timing_times = [point[0] for point in timing_points]
    def beat_length_at(t):
        return timing_points[max(0, bisect.bisect_right(timing_times, t) - 1)][1]
    return {"md5": md5, "mode": mode, "cs": cs, "ar": ar, "od": od,
            "timing_points": timing_points, "beat_length_at": beat_length_at,
            "objects": objects}


def onsets(frames):
    previous = 0
    result = []
    for frame in frames:
        buttons = frame.get("buttons") or {}
        current = sum((1 << i) for i, key in enumerate(("left1", "right1", "left2", "right2", "smoke"))
                      if buttons.get(key))
        if current & ~previous:
            t = frame.get("time")
            if isinstance(t, (int, float)) and math.isfinite(t):
                result.append((float(t), frame.get("x"), frame.get("y")))
        previous = current
    return result


def extract(event, beatmap):
    presses = onsets(event.get("frames", []))
    objects = beatmap["objects"]
    offsets, distances, stream_offsets, burst_offsets = [], [], [], []
    matched = []
    # Monotonic alignment prevents out-of-order press/object assignments.
    i = j = 0
    missed_objects = extra_presses = 0
    while i < len(objects) and j < len(presses):
        obj_t, obj_x, obj_y, kind = objects[i]
        press_t, px, py = presses[j]
        delta = press_t - obj_t
        if delta < -WINDOW:
            extra_presses += 1
            j += 1
            continue
        if delta > WINDOW:
            missed_objects += 1
            i += 1
            continue
        offsets.append(delta)
        if isinstance(px, (int, float)) and isinstance(py, (int, float)):
            distances.append(math.hypot(px - obj_x, py - obj_y))
        matched.append((obj_t, delta, kind))
        i += 1
        j += 1
    missed_objects += len(objects) - i
    extra_presses += len(presses) - j
    for i, (t, off, kind) in enumerate(matched):
        prev = matched[i - 1] if i else None
        nxt = matched[i + 1] if i + 1 < len(matched) else None
        if prev and 0 < t - prev[0] <= 250 and kind == prev[2]:
            stream_offsets.extend((off, prev[1]))
        if prev and 250 < t - prev[0] <= 500:
            burst_offsets.extend((off, prev[1]))
    gaps = [b[0] - a[0] for a, b in zip(matched, matched[1:]) if b[0] > a[0]]
    sections = []
    duration = float(event.get("duration_ms") or 0)
    for start in range(0, max(1, int(duration) + 8000), 8000):
        local = [off for t, off, _ in matched if start <= t < start + 8000]
        if local:
            sections.append({"start_ms": start, "end_ms": start + 8000,
                             "matched": len(local),
                             "median_abs_offset_ms": round(statistics.median(map(abs, local)), 3),
                             "offset_stddev_ms": round(statistics.pstdev(local), 3) if len(local) > 1 else None,
                             "local_bpm": round(60000 / beatmap["beat_length_at"](start + 4000), 3)})
    features = {
        "object_count": len(objects), "matched_count": len(offsets),
        "missed_object_count": missed_objects, "extra_press_count": extra_presses,
        "match_ratio": len(offsets) / len(objects) if objects else None,
        "median_abs_offset_ms": statistics.median(map(abs, offsets)) if offsets else None,
        "mean_offset_ms": statistics.mean(offsets) if offsets else None,
        "offset_stddev_ms": statistics.pstdev(offsets) if len(offsets) > 1 else None,
        "early_ratio": sum(v < 0 for v in offsets) / len(offsets) if offsets else None,
        "late_ratio": sum(v > 0 for v in offsets) / len(offsets) if offsets else None,
        "mean_aim_error_px": statistics.mean(distances) if distances else None,
        "p95_aim_error_px": sorted(distances)[min(len(distances)-1, math.ceil(.95*len(distances))-1)] if distances else None,
        "stream_offset_stddev_ms": statistics.pstdev(stream_offsets) if len(stream_offsets) > 1 else None,
        "burst_offset_stddev_ms": statistics.pstdev(burst_offsets) if len(burst_offsets) > 1 else None,
        "median_object_gap_ms": statistics.median(gaps) if gaps else None,
        "circle_size": beatmap["cs"], "approach_rate": beatmap["ar"],
        "overall_difficulty": beatmap["od"],
        "bpm_estimate": 60000 / beatmap["beat_length_at"](objects[0][0]) if objects else None,
    }
    return features, sections


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    totals = {"created": 0, "missing_map": 0, "bad_hash": 0, "unsupported": 0, "failed": 0}
    for path in sorted(EVENTS.glob("std_*.json")):
        try:
            event = json.loads(path.read_text(encoding="utf-8"))
            md5 = (event.get("beatmap_md5") or "").lower()
            map_path = MAPS / (md5 + ".osu")
            if len(md5) != 32 or not map_path.is_file():
                totals["missing_map"] += 1
                continue
            beatmap = parse_osu(map_path)
            if beatmap["md5"] != md5:
                totals["bad_hash"] += 1
                continue
            if beatmap["mode"] != 0 or (event.get("score_result") or {}).get("mods") not in (None, "", "NM"):
                totals["unsupported"] += 1
                continue
            features, sections = extract(event, beatmap)
            payload = {"schema_version": 2, "replay_id": event["replay_id"],
                       "mode": "standard", "parser_version": "standard-map-join-0.1.0",
                       "beatmap_md5": md5, "feature_provenance": "verified_osu_hitobjects_and_osr_frames",
                       "features": features, "sections": sections,
                       "limitations": ["Only unmodded Standard scores are currently supported.",
                                       "Slider heads are approximated as one object; slider ticks and repeats are not judged.",
                                       "Press matching is monotonic with a fixed 150 ms window; it is not a full osu! hit-window judge.",
                                       "Aim error uses cursor coordinates from the keypress frame and is not yet validated against replay rendering.",
                                       "Stream/burst groups use timing heuristics, not full geometric pattern classification.",
                                       "Reading/stamina/finger-control are not directly labeled by these features."]}
            (OUT / path.name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            totals["created"] += 1
        except Exception as exc:
            totals["failed"] += 1
            print("FAILED", path.name, str(exc))
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
