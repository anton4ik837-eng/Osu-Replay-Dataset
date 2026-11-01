#!/usr/bin/env python3
"""Extract schema-v1 numeric features from exact beatmap/object matches."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

PARSER_VERSION = "0.2.0"


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def mean(values):
    return round(float(statistics.fmean(values)), 6) if values else None


def median(values):
    return round(float(statistics.median(values)), 6) if values else None


def deviation(values):
    return round(float(statistics.pstdev(values)), 6) if values else None


def run_groups(rows):
    """Group consecutive note onsets; simultaneous Mania chords count as one onset."""
    ordered = sorted(rows, key=lambda row: float(row["time"]))
    onsets = []
    for row in ordered:
        timestamp = float(row["time"])
        if onsets and timestamp == onsets[-1][0]:
            onsets[-1][1].append(row)
        else:
            onsets.append([timestamp, [row]])

    groups, current = [], []
    for onset in onsets:
        if current:
            gap = onset[0] - current[-1][0]
            if not 0 < gap <= 250:
                if len(current) >= 2:
                    groups.append(current)
                current = []
        current.append(onset)
    if len(current) >= 2:
        groups.append(current)

    streams = [[row for _, chord in group for row in chord]
               for group in groups if len(group) >= 4]
    bursts = [[row for _, chord in group for row in chord]
              for group in groups if 2 <= len(group) <= 3]
    return streams, bursts


def extract(matched, beatmap):
    if matched.get("match_method", "").find("exact_osr_md5") != 0:
        raise ValueError("Only exact OSR checksum joins are accepted.")
    if matched.get("beatmap_md5") != beatmap.get("beatmap_md5"):
        raise ValueError("Matched replay and beatmap checksum differ.")
    mode = matched.get("mode")
    if mode not in ("standard", "mania"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    rows = matched.get("rows") or []
    valid = [r for r in rows if not r.get("miss") and finite(r.get("offset_ms")) and finite(r.get("time"))]
    offsets = [float(r["offset_ms"]) for r in valid]
    abs_offsets = [abs(v) for v in offsets]
    early = sum(v < 0 for v in offsets)
    late = sum(v > 0 for v in offsets)

    times = sorted(float(r["time"]) for r in valid)
    gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
    dense = [g for g in gaps if g <= 125]
    streams, bursts = run_groups(valid)
    stream_offsets = [float(r["offset_ms"]) for group in streams for r in group]
    burst_offsets = [float(r["offset_ms"]) for group in bursts for r in group]

    map_objects = beatmap.get("objects") or []
    map_times = [float(o["time"]) for o in map_objects if finite(o.get("time"))]
    map_gaps = [b - a for a, b in zip(map_times, map_times[1:]) if b > a]
    high_indices = {i for i in range(1, len(map_times)) if map_times[i] - map_times[i - 1] <= 125}
    low_indices = {i for i in range(1, len(map_times)) if map_times[i] - map_times[i - 1] >= 250}
    matched_by_index = {r.get("object_index"): r for r in rows if isinstance(r.get("object_index"), int)}
    def density_rate(indices):
        if not indices:
            return None
        hits = sum(1 for i in indices if (r := matched_by_index.get(i)) is not None and not r.get("miss"))
        return round(hits / len(indices), 6)

    aim = [float(r["aim_error_px"]) for r in valid if finite(r.get("aim_error_px"))]
    hold_count = sum(1 for o in map_objects if o.get("type") in ("hold", "slider") and mode == "mania" and o.get("type") == "hold")
    release_values = [r.get("release_miss") for r in rows if isinstance(r.get("release_miss"), bool)]
    unmatched = matched.get("unmatched_press_count")
    matched_count = matched.get("matched_count", len(valid))
    object_count = matched.get("object_count", beatmap.get("object_count", len(map_objects)))

    features = {
        "object_count": int(object_count) if finite(object_count) else len(map_objects),
        "matched_count": int(matched_count) if finite(matched_count) else len(valid),
        "miss_count": int(matched.get("miss_count", sum(1 for r in rows if r.get("miss"))) or 0),
        "median_abs_offset_ms": median(abs_offsets),
        "mean_offset_ms": mean(offsets),
        "offset_stddev_ms": deviation(offsets),
        "early_ratio": round(early / len(offsets), 6) if offsets else None,
        "late_ratio": round(late / len(offsets), 6) if offsets else None,
        "dense_pair_count": len(dense),
        "dense_jitter_ms": deviation([g for g in dense]) if dense else None,
        "unmatched_press_ratio": round(float(unmatched) / (float(unmatched) + float(matched_count)), 6)
            if finite(unmatched) and finite(matched_count) and float(unmatched) + float(matched_count) > 0 else None,
        "hold_count": hold_count,
        "release_miss_ratio": round(sum(release_values) / len(release_values), 6) if release_values else None,
        "stream_count": len(streams),
        "stream_note_count": sum(len(g) for g in streams),
        "stream_offset_stddev_ms": deviation(stream_offsets),
        "burst_count": len(bursts),
        "burst_offset_stddev_ms": deviation(burst_offsets),
        "mean_aim_error_px": mean(aim),
        "p95_aim_error_px": round(float(sorted(aim)[min(len(aim)-1, math.ceil(.95*len(aim))-1)]), 6) if aim else None,
        "high_density_hit_rate": density_rate(high_indices),
        "low_density_hit_rate": density_rate(low_indices),
        "approach_rate": float(beatmap["approach_rate"]) if finite(beatmap.get("approach_rate")) else None,
        "overall_difficulty": float(beatmap["overall_difficulty"]) if finite(beatmap.get("overall_difficulty")) else None,
        "circle_size": float(beatmap["circle_size"]) if finite(beatmap.get("circle_size")) else None,
        "bpm_estimate": float(beatmap["bpm_base"]) if finite(beatmap.get("bpm_base")) else None,
    }
    return {
        "schema_version": 1,
        "replay_id": matched["replay_id"],
        "mode": mode,
        "parser_version": PARSER_VERSION,
        "features": features,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("."))
    ap.add_argument("--limit", type=int, default=0, help="0 means all exact-joined replays")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    root = args.data_root
    out_dir = root / "processed" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    written, skipped, errors = 0, 0, []
    for path in sorted((root / "processed" / "matched").glob("*.json")):
        out = out_dir / path.name
        if out.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            matched = json.loads(path.read_text(encoding="utf-8"))
            md5 = matched.get("beatmap_md5")
            map_path = root / "processed" / "beatmaps" / f"{md5}.json" if md5 else None
            if not map_path or not map_path.is_file():
                skipped += 1
                continue
            beatmap = json.loads(map_path.read_text(encoding="utf-8"))
            result = extract(matched, beatmap)
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            written += 1
            if args.limit and written >= args.limit:
                break
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"{path.name}: {exc}")
    print(json.dumps({"written": written, "skipped": skipped, "errors": errors[:20]}, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
