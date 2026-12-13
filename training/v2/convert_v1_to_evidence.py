from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
V2_DIR = Path(__file__).resolve().parent
for _p in (str(V2_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evidence_types import (
    Aim,
    CoachEvidence,
    CriticalIncident,
    ManiaStats,
    Meta,
    Summary,
    Tapping,
    hit_radius_px,
    normalize_evidence,
    validate_evidence,
)
from heuristic_tagger import annotate_incidents


def _read_json_gz(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    return json.loads(data.decode("utf-8"))


def _std_windows(od: float) -> dict[str, float]:
    return {"300": 80 - 6 * od, "100": 140 - 8 * od, "50": 200 - 10 * od}


def _mania_windows(od: float) -> dict[str, float]:
    return {
        "300": 64 - 3 * od,
        "200": 97 - 3 * od,
        "100": 127 - 3 * od,
        "50": 151 - 3 * od,
    }


def _judgement_from_offset(offset_ms: float | None, miss: bool, od: float, mode: str) -> str:
    if miss or offset_ms is None:
        return "miss"
    a = abs(float(offset_ms))
    if mode == "mania":
        w = _mania_windows(od)
        if a <= w["300"]:
            return "300"
        if a <= w["200"]:
            return "200"
        if a <= w["100"]:
            return "100"
        if a <= w["50"]:
            return "50"
        return "miss"
    w = _std_windows(od)
    if a <= w["300"]:
        return "300"
    if a <= w["100"]:
        return "100"
    if a <= w["50"]:
        return "50"
    return "miss"


def _safe_float(v: Any) -> float | None:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def _safe_int(v: Any) -> int | None:
    try:
        if v is None:
            return None
        return int(v)
    except Exception:
        return None


def _load_beatmap(beatmaps_dir: Path, beatmap_md5: str) -> dict[str, Any] | None:
    if not beatmap_md5:
        return None
    p = beatmaps_dir / f"{beatmap_md5}.json"
    if not p.exists():
        return None
    try:
        return _read_json_gz(p)
    except Exception:
        return None


def _summary_from_rows(rows: list[dict[str, Any]], mode: str, od: float) -> tuple[Summary, list[float]]:
    counts = {"300": 0, "100": 0, "50": 0, "miss": 0}
    offsets: list[float] = []
    for row in rows:
        miss = bool(row.get("miss"))
        off = _safe_float(row.get("offset_ms"))
        j = _judgement_from_offset(off, miss, od, mode)
        if j == "200":  # mania 200 counts toward 100 bucket in summary
            counts["100"] += 1
        else:
            counts[j] = counts.get(j, 0) + 1
        if not miss and off is not None:
            offsets.append(off)
    total = sum(counts.values())
    acc = None
    if total > 0:
        # standard-like weighting; good enough for v1 evidence
        acc = (counts["300"] + counts["100"] * (1 / 3) + counts["50"] * (1 / 6)) / total
    std = statistics.pstdev(offsets) if len(offsets) > 1 else (0.0 if offsets else None)
    ur = std * 10 if std is not None else None
    summary = Summary(
        score=None,
        accuracy=round(acc, 6) if acc is not None else None,
        combo=None,
        max_combo=None,
        count_300=counts["300"],
        count_100=counts["100"],
        count_50=counts["50"],
        count_miss=counts["miss"],
        ur=round(ur, 3) if ur is not None else None,
    )
    return summary, offsets


def _standard_kinematics(rows: list[dict[str, Any]], offsets: list[float]) -> tuple[Tapping, Aim, list[dict[str, Any]]]:
    mean_off = statistics.fmean(offsets) if offsets else None
    std_off = statistics.pstdev(offsets) if len(offsets) > 1 else (0.0 if offsets else None)
    left = 0
    right = 0
    aim_errors: list[float] = []
    overs = 0
    unders = 0
    aim_total = 0
    incidents: list[dict[str, Any]] = []
    for row in rows:
        key = str(row.get("press_key") or "").lower()
        if "left" in key:
            left += 1
        elif "right" in key:
            right += 1
        ae = _safe_float(row.get("aim_error_px"))
        miss = bool(row.get("miss"))
        if ae is not None:
            aim_errors.append(ae)
            # rough overshoot/undershoot proxy: compare to previous direction unavailable;
            # use large error as overshoot-ish when late in movement not known -> count as overshoot bucket only when very large
            if not miss:
                aim_total += 1
                if ae > 60:
                    overs += 1
                elif ae > 30:
                    unders += 1
        off = _safe_float(row.get("offset_ms"))
        if miss or (off is not None and abs(off) > 40) or (ae is not None and ae > 35):
            incidents.append({
                "time_ms": _safe_int(row.get("time")),
                "object_type": "slider" if str(row.get("type")) == "slider" else "circle",
                "judgement": "miss" if miss else ("50" if off is not None and abs(off) > 90 else "100"),
                "offset_ms": off,
                "cursor_distance_px": ae,
            })
    tapping = Tapping(
        mean_offset_ms=round(mean_off, 3) if mean_off is not None else None,
        std_dev_ms=round(std_off, 3) if std_off is not None else None,
        bias=None,
        finger_ratio_k1_k2=round(left / max(1, right), 4) if (left + right) > 0 else None,
        stamina_decay_slope=None,
    )
    aim = Aim(
        avg_snap_error_px=round(statistics.fmean(aim_errors), 3) if aim_errors else None,
        cursor_speed_variance=None,
        overshoot_ratio=round(overs / max(1, aim_total), 4) if aim_total else None,
        undershoot_ratio=round(unders / max(1, aim_total), 4) if aim_total else None,
    )
    return tapping, aim, incidents


def _mania_kinematics(rows: list[dict[str, Any]], offsets: list[float], key_count: int | None) -> tuple[Tapping | None, ManiaStats, list[dict[str, Any]]]:
    mean_off = statistics.fmean(offsets) if offsets else None
    std_off = statistics.pstdev(offsets) if len(offsets) > 1 else (0.0 if offsets else None)
    by_col: dict[int, list[float]] = {}
    incidents: list[dict[str, Any]] = []
    for row in rows:
        miss = bool(row.get("miss"))
        off = _safe_float(row.get("offset_ms"))
        lane = _safe_int(row.get("lane"))
        if lane is not None and off is not None and not miss:
            by_col.setdefault(lane, []).append(off)
        if miss or (off is not None and abs(off) > 45):
            incidents.append({
                "time_ms": _safe_int(row.get("time")),
                "object_type": "note",
                "column": lane,
                "judgement": "miss" if miss else ("50" if off is not None and abs(off) > 90 else "100"),
                "offset_ms": off,
            })
    k = int(key_count) if key_count else (max(by_col.keys()) + 1 if by_col else None)
    col_bias = None
    col_ur = None
    hand_balance = None
    if k:
        col_bias = []
        col_ur = []
        for i in range(k):
            vals = by_col.get(i, [])
            col_bias.append(round(statistics.fmean(vals), 3) if vals else None)
            col_ur.append(round(statistics.pstdev(vals) * 10, 3) if len(vals) > 1 else (0.0 if vals else None))
        left = [abs(v) for v in col_bias[: max(1, k // 2)] if v is not None]
        right = [abs(v) for v in col_bias[max(1, k // 2):] if v is not None]
        if left and right:
            hand_balance = round(statistics.fmean(left) / max(0.001, statistics.fmean(right)), 4)
    tapping = Tapping(
        mean_offset_ms=round(mean_off, 3) if mean_off is not None else None,
        std_dev_ms=round(std_off, 3) if std_off is not None else None,
        bias=None,
    )
    mania = ManiaStats(
        key_count=k,
        column_bias_ms=col_bias,
        column_ur=col_ur,
        ln_release_mean_offset_ms=None,
        hand_balance_ratio=hand_balance,
    )
    return tapping, mania, incidents


def convert_one(matched_path: Path, beatmaps_dir: Path) -> dict[str, Any] | None:
    obj = _read_json_gz(matched_path)
    mode = str(obj.get("mode") or "standard")
    if mode == "osu":
        mode = "standard"
    if mode not in ("standard", "mania"):
        return None
    beatmap = _load_beatmap(beatmaps_dir, str(obj.get("beatmap_md5") or ""))
    od = _safe_float((beatmap or {}).get("overall_difficulty")) or 5.0
    cs = _safe_float((beatmap or {}).get("circle_size")) or 5.0
    ar = _safe_float((beatmap or {}).get("approach_rate")) or od
    bpm = _safe_float((beatmap or {}).get("bpm_base"))
    key_count = _safe_int((beatmap or {}).get("keys")) or (int(cs) if mode == "mania" else None)

    rows = obj.get("rows") or []
    summary, offsets = _summary_from_rows(rows, mode, od)
    # prefer explicit miss_count if present
    if obj.get("miss_count") is not None:
        summary.count_miss = _safe_int(obj.get("miss_count"))

    incidents: list[dict[str, Any]] = []
    tapping = None
    aim = None
    mania = None
    if mode == "standard":
        tapping, aim, incidents = _standard_kinematics(rows, offsets)
        # enrich aim mean from top-level when rows lack
        if aim.avg_snap_error_px is None and obj.get("mean_aim_error_px") is not None:
            aim.avg_snap_error_px = round(float(obj["mean_aim_error_px"]), 3)
    else:
        tapping, mania, incidents = _mania_kinematics(rows, offsets, key_count)

    # bias
    if tapping and tapping.mean_offset_ms is not None:
        if tapping.mean_offset_ms <= -5:
            tapping.bias = "early"
        elif tapping.mean_offset_ms >= 5:
            tapping.bias = "late"
        else:
            tapping.bias = "balanced"

    tagged = annotate_incidents(incidents, playmode=mode, key_count=key_count, limit=5)
    critical = [CriticalIncident(**{k: it.get(k) for k in CriticalIncident.__annotations__.keys()}) for it in tagged]

    evidence = CoachEvidence(
        meta=Meta(
            player=None,
            playmode=mode,
            mod_str=None,
            bpm=bpm,
            ar=ar if mode == "standard" else None,
            od=od,
            cs=cs if mode == "standard" else None,
            star_rating=None,
        ),
        summary=summary,
        tapping=tapping,
        aim=aim if mode == "standard" else None,
        mania=mania if mode == "mania" else None,
        critical_incidents=critical,
        data_quality="deep",
    )
    result = evidence.to_dict()
    result["data_quality"] = "deep"
    from evidence_types import normalize_and_validate_evidence
    result = normalize_and_validate_evidence(result)
    # preserve flag
    result["data_quality"] = "deep"
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert v1 processed matched replays into v2 evidence files")
    ap.add_argument("--matched-dir", type=Path, default=Path("processed/matched"))
    ap.add_argument("--beatmaps-dir", type=Path, default=Path("processed/beatmaps"))
    ap.add_argument("--output-dir", type=Path, default=Path("dataset/evidence"))
    ap.add_argument("--limit", type=int, default=0, help="convert only first N files (0 = all)")
    args = ap.parse_args()

    files = sorted(args.matched_dir.glob("*.json"))
    if args.limit and args.limit > 0:
        files = files[: args.limit]

    ok = 0
    failed = 0
    by_mode = {"standard": 0, "mania": 0}
    for path in files:
        try:
            evidence = convert_one(path, args.beatmaps_dir)
            if not evidence:
                failed += 1
                continue
            mode = (evidence.get("meta") or {}).get("playmode") or "standard"
            rid = evidence.get("meta", {}).get("player")  # not used
            # replay id comes from filename stem
            replay_id = path.stem
            out_dir = args.output_dir / mode / replay_id[:2]
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{replay_id}.json.gz"
            out_path.write_bytes(gzip.compress(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")).encode("utf-8")))
            ok += 1
            by_mode[mode] = by_mode.get(mode, 0) + 1
        except Exception as exc:
            failed += 1
            print(f"CONVERT_ERROR file={path.name} err={exc}")

    print(json.dumps({
        "converted": ok,
        "failed": failed,
        "standard": by_mode.get("standard", 0),
        "mania": by_mode.get("mania", 0),
        "output_dir": str(args.output_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
