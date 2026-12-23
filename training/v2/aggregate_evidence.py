"""Aggregate evidence extracted from several replays of the same player."""

from __future__ import annotations

import copy
from typing import Any

from evidence_types import normalize_evidence, validate_evidence
from heuristic_tagger import tag_incident


def _mean(values: list[Any]) -> float | None:
    nums = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(nums) / len(nums) if nums else None


def _median(values: list[Any]) -> float | None:
    nums = sorted(float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not nums:
        return None
    mid = len(nums) // 2
    return nums[mid] if len(nums) % 2 else (nums[mid - 1] + nums[mid]) / 2


def _robust(values: list[Any]) -> float | None:
    """Median for 3+ replays (resists one broken/afk replay), mean otherwise."""
    return _median(values) if len([v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]) >= 3 else _mean(values)


def _sum(values: list[Any]) -> int | None:
    nums = [int(v) for v in values if isinstance(v, int) and not isinstance(v, bool)]
    return sum(nums) if nums else None


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def _bias(values: list[Any], mean_offset: float | None) -> str | None:
    present = [v for v in values if v in ("early", "late", "balanced")]
    if present:
        counts = {name: present.count(name) for name in ("early", "late", "balanced")}
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    if mean_offset is None:
        return None
    if mean_offset < -5:
        return "early"
    if mean_offset > 5:
        return "late"
    return "balanced"


def _mean_lists(values: list[Any]) -> list[float | None] | None:
    lists = [v for v in values if isinstance(v, list)]
    if not lists:
        return None
    size = max(len(v) for v in lists)
    result = [_round(_mean([v[i] for v in lists if i < len(v)])) for i in range(size)]
    return result if any(v is not None for v in result) else None


def _incident_rank(incident: dict[str, Any]) -> tuple[int, float, float]:
    judgement = str(incident.get("judgement") or "").lower()
    weight = {"miss": 3, "50": 2, "100": 1}.get(judgement, 0)
    offset = abs(float(incident.get("offset_ms") or 0))
    ratio = float(incident.get("cursor_distance_px") or 0) / max(float(incident.get("hit_radius_px") or 1), 1.0)
    return (weight, offset, ratio)


def aggregate_evidence(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-replay evidence into one evidence object with replay_count and maps."""
    if not pieces:
        raise ValueError("aggregate_evidence requires at least one evidence item")
    if len(pieces) == 1:
        single = normalize_evidence(copy.deepcopy(pieces[0]))
        mode = (single.get("meta") or {}).get("playmode")
        single.setdefault("meta", {})["replay_count"] = 1
        if mode:
            single["meta"]["maps"] = [single["meta"].get("map_name")] if single["meta"].get("map_name") else []
        errors = validate_evidence(single)
        if errors:
            raise ValueError("invalid evidence: " + "; ".join(errors))
        return single

    base = copy.deepcopy(pieces[0])
    metas = [(p.get("meta") or {}) for p in pieces]
    summaries = [(p.get("summary") or {}) for p in pieces]
    tappings = [(p.get("tapping") or {}) for p in pieces if isinstance(p.get("tapping"), dict)]
    aims = [(p.get("aim") or {}) for p in pieces if isinstance(p.get("aim"), dict)]
    manias = [(p.get("mania") or {}) for p in pieces if isinstance(p.get("mania"), dict)]

    mode = metas[0].get("playmode")
    maps = []
    for meta in metas:
        name = meta.get("map_name") or meta.get("map_version")
        if name and name not in maps:
            maps.append(str(name))

    mean_offset = _round(_mean([t.get("mean_offset_ms") for t in tappings]))
    ur = _round(_robust([s.get("ur") for s in summaries]))
    accuracy = _round(_robust([s.get("accuracy") for s in summaries]))
    score_sum = _sum([s.get("score") for s in summaries])
    combo_values = [s.get("combo") for s in summaries if isinstance(s.get("combo"), int)]
    max_combo_values = [s.get("max_combo") for s in summaries if isinstance(s.get("max_combo"), int)]

    base["meta"] = {
        "player": metas[0].get("player"),
        "playmode": mode,
        "mod_str": metas[0].get("mod_str"),
        "bpm": _round(_mean([m.get("bpm") for m in metas])),
        "ar": _round(_mean([m.get("ar") for m in metas])),
        "od": _round(_mean([m.get("od") for m in metas])),
        "cs": _round(_mean([m.get("cs") for m in metas])),
        "star_rating": _round(_mean([m.get("star_rating") for m in metas])),
        "map_name": metas[0].get("map_name"),
        "map_version": metas[0].get("map_version"),
        "density": _round(_mean([m.get("density") for m in metas])),
        "replay_count": len(pieces),
        "maps": maps,
    }
    base["summary"] = {
        "score": score_sum,
        "accuracy": accuracy,
        "combo": max(combo_values) if combo_values else None,
        "max_combo": max(max_combo_values) if max_combo_values else None,
        "count_300": _sum([s.get("count_300") for s in summaries]),
        "count_100": _sum([s.get("count_100") for s in summaries]),
        "count_50": _sum([s.get("count_50") for s in summaries]),
        "count_miss": _sum([s.get("count_miss") for s in summaries]),
        "ur": ur,
    }
    if tappings:
        base["tapping"] = {
            "mean_offset_ms": mean_offset,
            "std_dev_ms": _round(_mean([t.get("std_dev_ms") for t in tappings])),
            "bias": _bias([t.get("bias") for t in tappings], mean_offset),
            "finger_ratio_k1_k2": _round(_mean([t.get("finger_ratio_k1_k2") for t in tappings])),
            "stamina_decay_slope": _round(_mean([t.get("stamina_decay_slope") for t in tappings])),
        }
    else:
        base["tapping"] = None

    if mode == "standard":
        base["mania"] = None
        base["aim"] = {
            "avg_snap_error_px": _round(_robust([a.get("avg_snap_error_px") for a in aims])),
            "cursor_speed_variance": _round(_robust([a.get("cursor_speed_variance") for a in aims])),
            "overshoot_ratio": _round(_mean([a.get("overshoot_ratio") for a in aims])),
            "undershoot_ratio": _round(_mean([a.get("undershoot_ratio") for a in aims])),
        } if aims else None
    elif mode == "mania":
        base["aim"] = None
        key_counts = [m.get("key_count") for m in manias if isinstance(m.get("key_count"), int)]
        base["mania"] = {
            "key_count": key_counts[0] if key_counts else None,
            "column_bias_ms": _mean_lists([m.get("column_bias_ms") for m in manias]),
            "column_ur": _mean_lists([m.get("column_ur") for m in manias]),
            "ln_release_mean_offset_ms": _round(_mean([m.get("ln_release_mean_offset_ms") for m in manias])),
            "hand_balance_ratio": _round(_mean([m.get("hand_balance_ratio") for m in manias])),
        } if manias else None
    else:
        base["aim"] = None
        base["mania"] = None

    incidents = []
    seen: set[tuple[Any, ...]] = set()
    key_count = ((base.get("mania") or {}).get("key_count"))
    for piece in pieces:
        for raw in (piece.get("critical_incidents") or []):
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            key = (
                item.get("time_ms"),
                item.get("object_type"),
                item.get("judgement"),
                item.get("column"),
                item.get("offset_ms"),
                item.get("cursor_distance_px"),
            )
            if key in seen:
                continue
            seen.add(key)
            if mode:
                item["auto_tag"] = item.get("auto_tag") or tag_incident(item, playmode=mode, key_count=key_count)
            incidents.append(item)
    incidents.sort(key=_incident_rank, reverse=True)
    base["critical_incidents"] = incidents[:5]

    result = normalize_evidence(base)
    errors = validate_evidence(result)
    if errors:
        raise ValueError("invalid aggregated evidence: " + "; ".join(errors))
    return result
