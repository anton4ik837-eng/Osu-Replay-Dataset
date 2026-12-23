from __future__ import annotations

from typing import Any

STANDARD_PRIORITY = ["reading_panic", "stamina_drain", "finger_lock", "overaim", "underaim"]
MANIA_PRIORITY = ["hand_desync", "ln_miss_tail", "ln_early_release", "jack_lock", "outer_finger_weakness"]


def _is_reading_panic(incident: dict[str, Any]) -> bool:
    angle = incident.get("cursor_direction_change_deg")
    window = incident.get("direction_change_window_ms")
    return (
        angle is not None
        and window is not None
        and float(angle) > 90.0
        and 0 < float(window) <= 100.0
        and incident.get("judgement") in {"miss", "50", "100", "late", "early"}
    )


def _is_stamina_drain(incident: dict[str, Any]) -> bool:
    offsets = incident.get("stream_offsets_ms") or []
    if len(offsets) < 8:
        return False
    first = sum(offsets[: len(offsets) // 2]) / max(1, len(offsets) // 2)
    second = sum(offsets[len(offsets) // 2 :]) / max(1, len(offsets) - len(offsets) // 2)
    slope = incident.get("stamina_decay_slope")
    return second - first >= 8.0 and (slope is None or float(slope) > 0)


def _is_finger_lock(incident: dict[str, Any]) -> bool:
    distance = incident.get("cursor_distance_px")
    radius = incident.get("hit_radius_px")
    offset = incident.get("offset_ms")
    judgement = incident.get("judgement")
    if distance is None or radius is None:
        return False
    inside = float(distance) <= float(radius)
    late_click = offset is not None and float(offset) >= 35.0
    return inside and (judgement == "miss" or late_click)


def _is_underaim(incident: dict[str, Any]) -> bool:
    distance = incident.get("cursor_distance_px")
    radius = incident.get("hit_radius_px")
    toward = incident.get("cursor_toward_target")
    to_target = incident.get("cursor_to_target_dot")
    if distance is None or radius is None:
        return False
    outside = float(distance) > float(radius)
    if not outside:
        return False
    if toward is True or (to_target is not None and float(to_target) > 0):
        return True
    # Direction flags are not emitted by every replay extractor. A clear miss whose
    # cursor stayed far outside the hit radius is still an underaim signal.
    if float(distance) > float(radius) * 1.5 and incident.get("judgement") in {"miss", "50"}:
        return True
    return False


def _is_overaim(incident: dict[str, Any]) -> bool:
    distance = incident.get("cursor_distance_px")
    radius = incident.get("hit_radius_px")
    passed = incident.get("cursor_passed_target")
    toward = incident.get("cursor_toward_target")
    if distance is None or radius is None:
        return False
    outside = float(distance) > float(radius)
    if not outside:
        return False
    return passed is True or toward is False


def _is_jack_lock(incident: dict[str, Any]) -> bool:
    same_column_hits = int(incident.get("same_column_repeat_count") or 0)
    interval = incident.get("repeat_interval_ms")
    offset = incident.get("offset_ms")
    judgement = incident.get("judgement")
    return (
        same_column_hits >= 3
        and interval is not None
        and float(interval) <= 120.0
        and ((offset is not None and float(offset) >= 20.0) or judgement in {"miss", "50"})
    )


def _is_ln_early_release(incident: dict[str, Any]) -> bool:
    if incident.get("object_type") != "long_note":
        return False
    release = incident.get("release_offset_ms")
    window = incident.get("release_window_50_ms")
    if release is None or window is None:
        return False
    return float(release) < -abs(float(window))


def _is_ln_miss_tail(incident: dict[str, Any]) -> bool:
    if incident.get("object_type") != "long_note":
        return False
    return incident.get("judgement") == "miss" or incident.get("tail_released") is False


def _is_hand_desync(incident: dict[str, Any]) -> bool:
    left = incident.get("left_hand_offset_ms")
    right = incident.get("right_hand_offset_ms")
    if left is None or right is None:
        return False
    return abs(float(left) - float(right)) > 25.0


def _is_outer_finger_weakness(incident: dict[str, Any], key_count: int | None) -> bool:
    column = incident.get("column")
    if column is None or key_count is None:
        return False
    column = int(column)
    key_count = int(key_count)
    if column not in {0, key_count - 1}:
        return False
    return incident.get("judgement") in {"miss", "50"} or (incident.get("column_ur") is not None and float(incident["column_ur"]) > 120.0)


def tag_standard_incident(incident: dict[str, Any]) -> str | None:
    checks = {
        "reading_panic": _is_reading_panic(incident),
        "stamina_drain": _is_stamina_drain(incident),
        "finger_lock": _is_finger_lock(incident),
        "overaim": _is_overaim(incident),
        "underaim": _is_underaim(incident),
    }
    for tag in STANDARD_PRIORITY:
        if checks[tag]:
            return tag
    return None


def tag_mania_incident(incident: dict[str, Any], key_count: int | None = None) -> str | None:
    checks = {
        "hand_desync": _is_hand_desync(incident),
        "ln_miss_tail": _is_ln_miss_tail(incident),
        "ln_early_release": _is_ln_early_release(incident),
        "jack_lock": _is_jack_lock(incident),
        "outer_finger_weakness": _is_outer_finger_weakness(incident, key_count),
    }
    for tag in MANIA_PRIORITY:
        if checks[tag]:
            return tag
    return None


def tag_incident(incident: dict[str, Any], playmode: str, key_count: int | None = None) -> str | None:
    if playmode == "mania":
        return tag_mania_incident(incident, key_count=key_count)
    return tag_standard_incident(incident)


def annotate_incidents(incidents: list[dict[str, Any]], playmode: str, key_count: int | None = None, limit: int = 5) -> list[dict[str, Any]]:
    ranked = sorted(
        incidents,
        key=lambda item: (
            0 if item.get("judgement") == "miss" else 1,
            -(abs(float(item.get("offset_ms") or 0))),
            -(abs(float(item.get("release_offset_ms") or 0))),
            -(float(item.get("cursor_distance_px") or 0)),
        ),
    )
    result = []
    for incident in ranked[:limit]:
        item = dict(incident)
        item["auto_tag"] = item.get("auto_tag") or tag_incident(item, playmode=playmode, key_count=key_count)
        result.append(item)
    return result
