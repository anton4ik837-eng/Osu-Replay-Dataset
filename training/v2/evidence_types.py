from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA = "osu-coach-evidence-v2"
PLAYMODES = {"standard", "mania"}
BIASES = {"early", "late", "balanced", None}
STANDARD_TAGS = {"underaim", "overaim", "reading_panic", "finger_lock", "stamina_drain"}
MANIA_TAGS = {"jack_lock", "ln_early_release", "ln_miss_tail", "hand_desync", "outer_finger_weakness"}
ALL_TAGS = STANDARD_TAGS | MANIA_TAGS | {None}


def _num(value: Any) -> float | int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if isinstance(value, float) and value.is_integer() else value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else number


def _int(value: Any) -> int | None:
    number = _num(value)
    return int(number) if number is not None else None


@dataclass
class Meta:
    player: str | None = None
    playmode: str | None = None
    mod_str: str | None = None
    bpm: float | None = None
    ar: float | None = None
    od: float | None = None
    cs: float | None = None
    star_rating: float | None = None
    map_name: str | None = None
    map_version: str | None = None
    density: float | None = None
    replay_count: int | None = None
    maps: list[str] | None = None


@dataclass
class Summary:
    score: int | None = None
    accuracy: float | None = None
    combo: int | None = None
    max_combo: int | None = None
    count_300: int | None = None
    count_100: int | None = None
    count_50: int | None = None
    count_miss: int | None = None
    ur: float | None = None


@dataclass
class Tapping:
    mean_offset_ms: float | None = None
    std_dev_ms: float | None = None
    bias: str | None = None
    finger_ratio_k1_k2: float | None = None
    stamina_decay_slope: float | None = None


@dataclass
class Aim:
    avg_snap_error_px: float | None = None
    cursor_speed_variance: float | None = None
    overshoot_ratio: float | None = None
    undershoot_ratio: float | None = None


@dataclass
class ManiaStats:
    key_count: int | None = None
    column_bias_ms: list[float | None] | None = None
    column_ur: list[float | None] | None = None
    ln_release_mean_offset_ms: float | None = None
    hand_balance_ratio: float | None = None


@dataclass
class CriticalIncident:
    time_ms: int | None = None
    object_type: str | None = None
    column: int | None = None
    judgement: str | None = None
    offset_ms: float | None = None
    release_offset_ms: float | None = None
    cursor_distance_px: float | None = None
    hit_radius_px: float | None = None
    auto_tag: str | None = None


@dataclass
class CoachEvidence:
    schema: str = SCHEMA
    meta: Meta = field(default_factory=Meta)
    summary: Summary = field(default_factory=Summary)
    tapping: Tapping | None = field(default_factory=Tapping)
    data_quality: str | None = None
    aim: Aim | None = field(default_factory=Aim)
    mania: ManiaStats | None = None
    critical_incidents: list[CriticalIncident] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_bias(mean_offset_ms: float | None, deadzone_ms: float = 5.0) -> str | None:
    if mean_offset_ms is None:
        return None
    if mean_offset_ms <= -deadzone_ms:
        return "early"
    if mean_offset_ms >= deadzone_ms:
        return "late"
    return "balanced"


def hit_radius_px(cs: float | None) -> float | None:
    if cs is None:
        return None
    return 54.4 - 4.48 * float(cs)


def validate_evidence(evidence: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if evidence.get("schema") != SCHEMA:
        errors.append("schema must be osu-coach-evidence-v2")
    dq = evidence.get("data_quality")
    if dq is not None and dq not in {"metadata_only", "deep"}:
        errors.append("data_quality must be metadata_only|deep|null")
    meta = evidence.get("meta") or {}
    playmode = meta.get("playmode")
    if playmode not in PLAYMODES:
        errors.append("meta.playmode must be standard|mania")
    if not isinstance(evidence.get("critical_incidents"), list):
        errors.append("critical_incidents must be a list")
        return errors
    incidents = evidence["critical_incidents"]
    if len(incidents) > 5:
        errors.append("critical_incidents max 5")
    if playmode == "standard":
        if not isinstance(evidence.get("tapping"), dict):
            errors.append("standard requires tapping object")
        if not isinstance(evidence.get("aim"), dict):
            errors.append("standard requires aim object")
        if evidence.get("mania") is not None:
            errors.append("standard mania must be null")
    if playmode == "mania":
        if evidence.get("aim") is not None:
            errors.append("mania aim must be null")
        if not isinstance(evidence.get("mania"), dict):
            errors.append("mania requires mania object")
    for i, incident in enumerate(incidents):
        tag = incident.get("auto_tag")
        if tag not in ALL_TAGS:
            errors.append(f"incident[{i}] unknown tag")
        if playmode == "standard" and tag in MANIA_TAGS:
            errors.append(f"incident[{i}] mania tag in standard")
        if playmode == "mania" and tag in STANDARD_TAGS:
            errors.append(f"incident[{i}] standard tag in mania")
        if playmode == "mania":
            column = incident.get("column")
            key_count = ((evidence.get("mania") or {}).get("key_count"))
            if column is not None and key_count is not None and not (0 <= int(column) < int(key_count)):
                errors.append(f"incident[{i}] column out of range")
    return errors


def normalize_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    meta = evidence.get("meta") or {}
    playmode = meta.get("playmode")
    if playmode not in PLAYMODES:
        # allow old name "osu" as standard
        playmode = "standard" if playmode == "osu" else playmode
        meta = {**meta, "playmode": playmode}
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping")
    aim = evidence.get("aim")
    mania = evidence.get("mania")
    incidents = evidence.get("critical_incidents") or []

    norm = CoachEvidence(
        meta=Meta(
            player=meta.get("player"),
            playmode=playmode,
            mod_str=meta.get("mod_str"),
            bpm=_num(meta.get("bpm")),
            ar=_num(meta.get("ar")),
            od=_num(meta.get("od")),
            cs=_num(meta.get("cs")),
            star_rating=_num(meta.get("star_rating")),
            map_name=meta.get("map_name"),
            map_version=meta.get("map_version"),
            density=_num(meta.get("density")),
            replay_count=_int(meta.get("replay_count")),
            maps=[str(m) for m in meta.get("maps")] if isinstance(meta.get("maps"), list) else None,
        ),
        summary=Summary(
            score=_int(summary.get("score")),
            accuracy=_num(summary.get("accuracy")),
            combo=_int(summary.get("combo")),
            max_combo=_int(summary.get("max_combo")),
            count_300=_int(summary.get("count_300")),
            count_100=_int(summary.get("count_100")),
            count_50=_int(summary.get("count_50")),
            count_miss=_int(summary.get("count_miss")),
            ur=_num(summary.get("ur")),
        ),
        tapping=None,
        aim=None,
        mania=None,
        critical_incidents=[],
        data_quality=evidence.get("data_quality") if evidence.get("data_quality") in {"metadata_only", "deep"} else None,
    )

    if playmode == "standard":
        tapping = tapping or {}
        aim = aim or {}
        norm.tapping = Tapping(
            mean_offset_ms=_num(tapping.get("mean_offset_ms")),
            std_dev_ms=_num(tapping.get("std_dev_ms")),
            bias=tapping.get("bias") if tapping.get("bias") in {"early", "late", "balanced"} else normalize_bias(_num(tapping.get("mean_offset_ms"))),
            finger_ratio_k1_k2=_num(tapping.get("finger_ratio_k1_k2")),
            stamina_decay_slope=_num(tapping.get("stamina_decay_slope")),
        )
        norm.aim = Aim(
            avg_snap_error_px=_num(aim.get("avg_snap_error_px")),
            cursor_speed_variance=_num(aim.get("cursor_speed_variance")),
            overshoot_ratio=_num(aim.get("overshoot_ratio")),
            undershoot_ratio=_num(aim.get("undershoot_ratio")),
        )
        norm.mania = None
    elif playmode == "mania":
        mania = mania or {}
        norm.mania = ManiaStats(
            key_count=_int(mania.get("key_count")),
            column_bias_ms=[_num(v) for v in mania.get("column_bias_ms")] if isinstance(mania.get("column_bias_ms"), list) else None,
            column_ur=[_num(v) for v in mania.get("column_ur")] if isinstance(mania.get("column_ur"), list) else None,
            ln_release_mean_offset_ms=_num(mania.get("ln_release_mean_offset_ms")),
            hand_balance_ratio=_num(mania.get("hand_balance_ratio")),
        )
        norm.tapping = Tapping(
            mean_offset_ms=_num((tapping or {}).get("mean_offset_ms")),
            std_dev_ms=_num((tapping or {}).get("std_dev_ms")),
            bias=(tapping or {}).get("bias") if (tapping or {}).get("bias") in {"early", "late", "balanced"} else normalize_bias(_num((tapping or {}).get("mean_offset_ms"))),
            finger_ratio_k1_k2=_num((tapping or {}).get("finger_ratio_k1_k2")),
            stamina_decay_slope=_num((tapping or {}).get("stamina_decay_slope")),
        ) if tapping else None
        norm.aim = None

    for incident in incidents[:5]:
        norm.critical_incidents.append(
            CriticalIncident(
                time_ms=_int(incident.get("time_ms")),
                object_type=incident.get("object_type"),
                column=_int(incident.get("column")),
                judgement=incident.get("judgement"),
                offset_ms=_num(incident.get("offset_ms")),
                release_offset_ms=_num(incident.get("release_offset_ms")),
                cursor_distance_px=_num(incident.get("cursor_distance_px")),
                hit_radius_px=_num(incident.get("hit_radius_px")),
                auto_tag=incident.get("auto_tag"),
            )
        )
    return norm.to_dict()


def normalize_and_validate_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    normalized = normalize_evidence(evidence)
    errors = validate_evidence(normalized)
    if errors:
        raise ValueError("invalid evidence: " + "; ".join(errors))
    return normalized
