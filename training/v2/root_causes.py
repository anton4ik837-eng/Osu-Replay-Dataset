"""Select a mechanism-level root cause from evidence and the player's question."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

KB_PATH = Path(__file__).with_name("coach_root_causes.json")
EARLY_Q = re.compile(r"рано|ранн|опереж|забега|early", re.I)
LATE_Q = re.compile(r"поздно|поздн|запаздыв|late", re.I)


def load_causes() -> list[dict[str, Any]]:
    return json.loads(KB_PATH.read_text(encoding="utf-8"))["causes"]


def question_direction(question: str | None) -> str:
    q = str(question or "").lower()
    early = bool(EARLY_Q.search(q))
    late = bool(LATE_Q.search(q))
    if early and not late:
        return "early"
    if late and not early:
        return "late"
    return ""


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def signal_score(cause: dict[str, Any], evidence: dict[str, Any], question: str | None = None) -> float:
    signals = cause.get("signals") or {}
    meta = evidence.get("meta") or {}
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim") or {}
    mania = evidence.get("mania") or {}
    incidents = evidence.get("critical_incidents") or []
    tags = {it.get("auto_tag") for it in incidents if isinstance(it, dict)}
    q = str(question or "").lower()
    score = 0.0
    total = 0
    if "question_regex" in signals:
        total += 1
        if re.search(signals["question_regex"], q, re.I):
            score += 1.0

    mean = _num(tapping.get("mean_offset_ms"))
    std_dev = _num(tapping.get("std_dev_ms"))
    slope = _num(tapping.get("stamina_decay_slope"))
    density = _num(meta.get("density"))
    over = _num(aim.get("overshoot_ratio"))
    under = _num(aim.get("undershoot_ratio"))
    snap = _num(aim.get("avg_snap_error_px"))

    finger_ratio = _num(tapping.get("finger_ratio_k1_k2"))

    for key, wanted in signals.items():
        if key in {"min_density", "min_stamina_decay_slope", "min_snap_error_px", "min_std_dev_ms",
                   "max_column_ur", "min_count_miss", "min_count_100", "min_finger_ratio_deviation",
                   "min_bpm", "min_ar"}:
            cols = [v for v in (mania.get("column_ur") or []) if isinstance(v, (int, float))]
            needed = {
                "min_density": density,
                "min_stamina_decay_slope": slope,
                "min_snap_error_px": snap,
                "min_std_dev_ms": std_dev,
                "max_column_ur": max(cols) if cols else None,
                "min_count_miss": summary.get("count_miss"),
                "min_count_100": summary.get("count_100"),
                "min_finger_ratio_deviation": finger_ratio,
                "min_bpm": meta.get("bpm"),
                "min_ar": meta.get("ar"),
            }[key]
            if needed is None:
                continue  # metric unavailable in this evidence -> neutral, do not penalize
        total += 1
        hit = False
        if key == "tapping_bias":
            hit = tapping.get("bias") in wanted
        elif key == "bias":
            hit = tapping.get("bias") in wanted
        elif key == "mean_offset_max":
            hit = mean is not None and mean <= float(wanted)
        elif key == "mean_offset_min":
            hit = mean is not None and mean >= float(wanted)
        elif key == "min_density":
            hit = density is not None and density >= float(wanted)
        elif key == "min_std_dev_ms":
            hit = std_dev is not None and std_dev >= float(wanted)
        elif key == "min_stamina_decay_slope":
            hit = slope is not None and slope >= float(wanted)
        elif key == "underaim_gt_overshoot":
            hit = under is not None and over is not None and under > over
        elif key == "overshoot_gt_underaim":
            hit = over is not None and under is not None and over > under
        elif key == "min_snap_error_px":
            hit = snap is not None and snap >= float(wanted)
        elif key == "ln_release_negative":
            ln = _num(mania.get("ln_release_mean_offset_ms"))
            hit = ln is not None and ln < 0
        elif key == "min_hand_balance_ratio_deviation":
            hb = _num(mania.get("hand_balance_ratio"))
            hit = hb is not None and abs(hb - 1.0) >= float(wanted)
        elif key == "tag":
            hit = wanted in tags
        elif key == "max_column_ur":
            cols = [v for v in (mania.get("column_ur") or []) if isinstance(v, (int, float))]
            hit = bool(cols) and max(cols) >= float(wanted)
        elif key == "min_count_miss":
            miss = summary.get("count_miss")
            hit = miss is not None and float(miss) >= float(wanted)
        elif key == "min_count_100":
            c100 = summary.get("count_100")
            hit = c100 is not None and float(c100) >= float(wanted)
        elif key == "min_finger_ratio_deviation":
            hit = finger_ratio is not None and finger_ratio > 0 and abs(math.log(finger_ratio)) >= float(wanted)
        elif key == "min_bpm":
            bpm = meta.get("bpm")
            hit = bpm is not None and float(bpm) >= float(wanted)
        elif key == "min_ar":
            ar = meta.get("ar")
            hit = ar is not None and float(ar) >= float(wanted)
        if hit:
            score += 1.0
    return score / max(1, total)


SINGLE_TAP_Q = re.compile(
    r"сингл\s*тап|single\s*tap|одн\w*\s+(?:пальц|кнопк|клавиш)|без\s+альт|не\s+хочу\s+(?:на\s+)?альт|без\s+чередован",
    re.I,
)


def single_tap_requested(question: str | None) -> bool:
    return bool(SINGLE_TAP_Q.search(str(question or "")))


def single_tap_style(evidence: dict[str, Any], question: str | None = None) -> bool:
    """Explicit single-tap preference, or a ratio so lopsided it is one-key play."""
    if single_tap_requested(question):
        return True
    ratio = _num((evidence.get("tapping") or {}).get("finger_ratio_k1_k2"))
    return ratio is not None and ratio > 0 and (ratio >= 15 or ratio <= 1 / 15)


def aim_is_clean(evidence: dict[str, Any]) -> bool:
    """True when cursor control is demonstrably healthy and cannot explain lost accuracy."""
    aim = evidence.get("aim") or {}
    over = _num(aim.get("overshoot_ratio"))
    under = _num(aim.get("undershoot_ratio"))
    snap = _num(aim.get("avg_snap_error_px"))
    if over is None or under is None or snap is None:
        return False
    if max(over, under) > 0.02 or snap >= 25:
        return False
    for incident in evidence.get("critical_incidents") or []:
        if not isinstance(incident, dict):
            continue
        dist = _num(incident.get("cursor_distance_px"))
        radius = _num(incident.get("hit_radius_px"))
        if dist is not None and radius is not None and dist >= radius * 0.85:
            return False
    return True


def select_root_cause(evidence: dict[str, Any], question: str | None = None) -> dict[str, Any] | None:
    from human_answer import question_intent  # lazy: human_answer imports root_causes

    meta = evidence.get("meta") or {}
    mode = meta.get("playmode") or "standard"
    intent = question_intent(question, mode)
    tapping = evidence.get("tapping") or {}
    bias = str(tapping.get("bias") or "").lower()
    evidence_direction = bias if bias in {"early", "late"} else ""
    if not evidence_direction and bias != "balanced":
        mean = _num(tapping.get("mean_offset_ms"))
        evidence_direction = "early" if mean is not None and mean <= -5 else (
            "late" if mean is not None and mean >= 5 else ""
        )
    direction = evidence_direction

    clean_aim = aim_is_clean(evidence)
    best: dict[str, Any] | None = None
    best_score = 0.0
    for cause in load_causes():
        if cause.get("playmode") != mode:
            continue
        # Tiny overshoot/undershoot ratios are normal noise when cursor sits
        # well inside the hit radius: do not blame aim if it is demonstrably fine.
        if clean_aim and str(cause.get("drill_id") or "").startswith("D-STD-AIM"):
            continue
        if intent and intent != "general" and intent not in (cause.get("intents") or []):
            continue
        cause_dir = cause.get("direction") or "any"
        if not direction and cause_dir in {"early", "late"}:
            continue
        if direction and cause_dir not in {"any", direction}:
            continue
        sig = signal_score(cause, evidence, question)
        if sig <= 0:
            continue
        score = sig * 2.0
        qregex = (cause.get("signals") or {}).get("question_regex")
        if qregex and re.search(qregex, str(question or ""), re.I):
            score += 2.5
        if intent and intent in (cause.get("intents") or []):
            score += 0.5
        if direction and cause_dir == direction:
            score += 0.8
        # Require at least one quantitative signal, not just a generic intent match.
        if score > best_score:
            best_score = score
            best = cause
    if best is None and direction:
        for cause in load_causes():
            if cause.get("playmode") == mode and intent in (cause.get("intents") or []) and cause.get("direction") == direction:
                return cause
    return best


def root_cause_reason(evidence: dict[str, Any], question: str | None = None) -> str:
    cause = select_root_cause(evidence, question)
    if not cause:
        return ""
    return f"**Почему так происходит:** {cause['mechanism']}"


def root_cause_plan(evidence: dict[str, Any], question: str | None = None) -> str:
    cause = select_root_cause(evidence, question)
    if not cause:
        return ""
    return f"- **{cause['drill_id']}**: {cause['action']}"
