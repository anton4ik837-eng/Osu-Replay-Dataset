#!/usr/bin/env python3
"""Approve one reviewed video knowledge item as a replay-linked training label.

A generic tutorial claim is never silently converted into a good/weak label.
A human must identify the exact replay window and explicitly choose its quality.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

SKILL_MAP = {
    "timing": "timing_level",
    "rhythm": "rhythm_stability",
    "aim": "aim_control",
    "streams": "stream_stability",
    "bursts": "burst_control",
    "reading": "reading_consistency",
}
VALID_SKILLS = set(SKILL_MAP.values())


def parse_timestamp(value: str) -> float:
    parts = value.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise ValueError("Invalid video timestamp")


def approve_item(root: Path, video_id: str, item_index: int, replay_id: str,
                 start_ms: float, end_ms: float, quality: str, skill_override: str | None,
                 usage_permission_confirmed: bool) -> dict:
    if not usage_permission_confirmed:
        raise ValueError("Explicit creator permission for model-training use is required.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube video ID.")
    if not re.fullmatch(r"std_[0-9]{6,}|mania_[0-9]{6,}", replay_id):
        raise ValueError("Replay ID must be an anonymous std_XXXXXX or mania_XXXXXX ID.")
    if not (math.isfinite(start_ms) and math.isfinite(end_ms) and start_ms >= 0 and end_ms > start_ms):
        raise ValueError("Replay segment end_ms must be greater than start_ms.")
    if quality not in {"good", "weak"}:
        raise ValueError("quality must be good or weak.")

    proposal_path = root / "labels" / "coach_video_proposals" / f"{video_id}.json"
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    if proposal.get("status") not in {"pending_review", "partially_approved"}:
        raise ValueError("Proposal is not awaiting review.")
    if proposal.get("source", {}).get("video_id") != video_id:
        raise ValueError("Proposal video ID does not match filename.")
    if proposal.get("source", {}).get("usage_permission") is not True:
        raise ValueError("Proposal has no recorded creator permission for ML training use.")
    items = proposal.get("knowledge_items")
    if not isinstance(items, list) or item_index < 0 or item_index >= len(items):
        raise ValueError("knowledge item index is out of range.")

    item = items[item_index]
    if item.get("review", {}).get("status") == "approved":
        raise ValueError("This knowledge item was already approved.")
    skill = skill_override or SKILL_MAP.get(item.get("skill"))
    if skill not in VALID_SKILLS:
        raise ValueError("This item needs a valid replay-coach skill override.")
    event_path = root / "processed" / "events" / f"{replay_id}.json"
    if not event_path.is_file():
        raise ValueError(f"Missing replay event file: {event_path}")
    event = json.loads(event_path.read_text(encoding="utf-8"))
    if event.get("replay_id") != replay_id:
        raise ValueError("Replay ID does not match event file.")
    expected_mode = "standard" if replay_id.startswith("std_") else "mania"
    if event.get("mode") != expected_mode:
        raise ValueError("Replay ID prefix does not match the event mode.")
    frames = [f for f in event.get("frames", [])
              if isinstance(f.get("time"), (int, float)) and start_ms <= f["time"] <= end_ms]
    if len(frames) < 3:
        raise ValueError("Selected replay window contains fewer than 3 frames.")

    timestamp = parse_timestamp(str(item.get("timestamp", "")))
    note = str(item.get("coach_claim", "")).strip()
    recommendation = str(item.get("practical_application") or item.get("rationale") or "").strip()
    if not note or not recommendation:
        raise ValueError("Coach claim and a practical recommendation/rationale are required.")

    row = {
        "schema_version": 1,
        "replay_id": replay_id,
        "start_ms": float(start_ms),
        "end_ms": float(end_ms),
        "skill": skill,
        "quality": quality,
        "coach_note": note[:500],
        "recommendation": recommendation[:500],
        "source": {
            "video_id": video_id,
            "timestamp_seconds": timestamp,
            "usage_permission": True,
        },
    }
    annotation_path = root / "labels" / "coach_video_segments.jsonl"
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    existing = [line for line in annotation_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")] if annotation_path.exists() else []
    for line in existing:
        prior = json.loads(line)
        if (prior.get("source", {}).get("video_id") == video_id
                and prior.get("source", {}).get("timestamp_seconds") == timestamp
                and prior.get("replay_id") == replay_id):
            raise ValueError("An annotation for this video point and replay already exists.")
    with annotation_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    item["review"] = {
        "status": "approved",
        "replay_id": replay_id,
        "start_ms": float(start_ms),
        "end_ms": float(end_ms),
        "skill": skill,
        "quality": quality,
    }
    proposal["status"] = (
        "approved" if all(x.get("review", {}).get("status") == "approved" for x in items)
        else "partially_approved"
    )
    proposal_path.write_text(json.dumps(proposal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--item-index", type=int, required=True)
    parser.add_argument("--replay-id", required=True)
    parser.add_argument("--start-ms", type=float, required=True)
    parser.add_argument("--end-ms", type=float, required=True)
    parser.add_argument("--quality", choices=("good", "weak"), required=True)
    parser.add_argument("--skill", choices=sorted(VALID_SKILLS))
    parser.add_argument("--usage-permission-confirmed", action="store_true")
    args = parser.parse_args()
    row = approve_item(args.data_root.resolve(), args.video_id, args.item_index,
                       args.replay_id, args.start_ms, args.end_ms, args.quality,
                       args.skill, args.usage_permission_confirmed)
    print(json.dumps({"approved": True, "annotation": row}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"COACH VIDEO APPROVAL FAILED: {exc}")
