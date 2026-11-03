#!/usr/bin/env python3
"""Approve one general coach-video insight for evidence-gated coach retrieval.

This stores expert guidance; it does not create a replay label or train weights.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

SKILL_MAP = {
    "timing": "timing_level",
    "rhythm": "rhythm_stability",
    "aim": "aim_control",
    "snap_aim": "aim_control",
    "reading": "reading_consistency",
    "streams": "stream_stability",
    "bursts": "burst_control",
    "stamina": "stream_stability",
    "finger_control": "stream_stability",
    "consistency": "rhythm_stability",
    "general": "general",
}


def approve_knowledge(root: Path, video_id: str, item_index: int,
                      usage_permission_confirmed: bool) -> dict:
    if not usage_permission_confirmed:
        raise ValueError("Explicit creator permission for ML training/reference use is required.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube video ID.")
    proposal_path = root / "labels" / "coach_video_proposals" / f"{video_id}.json"
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    source = proposal.get("source") or {}
    if source.get("video_id") != video_id:
        raise ValueError("Proposal video ID does not match filename.")
    if source.get("usage_permission") is not True:
        raise ValueError("Proposal has no recorded creator permission.")
    items = proposal.get("knowledge_items")
    if not isinstance(items, list) or item_index < 0 or item_index >= len(items):
        raise ValueError("Knowledge item index is out of range.")
    item = items[item_index]
    if item.get("knowledge_review", {}).get("status") == "approved":
        raise ValueError("Knowledge item was already approved.")

    skill = SKILL_MAP.get(str(item.get("skill", "general")).lower(), "general")
    concept = str(item.get("concept", "")).strip()
    claim = str(item.get("coach_claim", "")).strip()
    rationale = str(item.get("rationale", "")).strip()
    application = str(item.get("practical_application", "")).strip()
    if not concept or not claim or not (rationale or application):
        raise ValueError("Concept, coach claim and rationale/application are required.")

    timestamp = str(item.get("timestamp", "")).strip()
    parts = timestamp.split(":")
    if len(parts) == 2:
        seconds = int(parts[0]) * 60 + float(parts[1])
    elif len(parts) == 3:
        seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    else:
        raise ValueError("Invalid video timestamp.")

    row = {
        "schema_version": 1,
        "skill": skill,
        "concept": concept[:240],
        "coach_claim": claim[:1000],
        "rationale": rationale[:1000],
        "practical_application": application[:1000],
        "evidence_type": item.get("evidence_type", "spoken"),
        "confidence": item.get("confidence", "low"),
        "source": {
            "platform": "youtube",
            "video_id": video_id,
            "url": source.get("url", ""),
            "timestamp_seconds": seconds,
            "usage_permission": True,
        },
        "approved_at": datetime.now(timezone.utc).isoformat(),
    }
    destination = root / "training" / "coach_video_knowledge.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing = [line for line in destination.read_text(encoding="utf-8").splitlines()
                if line.strip()] if destination.exists() else []
    for line in existing:
        previous = json.loads(line)
        if (previous.get("source", {}).get("video_id") == video_id
                and previous.get("source", {}).get("timestamp_seconds") == seconds):
            raise ValueError("This video point is already in the approved knowledge base.")
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    item["knowledge_review"] = {"status": "approved", "skill": skill}
    if all(x.get("knowledge_review", {}).get("status") == "approved" for x in items):
        proposal["knowledge_status"] = "approved"
    else:
        proposal["knowledge_status"] = "partially_approved"
    proposal_path.write_text(json.dumps(proposal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--item-index", type=int, required=True)
    parser.add_argument("--usage-permission-confirmed", action="store_true")
    args = parser.parse_args()
    row = approve_knowledge(args.data_root.resolve(), args.video_id, args.item_index,
                            args.usage_permission_confirmed)
    print(json.dumps({"approved": True, "knowledge": row}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"COACH VIDEO KNOWLEDGE APPROVAL FAILED: {exc}")
