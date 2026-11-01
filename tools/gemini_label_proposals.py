#!/usr/bin/env python3
"""Create Gemini-assisted, double-reviewed replay label proposals.

AI output is deliberately isolated under labels/ai_proposals/ and is never
consumed by the supervised trainers as trusted ground truth.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
TARGETS = (
    "timing_level", "rhythm_stability", "aim_control",
    "reading_consistency", "stream_stability", "burst_control",
)
CONFIDENCE = {"low": 0, "medium": 1, "high": 2}
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "assessments": {
            "type": "OBJECT",
            "properties": {
                name: {
                    "type": "OBJECT",
                    "properties": {
                        "score": {"type": "INTEGER", "nullable": True, "minimum": 1, "maximum": 5},
                        "tested": {"type": "BOOLEAN"},
                        "confidence": {"type": "STRING", "enum": ["low", "medium", "high"]},
                        "evidence": {"type": "STRING"},
                    },
                    "required": ["score", "tested", "confidence", "evidence"],
                } for name in TARGETS
            },
            "required": list(TARGETS),
        },
    },
    "required": ["assessments"],
}


def median(values):
    return round(float(statistics.median(values)), 3) if values else None


def sd(values):
    return round(float(statistics.pstdev(values)), 3) if len(values) > 1 else (0.0 if values else None)


def build_packet(matched, beatmap):
    rows = matched.get("rows") or []
    mode = matched.get("mode")
    valid = [r for r in rows if not r.get("miss") and isinstance(r.get("offset_ms"), (int, float))]
    offsets = [float(r["offset_ms"]) for r in valid]
    packet = {
        "replay_id": matched.get("replay_id"),
        "mode": mode,
        "match_method": matched.get("match_method"),
        "beatmap": {
            k: beatmap.get(k) for k in (
                "bpm_base", "circle_size", "approach_rate", "overall_difficulty",
                "object_count", "keys"
            ) if beatmap.get(k) is not None
        },
        "coverage": {
            "map_objects": matched.get("object_count"),
            "matched_rows": len(valid),
            "miss_count": matched.get("miss_count"),
            "unmatched_press_count": matched.get("unmatched_press_count"),
        },
        "whole_replay": {
            "median_abs_offset_ms": median([abs(x) for x in offsets]),
            "offset_stddev_ms": sd(offsets),
            "mean_signed_offset_ms": round(statistics.fmean(offsets), 3) if offsets else None,
            "early_ratio": round(sum(x < 0 for x in offsets) / len(offsets), 4) if offsets else None,
            "aim_error_median_px": median([float(r["aim_error_px"]) for r in valid if isinstance(r.get("aim_error_px"), (int, float))]),
        },
        "sections_8s": [],
        "pattern_runs": {"stream_like": [], "burst_like": []},
    }
    buckets = {}
    for row in valid:
        bucket = int(float(row["time"]) // 8000)
        buckets.setdefault(bucket, []).append(row)
    for bucket, items in sorted(buckets.items()):
        local = [float(r["offset_ms"]) for r in items]
        packet["sections_8s"].append({
            "start_ms": bucket * 8000,
            "end_ms": (bucket + 1) * 8000,
            "matched_objects": len(items),
            "median_abs_offset_ms": median([abs(x) for x in local]),
            "offset_stddev_ms": sd(local),
            "mean_signed_offset_ms": round(statistics.fmean(local), 3),
            "aim_error_median_px": median([float(r["aim_error_px"]) for r in items if isinstance(r.get("aim_error_px"), (int, float))]),
        })

    ordered = sorted(valid, key=lambda r: float(r["time"]))
    runs, current = [], []
    for row in ordered:
        if current and not (75 <= float(row["time"]) - float(current[-1]["time"]) <= 250):
            if len(current) >= 2:
                runs.append(current)
            current = []
        current.append(row)
    if len(current) >= 2:
        runs.append(current)
    for run in runs:
        values = [float(r["offset_ms"]) for r in run]
        item = {
            "start_ms": run[0]["time"], "end_ms": run[-1]["time"],
            "notes": len(run), "offset_stddev_ms": sd(values),
            "mean_abs_offset_ms": median([abs(x) for x in values]),
            "drift_ms": round(values[-1] - values[0], 3),
        }
        packet["pattern_runs"]["stream_like" if len(run) >= 4 else "burst_like"].append(item)
    # Keep prompt size bounded and avoid sending raw frame streams.
    for key in packet["pattern_runs"]:
        packet["pattern_runs"][key] = packet["pattern_runs"][key][:40]
    packet["sections_8s"] = packet["sections_8s"][:50]
    map_objects = beatmap.get("objects") or []
    gaps = [float(b["time"]) - float(a["time"]) for a, b in zip(map_objects, map_objects[1:])
            if isinstance(a.get("time"), (int, float)) and isinstance(b.get("time"), (int, float))
            and float(b["time"]) > float(a["time"])]
    position_cells = {(int(float(o.get("x", 0)) // 32), int(float(o.get("y", 0)) // 32))
                      for o in map_objects if isinstance(o.get("x"), (int, float))
                      and isinstance(o.get("y"), (int, float))}
    packet["map_patterns"] = {
        "object_count": len(map_objects),
        "distinct_spacing_buckets": len({int(g // 25) for g in gaps}),
        "distinct_position_cells": len(position_cells),
        "median_inter_object_gap_ms": median(gaps),
    }
    packet["skill_eligibility"] = {
        "timing_level": len(valid) >= 30,
        "rhythm_stability": len(valid) >= 30 and len(packet["sections_8s"]) >= 3,
        "aim_control": mode == "standard" and sum(isinstance(r.get("aim_error_px"), (int, float)) for r in valid) >= 30,
        "reading_consistency": len(map_objects) >= 30 and len({int(g // 25) for g in gaps}) >= 3 and len(position_cells) >= 10,
        "stream_stability": len(packet["pattern_runs"]["stream_like"]) > 0,
        "burst_control": len(packet["pattern_runs"]["burst_like"]) > 0,
    }
    return packet


def call_gemini(api_key, packet, role):
    role_text = (
        "You are the first independent annotator. Score only replay skills directly demonstrated by this evidence."
        if role == "annotator" else
        "You are an independent auditor. Make your own assessment from the raw evidence; do not assume any prior labels."
    )
    prompt = f"""{role_text}

Apply labels/RUBRIC.md strictly. Scores are 1..5 or null. Null means insufficient evidence or the map does not test the skill; never guess.
- timing_level: use hit-offset magnitude/distribution and early/late bias.
- rhythm_stability: use offset variation and section consistency, not a constant signed bias.
- aim_control: Standard only, and only with verified map/cursor evidence.
- reading_consistency: requires verified map context and meaningful pattern/density variation; do not infer from timing alone.
- stream_stability: require sustained stream-like runs and assess across sections, including later sections.
- burst_control: require short burst-like runs and transitions.
- Mania must have aim_control=null.
Use conservative confidence. Evidence must mention concrete counts, sections or measurements from this packet. If a metric is absent, do not invent it.
Return only schema-conforming JSON.

Evidence packet:
{json.dumps(packet, ensure_ascii=False, separators=(",", ":"))}
"""
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": SCHEMA,
        },
    }
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=240) as response:
                data = json.loads(response.read().decode())
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            result = json.loads(text)
            validate_result(result, packet["mode"], packet)
            return result
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(f"Gemini {role} request failed ({exc.code}): {detail}") from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            if attempt < 3:
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(f"Gemini {role} request timed out or failed after retries: {exc}") from exc
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Gemini returned an invalid structured response: {exc}") from exc
    raise RuntimeError("Gemini request exhausted retries.")


def validate_result(result, mode, packet):
    assessments = result.get("assessments") if isinstance(result, dict) else None
    if not isinstance(assessments, dict):
        raise ValueError("Missing per-skill assessments.")
    for name in TARGETS:
        item = assessments.get(name)
        if not isinstance(item, dict):
            raise ValueError(f"Missing assessment for {name}.")
        value = item.get("score")
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5):
            raise ValueError(f"Invalid {name} score: {value!r}")
        if not isinstance(item.get("tested"), bool) or item.get("confidence") not in CONFIDENCE:
            raise ValueError(f"Invalid tested/confidence for {name}.")
        if not isinstance(item.get("evidence"), str) or len(item["evidence"]) > 1200:
            raise ValueError(f"Invalid evidence for {name}.")
        if not packet["skill_eligibility"].get(name, False) and (value is not None or item["tested"]):
            raise ValueError(f"{name} is not eligible from supplied evidence; score must be null and tested=false.")
        if item["tested"] and value is None:
            raise ValueError(f"{name}: tested=true requires a score.")
        if not item["tested"] and value is not None:
            raise ValueError(f"{name}: tested=false requires a null score.")
    if mode == "mania" and assessments["aim_control"]["score"] is not None:
        raise ValueError("Mania cannot receive Standard aim_control labels.")


def consensus(first, second, third):
    targets, assessments, disagreements, agreement = {}, {}, [], []
    for name in TARGETS:
        a, b, c = (item["assessments"][name] for item in (first, second, third))
        unanimous = (a["score"] == b["score"] == c["score"] and
                     a["tested"] == b["tested"] == c["tested"])
        accepted = bool(unanimous and a["tested"] and a["score"] is not None)
        targets[name] = a["score"] if accepted else None
        if accepted:
            agreement.append(name)
        else:
            disagreements.append(name)
        assessments[name] = {
            "score": targets[name],
            "tested": accepted,
            "confidence": min((a["confidence"], b["confidence"], c["confidence"]), key=lambda x: CONFIDENCE[x]),
            "annotator_evidence": a["evidence"],
            "auditor_evidence": b["evidence"],
            "independent_reviewer_evidence": c["evidence"],
            "human_review_required": True,
        }
    confidences = [v["confidence"] for v in assessments.values() if v["tested"]]
    confidence = min(confidences, key=lambda x: CONFIDENCE[x]) if confidences else "low"
    return {"targets": targets, "assessments": assessments, "confidence": confidence,
            "agreement": agreement, "disagreements": disagreements,
            "review_policy": "unanimous_three_model_agreement_required"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.limit <= 10:
        parser.error("--limit must be between 1 and 10")
    keys = [os.getenv("GEMINI_TRAINING_KEY_1", ""), os.getenv("GEMINI_TRAINING_KEY_2", ""), os.getenv("GEMINI_TRAINING_KEY_3", "")]
    if not all(keys):
        raise SystemExit("GEMINI_TRAINING_KEY_1, GEMINI_TRAINING_KEY_2 and GEMINI_TRAINING_KEY_3 must be configured.")
    root = Path(args.data_root)
    match_dir = root / "processed" / "matched"
    map_dir = root / "processed" / "beatmaps"
    proposal_dir = root / "labels" / "ai_proposals"
    proposal_dir.mkdir(parents=True, exist_ok=True)
    selected = []
    for path in sorted(match_dir.glob("*.json")):
        if len(selected) >= args.limit:
            break
        out = proposal_dir / path.name
        if out.exists():
            continue
        matched = json.loads(path.read_text(encoding="utf-8"))
        md5 = matched.get("beatmap_md5")
        map_path = map_dir / f"{md5}.json" if md5 else None
        if not map_path or not map_path.exists():
            continue
        beatmap = json.loads(map_path.read_text(encoding="utf-8"))
        if matched.get("match_method", "").find("exact_osr_md5") != 0:
            continue
        if len(matched.get("rows") or []) < 30:
            continue
        selected.append((path, matched, beatmap))
    if not selected:
        print("No eligible unmatched replay records with exact beatmap joins.")
        return
    for path, matched, beatmap in selected:
        packet = build_packet(matched, beatmap)
        print(f"{matched['replay_id']}: starting three independent Gemini reviewers", flush=True)
        started = time.monotonic()
        roles = (("annotator", keys[0]), ("auditor", keys[1]), ("auditor", keys[2]))
        results = {}
        # Run the independent reviewers concurrently: three 240-second API
        # calls must not serialize into a 12-minute wait for a single replay.
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(call_gemini, key, packet, role): index
                for index, (role, key) in enumerate(roles)
            }
            for future in concurrent.futures.as_completed(futures):
                index = futures[future]
                role = roles[index][0]
                results[index] = future.result()
                print(
                    f"{matched['replay_id']}: reviewer {index + 1}/3 ({role}) "
                    f"completed in {time.monotonic() - started:.1f}s",
                    flush=True,
                )
        first, second, third = (results[index] for index in range(3))
        agreed = consensus(first, second, third)
        output = {
            "schema_version": 1,
            "replay_id": matched["replay_id"],
            "label_type": "gemini_triple_review_proposal",
            "model": MODEL,
            "source": "exact_osr_md5_plus_one_to_one_replay_map_match",
            "status": "needs_human_review",
            "packet_summary": {
                "mode": packet["mode"],
                "matched_rows": packet["coverage"]["matched_rows"],
                "map_objects": packet["coverage"]["map_objects"],
                "sections": len(packet["sections_8s"]),
            },
            "annotator": first,
            "auditor": second,
            "independent_reviewer": third,
            "consensus": agreed,
            "skill_eligibility": packet["skill_eligibility"],
            "warning": "AI-generated proposal only. Every target requires explicit human review; never train directly from this file.",
        }
        out = proposal_dir / path.name
        out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"{matched['replay_id']}: saved proposal in {time.monotonic() - started:.1f}s; "
            f"unanimous={len(agreed['agreement'])}/6; disagreements={len(agreed['disagreements'])}",
            flush=True,
        )
    print(f"Created {len(selected)} triple-reviewed proposals; no trusted labels were modified.")


if __name__ == "__main__":
    main()
