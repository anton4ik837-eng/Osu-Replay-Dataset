#!/usr/bin/env python3
"""Build/query the neural replay behaviour index and report recorded score results.

The encoder measures behavioural resemblance. Score results are parsed from the
original replay metadata; they are not predictions made by the neural encoder.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

try:
    from .replay_ids import is_valid_replay_id
except ImportError:  # Direct script execution from the training directory.
    from replay_ids import is_valid_replay_id

FEATURE_NAMES = [
    "x_norm", "y_norm", "coordinate_present", "interval_log",
    "dx_norm", "dy_norm", "speed_log",
    "left1", "right1", "left2", "right2", "smoke",
    "button_state_present", "mode_standard", "mode_mania",
]


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def frame_matrix(event, max_frames=5000):
    mode = event.get("mode")
    if mode not in ("standard", "mania"):
        raise ValueError("Unsupported replay mode.")
    frames = event.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Replay has no parsed frames.")
    indices = np.linspace(0, len(frames) - 1, min(len(frames), max_frames), dtype=int)
    rows, previous = [], None
    for raw_index in indices:
        frame = frames[int(raw_index)]
        interval = frame.get("interval")
        interval = float(interval) if finite(interval) else 0.0
        buttons = frame.get("buttons")
        present = isinstance(buttons, dict)
        keys = [float(bool(buttons.get(k, False))) for k in
                ("left1", "right1", "left2", "right2", "smoke")] if present else [0.0] * 5
        x = frame.get("x") if mode == "standard" else None
        y = frame.get("y") if mode == "standard" else None
        has_xy = finite(x) and finite(y)
        xn, yn = (float(x) / 512.0, float(y) / 384.0) if has_xy else (0.0, 0.0)
        dx = dy = speed = 0.0
        if has_xy and previous is not None:
            dt = max(interval, 1.0) / 1000.0
            dx, dy = (float(x) - previous[0]) / 512.0, (float(y) - previous[1]) / 384.0
            speed = math.log1p(min(math.hypot(dx, dy) / dt, 10000.0)) / math.log1p(10000.0)
        previous = (float(x), float(y)) if has_xy else None
        rows.append([float(np.clip(xn, -2, 2)), float(np.clip(yn, -2, 2)),
                     float(has_xy), math.log1p(max(interval, 0.0)) / math.log1p(1000.0),
                     float(np.clip(dx, -2, 2)), float(np.clip(dy, -2, 2)), float(speed),
                     *keys, float(present), float(mode == "standard"), float(mode == "mania")])
    return np.asarray(rows, dtype=np.float32)


def metrics(event, matrix):
    frames = event["frames"]
    intervals = np.asarray([float(f["interval"]) for f in frames
                            if finite(f.get("interval")) and float(f["interval"]) > 0], dtype=float)
    coord = matrix[:, 2] > 0
    buttons = matrix[:, 7:12]
    active = np.any(buttons > 0, axis=1)
    result = {
        "frame_count": int(len(frames)),
        "sampled_frame_count": int(len(matrix)),
        "coordinate_coverage": round(float(coord.mean()), 4),
        "button_state_coverage": round(float(matrix[:, 12].mean()), 4),
        "active_button_frame_ratio": round(float(active.mean()), 4),
    }
    if intervals.size:
        result.update({
            "median_frame_interval_ms": round(float(np.median(intervals)), 3),
            "frame_interval_iqr_ms": round(float(np.percentile(intervals, 75) - np.percentile(intervals, 25)), 3),
        })
    else:
        result.update({"median_frame_interval_ms": None, "frame_interval_iqr_ms": None})
    if coord.any():
        result["cursor_path_step_mean_norm"] = round(float(np.linalg.norm(matrix[:, 4:6], axis=1)[coord].mean()), 6)
        result["cursor_speed_p95_norm"] = round(float(np.percentile(matrix[:, 6][coord], 95)), 6)
    else:
        result.update({"cursor_path_step_mean_norm": None, "cursor_speed_p95_norm": None})
    return result


def encode(matrix, model):
    if model.get("model_type") != "self_supervised_reconstruction_encoder":
        raise ValueError("Unsupported encoder artifact.")
    if model.get("feature_names") != FEATURE_NAMES:
        raise ValueError("Encoder feature schema mismatch.")
    norm = model["normalization"]
    mean, scale = np.asarray(norm["mean"], dtype=np.float32), np.asarray(norm["scale"], dtype=np.float32)
    if mean.shape != (len(FEATURE_NAMES),) or scale.shape != mean.shape or np.any(scale <= 0):
        raise ValueError("Invalid encoder normalization.")
    w = {k: np.asarray(v, dtype=np.float32) for k, v in model["encoder_weights"].items()}
    x = (matrix - mean) / scale
    hidden = np.tanh(x @ w["w1"] + w["b1"])
    latent = np.tanh(hidden @ w["w2"] + w["b2"])
    # Mean and standard deviation summarise the sequence representation.
    embedding = np.concatenate([latent.mean(axis=0), latent.std(axis=0)])
    norm_value = float(np.linalg.norm(embedding))
    if not np.isfinite(embedding).all() or norm_value < 1e-10:
        raise ValueError("Encoder produced an invalid embedding.")
    return embedding / norm_value


def score_result(event):
    result = event.get("score_result")
    if not isinstance(result, dict):
        return None
    return result


def load_event(path):
    event = json.loads(path.read_text(encoding="utf-8"))
    replay_id = event.get("replay_id")
    mode = event.get("mode")
    if replay_id != path.stem or not is_valid_replay_id(replay_id, mode):
        raise ValueError(f"{path}: replay ID or filename format is invalid.")
    return event


def build_index(root, encoder_path, output):
    model = json.loads(encoder_path.read_text(encoding="utf-8"))
    entries = []
    for path in sorted((root / "processed" / "events").glob("*.json")):
        if path.name == "README.md":
            continue
        event = load_event(path)
        if event.get("mode") not in ("standard", "mania"):
            continue
        matrix = frame_matrix(event)
        entries.append({
            "replay_id": event["replay_id"], "mode": event["mode"],
            "beatmap_id": event.get("beatmap_id"), "beatmap_md5": event.get("beatmap_md5"),
            "duration_ms": event.get("duration_ms"),
            "embedding": encode(matrix, model).tolist(),
            "metrics": metrics(event, matrix),
            "score_result": score_result(event),
        })
    if not entries:
        raise ValueError("No parsed replay events found.")
    payload = {
        "index_name": "Replay Lab neural behaviour index",
        "index_version": "0.2.0",
        "model_type": "unsupervised_replay_similarity",
        "skill_scorer": False,
        "encoder_model_version": model.get("model_version"),
        "parser_version": model.get("parser_version"),
        "entries": entries,
        "limitations": [
            "Similarity is behavioural resemblance, not player skill or rank.",
            "No beatmap matching or human-reviewed skill labels are used.",
            "Replay neighbours are not independent test-set performance.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(entries)


def query_index(event_path, index_path, encoder_path, limit=5):
    event = load_event(event_path)
    if event.get("mode") not in ("standard", "mania"):
        raise ValueError("Unsupported replay mode.")
    matrix = frame_matrix(event)
    model = json.loads(encoder_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("parser_version") != model.get("parser_version"):
        raise ValueError("Index and encoder parser versions differ.")
    vector = encode(matrix, model)
    candidates = []
    for item in index["entries"]:
        if item["replay_id"] == event["replay_id"] or item["mode"] != event["mode"]:
            continue
        other = np.asarray(item["embedding"], dtype=float)
        similarity = float(np.dot(vector, other) / max(np.linalg.norm(other), 1e-12))
        candidates.append({"replay_id": item["replay_id"], "similarity": round(similarity, 5),
                           "metrics": item["metrics"]})
    candidates.sort(key=lambda x: x["similarity"], reverse=True)
    return {
        "replay_id": event["replay_id"], "mode": event["mode"],
        "beatmap_id": event.get("beatmap_id"), "beatmap_md5": event.get("beatmap_md5"),
        "model": "Replay Lab neural behaviour encoder 0.2.0",
        "metrics": metrics(event, matrix),
        "score_result": score_result(event),
        "nearest_replays": candidates[:max(1, limit)],
        "interpretation": (
            "Recorded accuracy, judgements, combo and rank come from the .osr score header. "
            "Neural similarity is behavioural resemblance, not player skill."
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("."))
    ap.add_argument("--encoder", type=Path, default=Path("models/replay-encoder.json"))
    ap.add_argument("--index", type=Path, default=Path("models/replay-reference-index.json"))
    ap.add_argument("--build-index", action="store_true")
    ap.add_argument("--event-file", type=Path)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    root = args.data_root.resolve()
    encoder = args.encoder if args.encoder.is_absolute() else root / args.encoder
    index = args.index if args.index.is_absolute() else root / args.index
    if args.build_index:
        count = build_index(root, encoder, index)
        print(json.dumps({"index": str(index), "indexed_replays": count}, indent=2))
    elif args.event_file:
        event_file = args.event_file if args.event_file.is_absolute() else root / args.event_file
        print(json.dumps(query_index(event_file, index, encoder, args.top), ensure_ascii=False, indent=2))
    else:
        ap.error("Use --build-index or --event-file PATH.")


if __name__ == "__main__":
    main()
