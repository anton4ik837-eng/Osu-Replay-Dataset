#!/usr/bin/env python3
"""Train/predict a replay-segment coach from permissioned coach-video annotations.

Videos are not uploaded or learned from as opaque MP4 files. A reviewer links a
short, timestamped coach observation to the exact replay segment it discusses.
The model learns whether that segment was judged good or weak for one skill.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

SKILLS = (
    "timing_level", "rhythm_stability", "aim_control",
    "reading_consistency", "stream_stability", "burst_control",
)
BUTTONS = ("left1", "right1", "left2", "right2", "smoke")
FEATURES = (
    "frame_count_log", "duration_s", "frame_interval_median_ms",
    "frame_interval_iqr_ms", "coordinate_coverage", "cursor_x_std",
    "cursor_y_std", "cursor_step_mean", "cursor_speed_p95",
    "active_button_ratio", "press_rate_hz", "press_gap_median_ms",
    "press_gap_cv", "long_press_gap_ratio", "key_switch_rate",
    "mode_standard", "mode_mania",
)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_annotations(path: Path):
    if not path.is_file():
        raise ValueError(f"Missing annotation file: {path}")
    rows = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if item.get("schema_version") != 1:
            raise ValueError(f"{path}:{line_no}: schema_version must be 1.")
        rid = item.get("replay_id")
        if not isinstance(rid, str) or not rid or Path(rid).name != rid:
            raise ValueError(f"{path}:{line_no}: invalid replay_id.")
        start, end = item.get("start_ms"), item.get("end_ms")
        if not finite(start) or not finite(end) or start < 0 or end <= start:
            raise ValueError(f"{path}:{line_no}: invalid start_ms/end_ms.")
        if item.get("skill") not in SKILLS:
            raise ValueError(f"{path}:{line_no}: unsupported skill.")
        if item.get("quality") not in ("good", "weak"):
            raise ValueError(f"{path}:{line_no}: quality must be good or weak.")
        source = item.get("source")
        if not isinstance(source, dict) or source.get("usage_permission") is not True:
            raise ValueError(
                f"{path}:{line_no}: source.usage_permission must be true; "
                "only owned or explicitly permissioned coaching material can be used."
            )
        if not isinstance(source.get("video_id"), str) or not source["video_id"].strip():
            raise ValueError(f"{path}:{line_no}: source.video_id is required.")
        if not finite(source.get("timestamp_seconds")) or source["timestamp_seconds"] < 0:
            raise ValueError(f"{path}:{line_no}: source.timestamp_seconds is required.")
        for field in ("coach_note", "recommendation"):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > 500:
                raise ValueError(f"{path}:{line_no}: {field} must be 1..500 characters.")
        rows.append(item)
    if not rows:
        raise ValueError("No coach annotations found.")
    return rows


def segment_features(event, start_ms, end_ms):
    frames = [
        f for f in event.get("frames", [])
        if finite(f.get("time")) and start_ms <= float(f["time"]) <= end_ms
    ]
    if len(frames) < 3:
        raise ValueError("Annotated replay segment contains fewer than 3 frames.")
    intervals = [float(f["interval"]) for f in frames if finite(f.get("interval")) and f["interval"] > 0]
    active = []
    onsets = []
    previous = {key: False for key in BUTTONS}
    coords = []
    key_changes = 0
    previous_active = None
    for frame in frames:
        buttons = frame.get("buttons")
        if isinstance(buttons, dict):
            state = tuple(bool(buttons.get(k, False)) for k in BUTTONS)
            is_active = any(state)
            active.append(float(is_active))
            if previous_active is not None and state != previous_active:
                key_changes += 1
            previous_active = state
            if any(state[i] and not previous[BUTTONS[i]] for i in range(len(BUTTONS))):
                onsets.append(float(frame["time"]))
            previous = {key: bool(buttons.get(key, False)) for key in BUTTONS}
        else:
            active.append(0.0)
        if finite(frame.get("x")) and finite(frame.get("y")):
            coords.append((float(frame["x"]), float(frame["y"]), float(frame.get("time", 0))))
    gaps = [b - a for a, b in zip(onsets, onsets[1:]) if b > a]
    gap_median = float(np.median(gaps)) if gaps else 0.0
    gap_cv = float(np.std(gaps) / np.mean(gaps)) if len(gaps) > 1 and np.mean(gaps) else 0.0
    speeds, steps = [], []
    for a, b in zip(coords, coords[1:]):
        dt = max((b[2] - a[2]) / 1000.0, 0.001)
        distance = math.hypot(b[0] - a[0], b[1] - a[1])
        steps.append(distance)
        speeds.append(distance / dt)
    duration_s = max((end_ms - start_ms) / 1000.0, 0.001)
    xvals = [p[0] / 512.0 for p in coords]
    yvals = [p[1] / 384.0 for p in coords]
    q25, q75 = (np.percentile(intervals, [25, 75]) if intervals else (0.0, 0.0))
    return [
        math.log1p(len(frames)), duration_s,
        float(np.median(intervals)) if intervals else 0.0, float(q75 - q25),
        len(coords) / len(frames), float(np.std(xvals)) if xvals else 0.0,
        float(np.std(yvals)) if yvals else 0.0,
        float(np.mean(steps)) if steps else 0.0,
        float(np.percentile(speeds, 95)) if speeds else 0.0,
        float(np.mean(active)) if active else 0.0, len(onsets) / duration_s,
        gap_median, gap_cv,
        (sum(g > max(2.5 * gap_median, 250.0) for g in gaps) / len(gaps)) if gaps and gap_median else 0.0,
        key_changes / max(len(frames) - 1, 1),
        float(event.get("mode") == "standard"), float(event.get("mode") == "mania"),
    ]


def split_groups(rows, events, seed):
    groups = {}
    for row in rows:
        event = events[row["replay_id"]]
        group = event.get("player_group")
        # Explicit fallback is recorded in the artifact; replay-only splitting
        # cannot guarantee that one player's replays stay in one split.
        group = group if isinstance(group, str) and group else row["replay_id"]
        groups.setdefault(group, []).append(row)
    if len(groups) < 6:
        raise ValueError("Need at least 6 distinct player groups/replay IDs for train/validation/test.")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_train = max(1, int(len(keys) * 0.70))
    n_val = max(1, int(len(keys) * 0.15))
    assignments = {"train": keys[:n_train], "validation": keys[n_train:n_train+n_val],
                   "test": keys[n_train+n_val:]}
    if not assignments["test"]:
        assignments["test"] = [assignments["validation"].pop()]
    result = {name: [row for key in assigned for row in groups[key]]
              for name, assigned in assignments.items()}
    for name, subset in result.items():
        classes = {row["quality"] for row in subset}
        if classes != {"good", "weak"}:
            raise ValueError(f"{name} split must contain both good and weak coach labels; found {sorted(classes)}.")
    return result, all(
        isinstance(events[row["replay_id"]].get("player_group"), str)
        and bool(events[row["replay_id"]].get("player_group"))
        for row in rows
    )


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def forward(x, p):
    hidden = np.tanh(x @ p["w1"] + p["b1"])
    return sigmoid(hidden @ p["w2"] + p["b2"])


def train_network(x_train, y_train, x_val, y_val, epochs, seed):
    rng = np.random.default_rng(seed)
    n_in = x_train.shape[1]
    hidden = 24
    p = {
        "w1": rng.normal(0, math.sqrt(2 / (n_in + hidden)), (n_in, hidden)),
        "b1": np.zeros(hidden),
        "w2": rng.normal(0, math.sqrt(2 / (hidden + 1)), (hidden, 1)),
        "b2": np.zeros(1),
    }
    best, best_loss, best_epoch, stale = None, float("inf"), 0, 0
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(val) for k, val in p.items()}
    step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), 32):
            ix = order[start:start + 32]
            x, y = x_train[ix], y_train[ix, None]
            h = np.tanh(x @ p["w1"] + p["b1"])
            z = sigmoid(h @ p["w2"] + p["b2"])
            dz = (z - y) / max(len(ix), 1)
            dh = (dz @ p["w2"].T) * (1 - h * h)
            grads = {
                "w1": x.T @ dh, "b1": dh.sum(0),
                "w2": h.T @ dz, "b2": dz.sum(0),
            }
            step += 1
            for key in p:
                m[key] = .9 * m[key] + .1 * grads[key]
                v[key] = .999 * v[key] + .001 * (grads[key] ** 2)
                mh = m[key] / (1 - .9 ** step)
                vh = v[key] / (1 - .999 ** step)
                p[key] -= .003 * mh / (np.sqrt(vh) + 1e-8)
        pred = np.clip(forward(x_val, p), 1e-7, 1 - 1e-7)
        loss = float(-np.mean(y_val[:, None] * np.log(pred) + (1-y_val[:, None]) * np.log(1-pred)))
        if loss < best_loss - 1e-6:
            best, best_loss, best_epoch, stale = {k: a.copy() for k, a in p.items()}, loss, epoch, 0
        else:
            stale += 1
            if stale >= 60:
                break
    return best, best_epoch, best_loss


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("."))
    ap.add_argument("--annotations", type=Path, default=Path("labels/coach_video_segments.jsonl"))
    ap.add_argument("--output", type=Path, default=Path("models/coach-video-model.json"))
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predict-event-file", type=Path)
    ap.add_argument("--skill", choices=SKILLS)
    ap.add_argument("--start-ms", type=float)
    ap.add_argument("--end-ms", type=float)
    args = ap.parse_args()
    root = args.data_root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    model_path = output

    if args.predict_event_file:
        if args.start_ms is None or args.end_ms is None:
            raise ValueError("Prediction requires --start-ms and --end-ms.")
        model = json.loads(model_path.read_text(encoding="utf-8"))
        event = json.loads(args.predict_event_file.read_text(encoding="utf-8"))
        base = np.asarray(segment_features(event, args.start_ms, args.end_ms), dtype=float)
        mean = np.asarray(model["normalization"]["mean"])
        scale = np.asarray(model["normalization"]["scale"])
        weights = {k: np.asarray(v) for k, v in model["weights"].items()}
        selected = [args.skill] if args.skill else list(SKILLS)
        results = []
        for skill_name in selected:
            onehot = np.asarray([float(skill_name == name) for name in SKILLS])
            raw = np.concatenate([base, onehot])
            z = (raw - mean) / scale
            probability = float(forward(z[None, :], weights)[0, 0])
            item = {"skill": skill_name, "quality": "good" if probability >= .5 else "weak",
                    "good_probability": round(probability, 4)}
            if probability < .5:
                candidates = [e for e in model.get("coach_examples", [])
                              if e.get("skill") == skill_name and e.get("quality") == "weak"]
                if candidates:
                    def distance(example):
                        ex = np.asarray(example["features"] + onehot.tolist(), dtype=float)
                        return float(np.linalg.norm((ex - mean) / scale - z))
                    nearest = min(candidates, key=distance)
                    item["suggested_focus"] = nearest.get("recommendation")
                    item["coach_evidence"] = nearest.get("coach_note")
                    item["source"] = nearest.get("source")
            results.append(item)
        print(json.dumps({"replay_id": event.get("replay_id"),
                          "segment_ms": [args.start_ms, args.end_ms],
                          "weak_areas": [x for x in results if x["quality"] == "weak"],
                          "strengths": [x for x in results if x["quality"] == "good"],
                          "skills": results,
                          "note": "Coach-supervised estimates. Recommendations are retrieved from the nearest permissioned weak example; inspect the replay before acting."},
                         ensure_ascii=False, indent=2))
        return

    annotation_path = args.annotations if args.annotations.is_absolute() else root / args.annotations
    rows = load_annotations(annotation_path)
    events = {}
    for row in rows:
        rid = row["replay_id"]
        if rid not in events:
            event_path = root / "processed" / "events" / f"{rid}.json"
            if not event_path.is_file():
                raise ValueError(f"Missing parsed event file for {rid}: {event_path}")
            events[rid] = json.loads(event_path.read_text(encoding="utf-8"))
            if events[rid].get("replay_id") != rid:
                raise ValueError(f"{rid}: event replay_id mismatch.")
        row["_features"] = segment_features(events[rid], float(row["start_ms"]), float(row["end_ms"]))
    splits, player_disjoint = split_groups(rows, events, args.seed)
    if min(len(splits[s]) for s in splits) < 4:
        raise ValueError("Each split needs at least 4 coach-labelled segments.")
    skill_index = {name: i for i, name in enumerate(SKILLS)}
    def matrix(subset):
        x, y = [], []
        for row in subset:
            onehot = [float(skill_index[row["skill"]] == i) for i in range(len(SKILLS))]
            x.append(row["_features"] + onehot)
            y.append(float(row["quality"] == "good"))
        return np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    train_x, train_y = matrix(splits["train"])
    val_x, val_y = matrix(splits["validation"])
    test_x, test_y = matrix(splits["test"])
    mean, scale = train_x.mean(0), train_x.std(0)
    scale[scale < 1e-8] = 1.0
    train_x, val_x, test_x = [(x - mean) / scale for x in (train_x, val_x, test_x)]
    params, best_epoch, val_loss = train_network(train_x, train_y, val_x, val_y, args.epochs, args.seed)
    probabilities = forward(test_x, params).ravel()
    predictions = probabilities >= .5
    accuracy = float(np.mean(predictions == test_y))
    majority = max(float(np.mean(test_y)), 1 - float(np.mean(test_y)))
    if accuracy <= majority:
        raise ValueError(f"Coach model did not beat test majority baseline ({accuracy:.3f} <= {majority:.3f}); no model exported.")
    payload = {
        "model_name": "Replay Lab coach-video segment classifier",
        "model_version": "0.1.0", "model_type": "coach_supervised_segment_quality",
        "trained": True, "skills": list(SKILLS), "feature_names": list(FEATURES) + [f"skill_{s}" for s in SKILLS],
        "architecture": {"hidden": 24, "outputs": 1, "activation": "tanh/sigmoid"},
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "weights": {k: v.tolist() for k, v in params.items()},
        "coach_examples": [
            {"skill": row["skill"], "quality": row["quality"],
             "features": row["_features"], "coach_note": row["coach_note"],
             "recommendation": row["recommendation"], "source": row["source"]}
            for row in splits["train"]
        ],
        "training": {
            "epochs_requested": args.epochs, "best_epoch": best_epoch, "validation_loss": val_loss,
            "counts": {k: len(v) for k, v in splits.items()}, "test_accuracy": round(accuracy, 4),
            "test_majority_baseline": round(majority, 4), "player_disjoint": player_disjoint,
            "limitations": ["Labels describe only coach-reviewed replay segments.",
                           "Generic tutorial advice without a linked replay segment is not a skill label.",
                           "Predictions are not calibrated until more independent coach-labelled videos are added."]
        }
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "best_epoch": best_epoch,
                      "test_accuracy": round(accuracy, 4), "test_majority_baseline": round(majority, 4),
                      "player_disjoint": player_disjoint}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"COACH VIDEO TRAINING STOPPED: {exc}", file=sys.stderr)
        raise SystemExit(2)
