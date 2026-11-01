#!/usr/bin/env python3
"""Self-supervised replay-event encoder pretraining.

This learns compact representations of replay motion/timing/button sequences.
It is NOT a skill scorer and does not create supervised skill labels.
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
PARSER_VERSION = "osu-parsers-4.1.7-events-v3"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def frame_matrix(event, max_frames_per_replay=5000):
    mode = event.get("mode")
    if mode not in ("standard", "mania"):
        raise ValueError(f"{event.get('replay_id')}: unsupported mode")
    frames = event.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{event.get('replay_id')}: no frames")
    if event.get("parser_version") != PARSER_VERSION:
        raise ValueError(f"{event.get('replay_id')}: parser version mismatch")

    indices = np.linspace(0, len(frames) - 1, min(len(frames), max_frames_per_replay), dtype=int)
    rows = []
    previous = None
    for index in indices:
        frame = frames[int(index)]
        interval = frame.get("interval")
        interval = float(interval) if _finite(interval) else 0.0
        buttons = frame.get("buttons")
        button_present = isinstance(buttons, dict)
        button_values = [float(bool(buttons.get(k, False))) for k in
                         ("left1", "right1", "left2", "right2", "smoke")] if button_present else [0.0] * 5

        # Mania legacy replay coordinates are not treated as Standard cursor aim.
        x = frame.get("x") if mode == "standard" else None
        y = frame.get("y") if mode == "standard" else None
        coord_present = _finite(x) and _finite(y)
        x_norm = float(x) / 512.0 if coord_present else 0.0
        y_norm = float(y) / 384.0 if coord_present else 0.0
        dx = dy = speed = 0.0
        if coord_present and previous is not None:
            dt = max(interval, 1.0) / 1000.0
            dx = (float(x) - previous[0]) / 512.0
            dy = (float(y) - previous[1]) / 384.0
            speed = math.log1p(min(math.hypot(dx, dy) / dt, 10000.0)) / math.log1p(10000.0)
        if coord_present:
            previous = (float(x), float(y))
        else:
            previous = None

        rows.append([
            float(np.clip(x_norm, -2, 2)),
            float(np.clip(y_norm, -2, 2)),
            float(coord_present),
            math.log1p(max(interval, 0.0)) / math.log1p(1000.0),
            float(np.clip(dx, -2, 2)),
            float(np.clip(dy, -2, 2)),
            float(speed),
            *button_values,
            float(button_present),
            float(mode == "standard"),
            float(mode == "mania"),
        ])
    return np.asarray(rows, dtype=np.float32)


def load_events(root, max_frames_per_replay=5000):
    folder = root / "processed" / "events"
    events = {}
    for path in sorted(folder.glob("*.json")):
        if path.name == "README.md":
            continue
        event = json.loads(path.read_text(encoding="utf-8"))
        # Include every extracted replay from both supported modes.
        # Only malformed IDs, mismatched filenames, and unsupported modes
        # are excluded; player metadata is optional.
        replay_id = event.get("replay_id")
        mode = event.get("mode")
        if mode not in ("standard", "mania"):
            continue
        if not is_valid_replay_id(replay_id, mode) or replay_id != path.stem:
            continue
        if replay_id in events:
            raise ValueError(f"duplicate replay ID: {replay_id}")
        events[replay_id] = frame_matrix(event, max_frames_per_replay)
    if not events:
        raise ValueError("No processed replay events found.")
    return events


def split_replays(events):
    # Deterministic holdout within each mode so both Standard and Mania
    # contribute to training and validation whenever enough files exist.
    train_ids, validation_ids = [], []
    for prefix in ("std_", "mania_"):
        ids = sorted(rid for rid in events if rid.startswith(prefix))
        if not ids:
            continue
        if len(ids) == 1:
            train_ids.extend(ids)
            continue
        held = set(ids[::5])
        if len(held) == len(ids):
            held = {ids[-1]}
        validation_ids.extend(sorted(held))
        train_ids.extend(rid for rid in ids if rid not in held)
    if len(events) < 2:
        raise ValueError("Need at least two valid replays for pretraining validation.")
    if not validation_ids and train_ids:
        validation_ids.append(train_ids.pop())
    if not train_ids or not validation_ids:
        raise ValueError("Could not construct train/validation replay split.")
    if set(train_ids) & set(validation_ids):
        raise ValueError("Replay leakage between pretraining splits.")
    return train_ids, validation_ids


def _init(rng, n_features, hidden, latent):
    def weight(a, b):
        return rng.normal(0, math.sqrt(2.0 / (a + b)), (a, b)).astype(np.float32)
    return {
        "w1": weight(n_features, hidden), "b1": np.zeros(hidden, np.float32),
        "w2": weight(hidden, latent), "b2": np.zeros(latent, np.float32),
        "w3": weight(latent, hidden), "b3": np.zeros(hidden, np.float32),
        "w4": weight(hidden, n_features), "b4": np.zeros(n_features, np.float32),
    }


def _forward(x, p):
    a1 = np.tanh(x @ p["w1"] + p["b1"])
    z = np.tanh(a1 @ p["w2"] + p["b2"])
    a3 = np.tanh(z @ p["w3"] + p["b3"])
    out = a3 @ p["w4"] + p["b4"]
    return a1, z, a3, out


def _loss_grad(x, p):
    a1, z, a3, out = _forward(x, p)
    diff = out - x
    loss = float(np.mean(diff * diff))
    grad = 2.0 * diff / max(diff.size, 1)
    g = {}
    g["w4"] = a3.T @ grad
    g["b4"] = grad.sum(axis=0)
    ga3 = grad @ p["w4"].T
    gz = (ga3 * (1.0 - a3 * a3)) @ p["w3"].T
    g["w3"] = z.T @ (ga3 * (1.0 - a3 * a3))
    g["b3"] = (ga3 * (1.0 - a3 * a3)).sum(axis=0)
    ga1 = gz * (1.0 - z * z)
    g["w2"] = a1.T @ ga1
    g["b2"] = ga1.sum(axis=0)
    gx = (ga1 @ p["w2"].T) * (1.0 - a1 * a1)
    g["w1"] = x.T @ gx
    g["b1"] = gx.sum(axis=0)
    return loss, g


def _standardise(train, other):
    joined = np.concatenate(train, axis=0)
    mean = joined.mean(axis=0)
    scale = joined.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return [(x - mean) / scale for x in train], [(x - mean) / scale for x in other], mean, scale


def pretrain(root, output, epochs=80, seed=42, hidden=16, latent=8):
    events = load_events(root)
    train_ids, validation_ids = split_replays(events)
    train_raw = [events[rid] for rid in train_ids]
    val_raw = [events[rid] for rid in validation_ids]
    train_scaled, val_scaled, mean, scale = _standardise(train_raw, val_raw)
    rng = np.random.default_rng(seed)
    params = _init(rng, len(FEATURE_NAMES), hidden, latent)
    best_loss = float("inf")
    best = None
    best_epoch = 0
    batch_size = 512

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train_scaled))
        for matrix_index in order:
            x = train_scaled[int(matrix_index)]
            permutation = rng.permutation(len(x))
            for start in range(0, len(permutation), batch_size):
                batch = x[permutation[start:start + batch_size]]
                _, grads = _loss_grad(batch, params)
                for key in params:
                    params[key] -= 0.003 * grads[key]
        total = 0.0
        count = 0
        for x in val_scaled:
            _, _, _, pred = _forward(x, params)
            total += float(np.sum((pred - x) ** 2))
            count += x.size
        val_loss = total / max(count, 1)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best = {key: value.copy() for key, value in params.items()}

    # Record baseline reconstruction error (predicting the training mean -> zero
    # after standardisation). The encoder is only considered useful if it beats it.
    baseline = float(np.mean(np.concatenate([x.reshape(-1) for x in val_scaled]) ** 2))
    if best is None or not math.isfinite(best_loss):
        raise ValueError("Pretraining failed to produce finite validation loss.")
    payload = {
        "model_name": "Replay Lab self-supervised event encoder",
        "model_version": "0.1.0",
        "model_type": "self_supervised_reconstruction_encoder",
        "trained": True,
        "skill_scorer": False,
        "architecture": {
            "input_size": len(FEATURE_NAMES), "hidden": hidden, "latent_size": latent,
            "decoder_hidden": hidden, "activation": "tanh", "objective": "reconstruction_mse",
        },
        "parser_version": PARSER_VERSION,
        "feature_names": FEATURE_NAMES,
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "encoder_weights": {key: best[key].tolist() for key in ("w1", "b1", "w2", "b2")},
        "training": {
            "seed": seed, "epochs": epochs, "best_epoch": best_epoch,
            "validation_reconstruction_mse": best_loss,
            "validation_mean_baseline_mse": baseline,
            "beats_validation_baseline": bool(best_loss < baseline),
            "train_replays": train_ids, "validation_replays": validation_ids,
            "train_frames": int(sum(len(x) for x in train_raw)),
            "validation_frames": int(sum(len(x) for x in val_raw)),
            "limitations": [
                "Replay-disjoint validation only; player-disjoint validation is not established.",
                "Unsupervised representation learning does not produce skill ratings.",
                "No beatmap matching or human-reviewed skill labels are used.",
                "Mania cursor coordinates are excluded from Standard aim features.",
            ],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("models/replay-encoder.json"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.data_root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    result = pretrain(root, output, epochs=args.epochs, seed=args.seed)
    print(json.dumps({
        "output": str(output), "trained": result["trained"],
        "skill_scorer": result["skill_scorer"],
        "validation_reconstruction_mse": result["training"]["validation_reconstruction_mse"],
        "validation_mean_baseline_mse": result["training"]["validation_mean_baseline_mse"],
        "beats_validation_baseline": result["training"]["beats_validation_baseline"],
    }, indent=2))


if __name__ == "__main__":
    main()
