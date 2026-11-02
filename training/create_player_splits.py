#!/usr/bin/env python3
"""Create player-disjoint splits when possible, otherwise replay-disjoint splits."""
import argparse
import hashlib
import json
from pathlib import Path

try:
    from .replay_ids import is_valid_replay_id
except ImportError:
    from replay_ids import is_valid_replay_id

RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def load_player_groups(root: Path):
    feature_dir = root / "processed" / "features"
    label_dir = root / "labels"
    event_dir = root / "processed" / "events"
    ids = sorted(
        p.stem for p in feature_dir.glob("*.json")
        if p.is_file() and (label_dir / f"{p.stem}.json").is_file()
        and (event_dir / f"{p.stem}.json").is_file()
    )
    if not ids:
        raise ValueError("No replay IDs have features, labels, and extracted events.")
    ids = [
        replay_id for replay_id in ids
        if is_valid_replay_id(
            replay_id,
            json.loads((event_dir / f"{replay_id}.json").read_text(encoding="utf-8")).get("mode"),
        )
    ]

    if not ids:
        raise ValueError("No correctly named replay IDs have features, labels, and extracted events.")

    groups = {}
    for replay_id in ids:
        event = json.loads((event_dir / f"{replay_id}.json").read_text(encoding="utf-8"))
        if event.get("replay_id") != replay_id or not is_valid_replay_id(replay_id, event.get("mode")):
            continue
        group = event.get("player_group")
        if not isinstance(group, str) or not group.strip():
            # Unknown players are isolated by replay ID; never block training.
            group = replay_id
        groups.setdefault(group, []).append(replay_id)

    if len(groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct player groups for train/validation/test; found {len(groups)}."
        )
    return groups


def assign_groups(groups, seed=42):
    # HMAC values are used only in memory for deterministic ordering.
    # They are never written to split files or reports.
    ordered = sorted(
        groups.items(),
        key=lambda item: (
            -len(item[1]),
            hashlib.sha256(f"{seed}:{item[0]}".encode()).hexdigest(),
        ),
    )
    names = ("train", "validation", "test")
    assigned = {name: [] for name in names}
    counts = {name: 0 for name in names}
    total = sum(len(ids) for ids in groups.values())
    targets = {name: total * RATIOS[name] for name in names}

    # Reserve up to three independent groups per split before balancing.
    # Seeding only one group can leave validation/test with a single player
    # when one prolific player dominates the segment/replay volume.
    minimum_groups = min(3, len(ordered) // len(names))
    seed_groups = ordered[:minimum_groups * len(names)]
    for index, (_, ids) in enumerate(seed_groups):
        name = names[index % len(names)]
        assigned[name].extend(ids)
        counts[name] += len(ids)

    for _, ids in ordered[len(seed_groups):]:
        name = max(
            names,
            key=lambda key: (targets[key] - counts[key]) / max(targets[key], 1.0),
        )
        assigned[name].extend(ids)
        counts[name] += len(ids)

    for name in names:
        assigned[name].sort()
    return assigned


def write_splits(root: Path, splits, groups):
    folder = root / "splits"
    folder.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        (folder / f"{name}.txt").write_text(
            "\n".join(ids) + "\n", encoding="utf-8"
        )
    return {
        name: {
            "replays": len(ids),
            "groups": sum(bool(set(player_ids).intersection(ids)) for player_ids in groups.values()),
        }
        for name, ids in splits.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.data_root.resolve()
    groups = load_player_groups(root)
    splits = assign_groups(groups, args.seed)

    owner = {
        replay_id: split
        for split, replay_ids in splits.items()
        for replay_id in replay_ids
    }
    for player_ids in groups.values():
        if len({owner[replay_id] for replay_id in player_ids}) != 1:
            raise ValueError("Player leakage detected.")

    report = write_splits(root, splits, groups)
    player_disjoint = all(
        not group.startswith(("std_", "mania_"))
        for group in groups
    )
    print(json.dumps({
        "split_counts": report,
        "total_groups": len(groups),
        "player_disjoint": player_disjoint,
        "split_mode": "player-disjoint" if player_disjoint else "replay-disjoint-or-mixed",
        "player_hashes_written": False,
        "seed": args.seed,
    }, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"SPLIT GENERATION STOPPED: {exc}")
