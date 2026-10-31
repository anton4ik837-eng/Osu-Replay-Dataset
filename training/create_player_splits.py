#!/usr/bin/env python3
"""Create player-disjoint train/validation/test splits without exporting player hashes."""
import argparse
import hashlib
import json
from pathlib import Path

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

    groups = {}
    for replay_id in ids:
        event = json.loads((event_dir / f"{replay_id}.json").read_text(encoding="utf-8"))
        group = event.get("player_group")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(
                f"{replay_id}: player_group is missing; configure REPLAY_PLAYER_SALT "
                "and re-run event extraction before creating player-disjoint splits."
            )
        groups.setdefault(group, []).append(replay_id)

    if len(groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct player groups for train/validation/test; found {len(groups)}."
        )
    return groups


def assign_groups(groups, seed=42):
    # The HMAC values are used only in memory for deterministic ordering and are
    # never written to split files or reports.
    ordered = sorted(
        groups.items(),
        key=lambda item: (-len(item[1]), hashlib.sha256(f"{seed}:{item[0]}".encode()).hexdigest()),
    )
    names = ("train", "validation", "test")
    assigned = {name: [] for name in names}
    counts = {name: 0 for name in names}
    total = sum(len(ids) for ids in groups.values())
    targets = {name: total * RATIOS[name] for name in names}

    # Seed each split with one whole player before balancing remaining groups.
    for name, (group, ids) in zip(names, ordered[:3]):
        assigned[name].extend(ids)
        counts[name] += len(ids)

    for group, ids in ordered[3:]:
        name = max(names, key=lambda n: (targets[n] - counts[n]) / max(targets[n], 1.0))
        assigned[name].extend(ids)
        counts[name] += len(ids)

    for name in names:
        assigned[name].sort()
    return assigned


def write_splits(root: Path, splits):
    folder = root / "splits"
    folder.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        (folder / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return {
        name: {"replays": len(ids), "players": sum(
            1 for group_ids in _group_values if set(group_ids).intersection(ids)
        )}
        for name, ids in splits.items()
    }


_group_values = []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.data_root.resolve()
    groups = load_player_groups(root)
    splits = assign_groups(groups, args.seed)

    # Assert that each player is represented in exactly one split.
    owner = {}
    for split, ids in splits.items():
        for replay_id in ids:
            owner[replay_id] = split
    for group_ids in groups.values():
        if len({owner[rid] for rid in group_ids}) != 1:
            raise ValueError("Player leakage detected.")

    global _group_values
    _group_values = list(groups.values())
    report = write_splits(root, splits)
    print(json.dumps({
        "split_counts": report,
        "total_players": len(groups),
        "player_hashes_written": False,
        "seed": args.seed,
    }, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"SPLIT GENERATION STOPPED: {exc}")
