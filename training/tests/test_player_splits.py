import json
import tempfile
import unittest
from pathlib import Path

from training.create_player_splits import assign_groups, load_player_groups


class PlayerSplitTests(unittest.TestCase):
    def test_player_groups_never_cross_splits(self):
        groups = {
            "private-hmac-a": ["std_000001", "std_000002", "mania_000001"],
            "private-hmac-b": ["std_000003", "mania_000002"],
            "private-hmac-c": ["std_000004"],
            "private-hmac-d": ["mania_000003", "mania_000004"],
        }
        splits = assign_groups(groups, seed=7)
        owner = {rid: split for split, ids in splits.items() for rid in ids}
        for ids in groups.values():
            self.assertEqual(len({owner[rid] for rid in ids}), 1)
        self.assertEqual(set(owner), {rid for ids in groups.values() for rid in ids})

    def test_missing_player_groups_fall_back_to_replay_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ("processed/features", "processed/events", "labels"):
                (root / folder).mkdir(parents=True)
            replay_ids = ["std_000001", "std_000002", "mania_000001"]
            for rid in replay_ids:
                for folder in ("processed/features", "labels"):
                    (root / folder / f"{rid}.json").write_text(json.dumps({"replay_id": rid}))
                (root / "processed/events" / f"{rid}.json").write_text(
                    json.dumps({"replay_id": rid, "mode": "mania" if rid.startswith("mania_") else "standard", "player_group": None})
                )
            groups = load_player_groups(root)
            self.assertEqual(set(groups), set(replay_ids))
            self.assertTrue(all(groups[rid] == [rid] for rid in replay_ids))


if __name__ == "__main__":
    unittest.main()
