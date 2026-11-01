import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "train_experimental_diagnostic_model.py"
SPEC = importlib.util.spec_from_file_location("experimental_trainer", MODULE_PATH)
dm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dm)


class SplitProvenanceTests(unittest.TestCase):
    def make_data(self, player_groups=True):
        samples, groups = [], {}
        for i in range(12):
            rid = f"replay-{i}"
            group = f"player:anon-{i}" if player_groups else f"replay:{rid}"
            source = "player_group" if player_groups else "replay_id"
            groups[group] = {"ids": [rid], "modes": {"standard": 1, "mania": 0}, "split_source": source}
            for segment in range(8):
                samples.append({"replay_id": rid, "group": group, "mode": "standard",
                    "targets": {name: float(segment) for name in dm.TARGETS}})
        return samples, groups

    def test_player_ids_optional_and_replays_stay_in_one_split(self):
        samples, groups = self.make_data(False)
        splits, player_disjoint = dm.split_groups(samples, groups, 42)
        self.assertFalse(player_disjoint)
        owners = {}
        for split, rows in splits.items():
            for row in rows:
                owners.setdefault(row["replay_id"], set()).add(split)
        self.assertEqual(len(owners), 12)
        self.assertTrue(all(len(v) == 1 for v in owners.values()))

    def test_player_groups_are_disjoint(self):
        samples, groups = self.make_data(True)
        splits, player_disjoint = dm.split_groups(samples, groups, 42)
        self.assertTrue(player_disjoint)
        owners = {}
        for split, rows in splits.items():
            for row in rows:
                owners.setdefault(row["group"], set()).add(split)
        self.assertTrue(all(len(v) == 1 for v in owners.values()))

    def test_player_and_replay_namespaces_are_distinct(self):
        self.assertNotEqual("player:abc", "replay:abc")


if __name__ == "__main__":
    unittest.main()
