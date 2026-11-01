import json
import tempfile
import unittest
from pathlib import Path

from training.pretrain_encoder import FEATURE_NAMES, PARSER_VERSION, frame_matrix, pretrain, split_replays


def event(replay_id, mode):
    frames = []
    for i in range(30):
        frames.append({
            "interval": 16 + (i % 4),
            "x": 100 + i if mode == "standard" else None,
            "y": 120 + i if mode == "standard" else None,
            "buttons": {"left1": i % 2 == 0, "right1": False, "left2": False, "right2": False, "smoke": False},
        })
    return {"replay_id": replay_id, "mode": mode, "parser_version": PARSER_VERSION, "frames": frames}


class PretrainEncoderTests(unittest.TestCase):
    def test_mode_aware_feature_extraction(self):
        standard = frame_matrix(event("std_000001", "standard"))
        mania = frame_matrix(event("mania_000001", "mania"))
        self.assertEqual(standard.shape[1], len(FEATURE_NAMES))
        self.assertEqual(mania.shape[1], len(FEATURE_NAMES))
        self.assertEqual(float(standard[0, 2]), 1.0)
        self.assertEqual(float(mania[0, 2]), 0.0)
        self.assertEqual(float(mania[0, -1]), 1.0)

    def test_split_is_replay_disjoint(self):
        events = {f"std_{i:06d}": frame_matrix(event(f"std_{i:06d}", "standard")) for i in range(1, 7)}
        events.update({f"mania_{i:06d}": frame_matrix(event(f"mania_{i:06d}", "mania")) for i in range(1, 7)})
        train, validation = split_replays(events)
        self.assertFalse(set(train) & set(validation))
        self.assertTrue(validation)
        self.assertEqual(set(train + validation), set(events))
        self.assertTrue(any(x.startswith("std_") for x in train + validation))
        self.assertTrue(any(x.startswith("mania_") for x in train + validation))

    def test_pretraining_exports_encoder_not_skill_scorer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "processed" / "events").mkdir(parents=True)
            for mode, prefix in (("standard", "std"), ("mania", "mania")):
                for i in range(1, 7):
                    rid = f"{prefix}_{i:06d}"
                    (root / "processed" / "events" / f"{rid}.json").write_text(
                        json.dumps(event(rid, mode)), encoding="utf-8")
            output = root / "models" / "replay-encoder.json"
            result = pretrain(root, output, epochs=3, seed=7)
            self.assertTrue(output.is_file())
            self.assertTrue(result["trained"])
            self.assertFalse(result["skill_scorer"])
            self.assertEqual(result["architecture"]["latent_size"], 8)
            self.assertIn("beats_validation_baseline", result["training"])
            used = result["training"]["train_replays"] + result["training"]["validation_replays"]
            self.assertEqual(len(used), 12)
            self.assertTrue(any(rid.startswith("std_") for rid in used))
            self.assertTrue(any(rid.startswith("mania_") for rid in used))


if __name__ == "__main__":
    unittest.main()
