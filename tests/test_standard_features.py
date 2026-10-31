import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "build_standard_features.py"
spec = importlib.util.spec_from_file_location("standard_features", MODULE_PATH)
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)


class StandardFeatureTests(unittest.TestCase):
    def test_timing_points_ignore_inherited_sv_and_resolve_local_bpm(self):
        osu = """osu file format v14
[General]
Mode:0
[Difficulty]
CircleSize:4
ApproachRate:9
OverallDifficulty:8
[TimingPoints]
0,500,4,2,1,100,1,0
1000,-50,4,2,1,100,0,0
4000,400,4,2,1,100,1,0
[HitObjects]
64,64,500,1,0
64,64,4500,1,0
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "map.osu"
            path.write_text(osu, encoding="utf-8")
            beatmap = sf.parse_osu(path)
        self.assertEqual(beatmap["timing_points"], [(0.0, 500.0), (4000.0, 400.0)])
        self.assertEqual(beatmap["beat_length_at"](2000), 500.0)
        self.assertEqual(beatmap["beat_length_at"](4500), 400.0)
        self.assertAlmostEqual(60000 / beatmap["beat_length_at"](4500), 150.0)

    def test_alignment_is_monotonic_and_counts_unmatched_events(self):
        beatmap = {
            "objects": [(1000, 100, 100, "circle"), (1100, 120, 100, "circle"),
                        (1200, 140, 100, "circle")],
            "cs": 4.0, "ar": 9.0, "od": 8.0,
            "beat_length_at": lambda _t: 500.0,
        }
        event = {
            "duration_ms": 3000,
            "frames": [
                {"time": 800, "x": 0, "y": 0, "buttons": {"left1": True}},
                {"time": 810, "x": 0, "y": 0, "buttons": {"left1": False}},
                {"time": 1010, "x": 100, "y": 100, "buttons": {"left1": True}},
                {"time": 1020, "x": 100, "y": 100, "buttons": {"left1": False}},
                {"time": 1110, "x": 120, "y": 100, "buttons": {"left1": True}},
                {"time": 1120, "x": 120, "y": 100, "buttons": {"left1": False}},
                {"time": 1300, "x": 140, "y": 100, "buttons": {"left1": True}},
            ],
        }
        features, _ = sf.extract(event, beatmap)
        self.assertEqual(features["matched_count"], 2)
        self.assertEqual(features["missed_object_count"], 1)
        self.assertEqual(features["extra_press_count"], 1)
        self.assertAlmostEqual(features["mean_offset_ms"], 10.0)


if __name__ == "__main__":
    unittest.main()
