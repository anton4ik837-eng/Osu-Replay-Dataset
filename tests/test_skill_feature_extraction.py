import unittest
from tools.extract_skill_features import extract, run_groups


class FeatureExtractionTests(unittest.TestCase):
    def test_exact_standard_join(self):
        matched = {
            "replay_id": "std_test", "mode": "standard",
            "match_method": "exact_osr_md5_plus_one_to_one_time_and_cursor",
            "beatmap_md5": "abc", "object_count": 4, "matched_count": 3,
            "miss_count": 1, "unmatched_press_count": 1,
            "rows": [
                {"object_index": 1, "time": 100, "offset_ms": -5, "miss": False, "aim_error_px": 4},
                {"object_index": 2, "time": 200, "offset_ms": 5, "miss": False, "aim_error_px": 8},
                {"object_index": 3, "time": 300, "offset_ms": 10, "miss": False, "aim_error_px": 6},
                {"object_index": 4, "time": 400, "offset_ms": None, "miss": True},
            ],
        }
        beatmap = {
            "beatmap_md5": "abc", "bpm_base": 180, "circle_size": 4,
            "approach_rate": 9, "overall_difficulty": 8,
            "object_count": 4,
            "objects": [{"time": t, "x": 100, "y": 100, "type": "circle"} for t in (100, 200, 300, 400)],
        }
        result = extract(matched, beatmap)
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["mode"], "standard")
        self.assertEqual(result["features"]["matched_count"], 3)
        self.assertAlmostEqual(result["features"]["early_ratio"], 1/3, places=6)
        self.assertEqual(result["features"]["mean_aim_error_px"], 6)
        self.assertEqual(result["features"]["bpm_estimate"], 180)


    def test_mania_chords_count_as_single_onsets(self):
        rows = [
            {"time": 0, "offset_ms": 1},
            {"time": 0, "offset_ms": -1},
            {"time": 100, "offset_ms": 2},
            {"time": 200, "offset_ms": -2},
            {"time": 200, "offset_ms": 1},
            {"time": 300, "offset_ms": 0},
            {"time": 400, "offset_ms": 1},
        ]
        streams, bursts = run_groups(rows)
        self.assertEqual(len(streams), 1)
        self.assertEqual(len(streams[0]), 7)
        self.assertEqual(bursts, [])

    def test_two_onset_burst_with_chord(self):
        rows = [
            {"time": 0, "offset_ms": 1},
            {"time": 0, "offset_ms": -1},
            {"time": 100, "offset_ms": 2},
        ]
        streams, bursts = run_groups(rows)
        self.assertEqual(streams, [])
        self.assertEqual(len(bursts), 1)
        self.assertEqual(len(bursts[0]), 3)

    def test_rejects_non_exact_join(self):
        with self.assertRaises(ValueError):
            extract({"match_method": "fuzzy", "beatmap_md5": "abc"}, {"beatmap_md5": "abc"})

    def test_rejects_checksum_mismatch(self):
        with self.assertRaises(ValueError):
            extract({"match_method": "exact_osr_md5", "beatmap_md5": "a"}, {"beatmap_md5": "b"})


if __name__ == "__main__":
    unittest.main()
