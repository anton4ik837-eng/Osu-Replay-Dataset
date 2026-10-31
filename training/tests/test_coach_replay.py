import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coach_replay import coach, extract_onsets, interval_stats


class CoachReplayTests(unittest.TestCase):
    def test_chords_count_as_one_onset(self):
        frames = [
            {"time": 0, "buttons": {"left1": False, "right1": False}},
            {"time": 100, "buttons": {"left1": True, "right1": True}},
            {"time": 200, "buttons": {"left1": False, "right1": False}},
            {"time": 300, "buttons": {"left1": True, "right1": False}},
        ]
        self.assertEqual(extract_onsets(frames), [100.0, 300.0])

    def test_stable_intervals_have_zero_cv(self):
        stats = interval_stats([0, 100, 200, 300, 400])
        self.assertEqual(stats["cv"], 0.0)
        self.assertEqual(stats["median_ms"], 100.0)

    def test_report_contains_evidence_and_limits(self):
        frames = []
        t = 0
        for i in range(100):
            frames.append({"time": t, "buttons": {"left1": i % 2 == 1}})
            t += 100
        event = {
            "replay_id": "std_test01", "mode": "standard",
            "duration_ms": 10000, "frames": frames,
            "score_result": {
                "accuracy": 0.95, "rank": "A", "passed": True,
                "max_combo": 100, "total_hits": 100,
                "counts": {"count_miss": 1},
            },
        }
        report = coach(event)
        self.assertEqual(report["replay_id"], "std_test01")
        self.assertTrue(report["overall_input"]["press_onsets"] > 10)
        self.assertIn("what_works", report)
        self.assertIn("what_needs_work", report)
        self.assertIn("recommendations", report)
        self.assertTrue(report["not_evaluated_without_beatmap"])

    def test_mania_report_does_not_claim_aim_metrics(self):
        frames = []
        for i in range(80):
            frames.append({
                "time": i * 125,
                "buttons": {"left1": i % 2 == 1, "right1": False,
                            "left2": False, "right2": False, "smoke": False},
            })
        report = coach({
            "replay_id": "mania_test01", "mode": "mania",
            "duration_ms": 10000, "frames": frames,
            "score_result": {"accuracy": 0.98, "rank": "A", "passed": True,
                             "max_combo": 80, "total_hits": 80,
                             "counts": {"count_miss": 0}},
        })
        self.assertEqual(report["mode"], "mania")
        self.assertTrue(all("aim" not in item.lower() for item in report["not_evaluated_without_beatmap"]))

    def test_empty_frames_rejected(self):
        with self.assertRaises(ValueError):
            coach({"replay_id": "empty", "frames": []})


if __name__ == "__main__":
    unittest.main()
