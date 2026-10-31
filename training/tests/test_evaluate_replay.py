import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_replay import evaluate, get_accuracy


class ReplayEvaluationTests(unittest.TestCase):
    def test_standard_accuracy_uses_standard_judgements(self):
        event = {"mode": "standard"}
        result = {"counts": {
            "count_300": 8, "count_100": 1, "count_50": 1,
            "count_geki": 0, "count_katu": 0, "count_miss": 0,
        }}
        self.assertAlmostEqual(get_accuracy(event, result), 0.85)

    def test_mania_accuracy_uses_all_six_judgement_tiers(self):
        event = {"mode": "mania"}
        result = {"counts": {
            "count_300": 3, "count_100": 1, "count_50": 0,
            "count_geki": 5, "count_katu": 1, "count_miss": 0,
        }}
        self.assertAlmostEqual(get_accuracy(event, result), 0.875)

    def test_evaluation_reports_real_result_and_input_onsets(self):
        event = {
            "replay_id": "std_test",
            "mode": "standard",
            "score_result": {
                "accuracy": 0.99, "rank": "S", "passed": True,
                "total_score": 123456, "total_hits": 100,
                "max_combo": 80, "perfect_combo": False, "mods": "HD",
                "counts": {"count_300": 99, "count_100": 1, "count_50": 0,
                           "count_geki": 0, "count_katu": 0, "count_miss": 0},
            },
            "frames": [
                {"time": 0, "buttons": {"left1": False}},
                {"time": 10, "buttons": {"left1": True}},
                {"time": 20, "buttons": {"left1": False}},
                {"time": 30, "buttons": {"right1": True}},
            ],
        }
        report = evaluate(event)
        self.assertEqual(report["recorded_result"]["rank"], "S")
        self.assertEqual(report["recorded_result"]["accuracy_percent"], 99.0)
        self.assertEqual(report["input_behaviour"]["press_onsets"], 2)


if __name__ == "__main__":
    unittest.main()
