import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coach_replay import coach, extract_onsets, interval_stats, select_video_knowledge, load_video_knowledge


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

    def test_video_knowledge_is_attached_only_when_matching_weakness_exists(self):
        knowledge = [{
            "schema_version": 1, "skill": "stream_stability",
            "concept": "Stream entry",
            "coach_claim": "Separate stream entry from within-stream timing.",
            "rationale": "The first note can be mistimed while later spacing stays stable.",
            "practical_application": "Compare the first note with the following intervals.",
            "confidence": "high",
            "source": {"video_id": "abcdefghijk", "url": "https://youtu.be/abcdefghijk",
                       "timestamp_seconds": 318, "usage_permission": True},
        }]
        self.assertEqual(select_video_knowledge(knowledge, []), [])
        selected = select_video_knowledge(
            knowledge, [{"area": "Стабильность стрима", "evidence": "SD offset 60 ms"}]
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["skill"], "stream_stability")
        self.assertIn("Стабильность стрима", selected[0]["triggered_by"])

    def test_video_knowledge_loader_ignores_unpermissioned_items(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "coach_video_knowledge.jsonl"
            allowed = {"schema_version": 1, "skill": "stream_stability",
                       "concept": "A", "coach_claim": "Claim",
                       "source": {"video_id": "abcdefghijk", "usage_permission": True}}
            denied = {"schema_version": 1, "skill": "stream_stability",
                      "concept": "B", "coach_claim": "Claim",
                      "source": {"video_id": "lmnopqrstuv", "usage_permission": False}}
            path.write_text(json.dumps(allowed) + "\\n" + json.dumps(denied) + "\\n")
            self.assertEqual(len(load_video_knowledge(path)), 1)

    def test_empty_frames_rejected(self):
        with self.assertRaises(ValueError):
            coach({"replay_id": "empty", "frames": []})


if __name__ == "__main__":
    unittest.main()
