import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "approve_coach_video_item.py"
SPEC = importlib.util.spec_from_file_location("approve_coach_video_item", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ApproveCoachVideoItemTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "labels" / "coach_video_proposals").mkdir(parents=True)
        (self.root / "processed" / "events").mkdir(parents=True)
        proposal = {
            "status": "pending_review",
            "source": {"video_id": "abcdefghijk", "url": "https://youtu.be/abcdefghijk", "usage_permission": True},
            "knowledge_items": [{
                "timestamp": "05:18",
                "skill": "streams",
                "concept": "Stream entry",
                "coach_claim": "The first tap is early but later spacing is stable.",
                "rationale": "The entry transition is mistimed.",
                "practical_application": "Practice entering the same stream at a fixed rate."
            }]
        }
        (self.root / "labels" / "coach_video_proposals" / "abcdefghijk.json").write_text(
            json.dumps(proposal), encoding="utf-8"
        )
        event = {
            "replay_id": "std_000001",
            "mode": "standard",
            "frames": [{"time": float(i * 100)} for i in range(10)]
        }
        (self.root / "processed" / "events" / "std_000001.json").write_text(
            json.dumps(event), encoding="utf-8"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def approve(self, **overrides):
        args = {
            "root": self.root, "video_id": "abcdefghijk", "item_index": 0,
            "replay_id": "std_000001", "start_ms": 100, "end_ms": 700,
            "quality": "weak", "skill_override": None,
            "usage_permission_confirmed": True,
        }
        args.update(overrides)
        return MODULE.approve_item(**args)

    def test_approval_creates_replay_linked_label_and_updates_proposal(self):
        row = self.approve()
        self.assertEqual(row["skill"], "stream_stability")
        self.assertEqual(row["quality"], "weak")
        self.assertEqual(row["source"]["timestamp_seconds"], 318.0)
        lines = (self.root / "labels" / "coach_video_segments.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["replay_id"], "std_000001")
        proposal = json.loads((self.root / "labels" / "coach_video_proposals" / "abcdefghijk.json").read_text())
        self.assertEqual(proposal["status"], "approved")
        self.assertEqual(proposal["knowledge_items"][0]["review"]["quality"], "weak")

    def test_requires_explicit_creator_permission(self):
        with self.assertRaisesRegex(ValueError, "permission"):
            self.approve(usage_permission_confirmed=False)

    def test_requires_permission_recorded_in_proposal(self):
        path = self.root / "labels" / "coach_video_proposals" / "abcdefghijk.json"
        proposal = json.loads(path.read_text())
        proposal["source"].pop("usage_permission")
        path.write_text(json.dumps(proposal))
        with self.assertRaisesRegex(ValueError, "recorded creator permission"):
            self.approve()

    def test_rejects_segment_without_enough_replay_frames(self):
        with self.assertRaisesRegex(ValueError, "fewer than 3 frames"):
            self.approve(start_ms=2000, end_ms=3000)

    def test_prevents_duplicate_annotation(self):
        self.approve()
        with self.assertRaisesRegex(ValueError, "already exists|not awaiting review"):
            self.approve()


if __name__ == "__main__":
    unittest.main()
