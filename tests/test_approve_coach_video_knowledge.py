import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "approve_coach_video_knowledge.py"
SPEC = importlib.util.spec_from_file_location("approve_coach_video_knowledge", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ApproveCoachVideoKnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        folder = self.root / "labels" / "coach_video_proposals"
        folder.mkdir(parents=True)
        proposal = {
            "source": {"video_id": "abcdefghijk", "url": "https://youtu.be/abcdefghijk",
                       "usage_permission": True},
            "knowledge_items": [{
                "timestamp": "05:18", "skill": "streams", "concept": "Stream entry",
                "coach_claim": "The first tap is early while later spacing is stable.",
                "rationale": "Entry error differs from drift.",
                "practical_application": "Compare the entry note with later intervals.",
                "confidence": "high", "evidence_type": "spoken"
            }]
        }
        (folder / "abcdefghijk.json").write_text(json.dumps(proposal), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_approved_knowledge_is_written_with_provenance(self):
        row = MODULE.approve_knowledge(self.root, "abcdefghijk", 0, True)
        self.assertEqual(row["skill"], "stream_stability")
        self.assertEqual(row["source"]["timestamp_seconds"], 318)
        stored = (self.root / "training" / "coach_video_knowledge.jsonl").read_text().splitlines()
        self.assertEqual(len(stored), 1)
        self.assertTrue(json.loads(stored[0])["source"]["usage_permission"])

    def test_permission_is_required(self):
        with self.assertRaisesRegex(ValueError, "permission"):
            MODULE.approve_knowledge(self.root, "abcdefghijk", 0, False)

    def test_duplicate_video_point_is_rejected(self):
        MODULE.approve_knowledge(self.root, "abcdefghijk", 0, True)
        with self.assertRaisesRegex(ValueError, "already approved|already in"):
            MODULE.approve_knowledge(self.root, "abcdefghijk", 0, True)


if __name__ == "__main__":
    unittest.main()
