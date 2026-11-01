import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import replay_collector as collector


class ReplayCollectorTests(unittest.TestCase):
    def test_consent_registry_filters_non_opted_in_and_invalid_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "consent.json"
            path.write_text(json.dumps({"players": [
                {"user_id": 10, "consent": True, "consent_date": "2026-10-01",
                 "consent_scope": "replay_download_private_storage_and_ml_training", "modes": ["osu", "mania", "taiko"]},
                {"user_id": 11, "consent": False, "consent_date": "2026-10-01",
                 "consent_scope": "replay_download_private_storage_and_ml_training"},
                {"user_id": 0, "consent": True, "consent_date": "2026-10-01",
                 "consent_scope": "replay_download_private_storage_and_ml_training"},
            ]}))
            rows = collector.load_consent(path)
            self.assertEqual(rows, [{"user_id": 10, "modes": ["osu", "mania"]}])

    def test_replay_ids_are_sequential_and_mode_specific(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "std_000003.osr").write_bytes(b"x")
            (folder / "std_000001.osr").write_bytes(b"x")
            (folder / "mania_000099.osr").write_bytes(b"x")
            self.assertEqual(collector.next_id(folder, "std_"), 4)
            self.assertEqual(collector.next_id(folder, "mania_"), 100)

    def test_mode_mapping_is_explicit(self):
        self.assertEqual(collector.MODES["osu"], ("standard", "std_", 0))
        self.assertEqual(collector.MODES["mania"], ("mania", "mania_", 3))

    def test_safe_download_uses_generic_endpoint_for_lazer_score(self):
        from unittest.mock import patch
        with patch.object(collector, "request", return_value=b"replay") as mocked:
            payload = collector.safe_download("123456", "mania", "token")
        self.assertEqual(payload, b"replay")
        mocked.assert_called_once_with(
            "https://osu.ppy.sh/api/v2/scores/123456/download",
            token="token", binary=True,
        )

    def test_safe_download_uses_legacy_id_with_ruleset_for_stable_score(self):
        from unittest.mock import patch
        with patch.object(collector, "request", return_value=b"replay") as mocked:
            payload = collector.safe_download("9001", "mania", "token", legacy_score_id="8001")
        self.assertEqual(payload, b"replay")
        mocked.assert_called_once_with(
            "https://osu.ppy.sh/api/v2/scores/mania/8001/download",
            token="token", binary=True,
        )


if __name__ == "__main__":
    unittest.main()
