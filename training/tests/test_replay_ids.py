import unittest

from training.replay_ids import is_valid_replay_id


class ReplayIdValidationTests(unittest.TestCase):
    def test_accepts_all_extractor_supported_standard_names(self):
        for replay_id in (
            "std_000001",
            "std_" + "a" * 32,
            "std_000001_" + "b" * 12,
        ):
            with self.subTest(replay_id=replay_id):
                self.assertTrue(is_valid_replay_id(replay_id, "standard"))

    def test_accepts_all_extractor_supported_mania_names(self):
        for replay_id in (
            "mania_000001",
            "mania_" + "c" * 32,
            "mania_000001_" + "d" * 12,
        ):
            with self.subTest(replay_id=replay_id):
                self.assertTrue(is_valid_replay_id(replay_id, "mania"))

    def test_rejects_malformed_or_wrong_mode_names(self):
        for replay_id, mode in (
            ("std_not-a-valid-id", "standard"),
            ("std_12345", "standard"),
            ("std_" + "g" * 32, "standard"),
            ("mania_000001", "standard"),
            ("std_000001", "mania"),
            ("replay_000001", "standard"),
        ):
            with self.subTest(replay_id=replay_id, mode=mode):
                self.assertFalse(is_valid_replay_id(replay_id, mode))


if __name__ == "__main__":
    unittest.main()
