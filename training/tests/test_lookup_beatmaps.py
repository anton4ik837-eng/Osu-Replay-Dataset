import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from lookup_beatmaps import collect_checksums


class LookupBeatmapsTests(unittest.TestCase):
    def test_collects_unique_valid_md5_values(self):
        index = {"entries": [
            {"beatmap_md5": "a" * 32},
            {"beatmap_md5": "a" * 32},
            {"beatmap_md5": "b" * 32},
            {"beatmap_md5": None},
            {"beatmap_md5": "not-a-hash"},
        ]}
        self.assertEqual(collect_checksums(index), ["a" * 32, "b" * 32])


if __name__ == "__main__":
    unittest.main()
