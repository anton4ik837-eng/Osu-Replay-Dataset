import unittest

from tools.gemini_video_coach import parse_json_text, validate_knowledge, youtube_video_id


class GeminiVideoCoachTests(unittest.TestCase):
    def test_youtube_watch_url(self):
        self.assertEqual(youtube_video_id("https://www.youtube.com/watch?v=abcdefghijk"), "abcdefghijk")

    def test_youtu_be_url(self):
        self.assertEqual(youtube_video_id("https://youtu.be/abcdefghijk?t=12"), "abcdefghijk")

    def test_rejects_non_youtube_url(self):
        with self.assertRaises(ValueError):
            youtube_video_id("https://example.com/video/abcdefghijk")

    def test_parses_fenced_json(self):
        self.assertEqual(parse_json_text('```json\n{"knowledge_items": []}\n```'), {"knowledge_items": []})

    def test_accepts_empty_knowledge_list(self):
        self.assertEqual(validate_knowledge({"knowledge_items": []})["knowledge_items"], [])

    def test_validates_and_normalizes_item(self):
        value = validate_knowledge({"knowledge_items": [{
            "timestamp": "01:25", "skill": "bursts", "concept": "Start timing",
            "coach_claim": "Wait for the first note", "evidence_type": "spoken",
            "confidence": "high"
        }]})
        self.assertEqual(value["knowledge_items"][0]["skill"], "bursts")


if __name__ == "__main__":
    unittest.main()
