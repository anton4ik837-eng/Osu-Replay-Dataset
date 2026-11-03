import unittest

from tools.gemini_video_coach import (
    build_segment_inputs,
    choose_fps,
    parse_json_text,
    validate_knowledge,
    validate_segments,
    youtube_video_id,
)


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

    def test_timeline_segments_are_sorted_and_typed(self):
        segments = validate_segments({"segments": [
            {"type": "gameplay", "start_seconds": 5, "end_seconds": 22, "summary": "Student plays"},
            {"type": "coach_feedback", "start_seconds": 23, "end_seconds": 35,
             "summary": "Coach explains miss", "related_gameplay_segment": "seg_01"},
        ]})
        self.assertEqual(segments[1]["related_gameplay_segment"], "seg_01")
        self.assertEqual(segments[0]["segment_id"], "seg_01")

    def test_rejects_invalid_segment_range(self):
        with self.assertRaises(ValueError):
            validate_segments({"segments": [
                {"type": "gameplay", "start_seconds": 10, "end_seconds": 8}
            ]})

    def test_explanation_uses_low_fps_and_gameplay_uses_detail_fps(self):
        self.assertEqual(choose_fps({
            "type": "explanation", "start_seconds": 0, "end_seconds": 30
        }), 1)
        self.assertEqual(choose_fps({
            "type": "gameplay", "start_seconds": 0, "end_seconds": 30
        }), 15)

    def test_short_high_value_segment_can_use_30fps(self):
        self.assertEqual(choose_fps({
            "type": "coach_feedback", "start_seconds": 0, "end_seconds": 8
        }), 30)

    def test_builds_clipped_static_video_inputs(self):
        segments = validate_segments({"segments": [
            {"type": "gameplay", "start_seconds": 10, "end_seconds": 20, "summary": "Play"},
            {"type": "explanation", "start_seconds": 25, "end_seconds": 40, "summary": "Talk"},
        ]})
        parts, sampling = build_segment_inputs("https://youtu.be/abcdefghijk", segments)
        self.assertEqual(parts[0]["processing"]["type"], "static")
        self.assertEqual(parts[0]["processing"]["start_offset"], "10.0s")
        self.assertEqual(parts[0]["processing"]["end_offset"], "20.0s")
        self.assertEqual(parts[0]["processing"]["fps"], 30)
        self.assertEqual(parts[1]["processing"]["fps"], 1)
        self.assertEqual(sampling[0]["segment_id"], "seg_01")

    def test_rejects_long_segment_instead_of_silently_dropping_its_tail(self):
        with self.assertRaises(ValueError):
            validate_segments({"segments": [
                {"type": "gameplay", "start_seconds": 0, "end_seconds": 100, "summary": "Long play"}
            ]})

    def test_rejects_overlapping_segments(self):
        with self.assertRaises(ValueError):
            validate_segments({"segments": [
                {"type": "gameplay", "start_seconds": 0, "end_seconds": 20},
                {"type": "coach_feedback", "start_seconds": 19, "end_seconds": 30},
            ]})


if __name__ == "__main__":
    unittest.main()
