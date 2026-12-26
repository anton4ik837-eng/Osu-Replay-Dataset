"""Regression tests: production coach paths return only B1 or an explicit error."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BOT_ROOT = Path(r"F:\osu-verify-bot")
TEMP_ROOT = BOT_ROOT / ".tmp"
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BOT_ROOT))

import coach_engine  # noqa: E402
import live_learning  # noqa: E402
import local_coach_server as server  # noqa: E402


EVIDENCE = {
    "meta": {"playmode": "standard"},
    "summary": {},
    "tapping": {"bias": "late"},
    "aim": {},
    "mania": None,
    "critical_incidents": [],
}


class B1OnlyTests(unittest.TestCase):
    def test_analyze_auto_and_b1_fail_closed_without_b0_text(self) -> None:
        def unavailable(*_args):
            raise RuntimeError("model offline")

        for mode in ("auto", "b1"):
            result = coach_engine.analyze(EVIDENCE, question="Что с таймингом?", engine_mode=mode,
                                          b1_generator=unavailable)
            self.assertFalse(result["ok"])
            self.assertEqual(result["engine"], "b1_unavailable")
            self.assertNotIn("text", result)

    def test_explicit_b0_mode_is_disabled(self) -> None:
        result = coach_engine.analyze(EVIDENCE, engine_mode="b0")
        self.assertFalse(result["ok"])
        self.assertEqual(result["engine"], "b1_unavailable")
        self.assertNotIn("text", result)

    def test_grammar_retry_runs_after_all_free_generation_errors(self) -> None:
        class FakeRunner:
            model_path = Path("fake-model.gguf")

            def __init__(self, **_kwargs):
                self.calls = []

            def is_available(self):
                return True

            def generate(self, *_args, **kwargs):
                self.calls.append(kwargs)
                if len(self.calls) < 4:
                    raise RuntimeError("simulated generator failure")
                return "B1 generated response"

        with patch.object(coach_engine, "LocalGGUFRunner", FakeRunner), \
             patch.object(coach_engine, "DECODE_MODE", "free"), \
             patch.object(coach_engine, "_validate_or_repair", return_value=(True, "valid", "B1 generated response")), \
             patch.dict(os.environ, {"COACH_V2_B1_URL": ""}):
            result = coach_engine.analyze(EVIDENCE, engine_mode="b1")

        self.assertTrue(result["ok"])
        self.assertEqual(result["engine"], "b1_local_gguf")
        self.assertEqual(len(result["attempts"]), 4)
        self.assertEqual(result["attempts"][-1]["engine"], "b1_local_gguf_grammar")

    def test_local_server_busy_and_exception_are_retryable_errors(self) -> None:
        class BusySemaphore:
            def acquire(self, timeout=None):
                return False

            def release(self):
                raise AssertionError("busy semaphore must not be released")

        with patch.object(server, "_prepare_multi_replay_evidence", return_value=(EVIDENCE, [], 0)), \
             patch.object(server, "B1_SEMAPHORE", BusySemaphore()):
            status, body = server._handle_v2({"evidence": EVIDENCE})
        self.assertEqual(status, 429)
        self.assertEqual(body["error_code"], "b1_busy")
        self.assertNotIn("text", body)

        with patch.object(server, "_prepare_multi_replay_evidence", return_value=(EVIDENCE, [], 0)), \
             patch.object(server, "analyze_v2", side_effect=RuntimeError("test failure")):
            status, body = server._handle_v2({"evidence": EVIDENCE})
        self.assertEqual(status, 503)
        self.assertEqual(body["engine"], "b1_unavailable")
        self.assertNotIn("text", body)

    def test_local_server_rejects_non_b1_success_payload(self) -> None:
        with patch.object(server, "_prepare_multi_replay_evidence", return_value=(EVIDENCE, [], 0)), \
             patch.object(server, "analyze_v2", return_value={
                 "ok": True, "engine": "b0", "text": "template answer",
             }):
            status, body = server._handle_v2({"evidence": EVIDENCE})
        self.assertEqual(status, 503)
        self.assertEqual(body["engine"], "b1_unavailable")
        self.assertNotIn("text", body)

    def test_local_server_rejects_explicit_b0_request_before_replay_processing(self) -> None:
        with patch.object(server, "_prepare_multi_replay_evidence",
                          side_effect=AssertionError("B0 request must be rejected before replay processing")):
            status, body = server._handle_v2({"evidence": EVIDENCE, "engine_mode": "b0"})
        self.assertEqual(status, 400)
        self.assertNotIn("text", body)

    def test_local_server_rejects_success_marked_as_fallback(self) -> None:
        with patch.object(server, "_prepare_multi_replay_evidence", return_value=(EVIDENCE, [], 0)), \
             patch.object(server, "analyze_v2", return_value={
                 "ok": True, "engine": "b1_local_gguf", "text": "generated",
                 "fallback_used": True,
             }):
            status, body = server._handle_v2({"evidence": EVIDENCE})
        self.assertEqual(status, 503)
        self.assertNotIn("text", body)

    def test_live_learning_counts_and_exports_only_b1_rows(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmp:
            log_path = Path(tmp) / "live.jsonl"
            out_path = Path(tmp) / "sft.jsonl"
            base = {
                "evidence": EVIDENCE,
                "question": "Что улучшить?",
                "teacher_response": "Ответ модели достаточно длинный для включения в обучающий набор без потери исходного текста.",
            }
            rows = [
                {**base, "engine": "b1_local_gguf"},
                {**base, "engine": "b0"},
                {**base, "engine": "b0_emergency"},
            ]
            log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            self.assertEqual(live_learning.count_examples(log_path), 1)
            self.assertEqual(live_learning.stats(log_path)["engines"], {"b1_local_gguf": 1})
            self.assertEqual(live_learning.build_sft_dataset(input_path=log_path, output_path=out_path), 1)
            exported = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(exported), 1)

            self.assertFalse(live_learning.log_coach_answer(
                evidence=EVIDENCE,
                question="test",
                answer_text=base["teacher_response"],
                engine="b0_emergency",
                path=Path(tmp) / "new.jsonl",
            ))


if __name__ == "__main__":
    unittest.main()
