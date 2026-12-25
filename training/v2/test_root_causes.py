"""Verify that every common player error maps to a deep, non-tautological mechanism."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from coach_engine import align_timing_direction, enrich_root_cause  # noqa: E402
from contract_validator import validate_coach_response  # noqa: E402
from root_causes import load_causes, select_root_cause  # noqa: E402

TAUTOLOGY_MARKERS = ("пальцы забегают вперёд", "пальцы залипают", "нажатие запаздывает")


class RootCauseTests(unittest.TestCase):
    def test_all_causes_have_mechanism_and_action(self) -> None:
        causes = load_causes()
        self.assertGreaterEqual(len(causes), 10)
        ids = [c["id"] for c in causes]
        self.assertEqual(len(ids), len(set(ids)), "unique cause IDs")
        for c in causes:
            self.assertGreater(len(c["mechanism"]), 100, f"{c['id']} has a real mechanism")
            self.assertGreater(len(c["action"]), 45, f"{c['id']} has an action")
            self.assertIn(c["drill_id"], {d["id"] for d in json.loads((HERE / "drill_registry.json").read_text(encoding="utf-8"))["drills"]})
            self.assertFalse(any(m in c["mechanism"].lower() for m in TAUTOLOGY_MARKERS),
                             f"{c['id']} must not restate the symptom")

    def test_early_stream_gets_anticipation_mechanism(self) -> None:
        evidence = {
            "meta": {"playmode": "standard", "density": 5.2},
            "summary": {"accuracy": 0.82, "count_miss": 4, "ur": 280},
            "tapping": {"mean_offset_ms": -36.6, "std_dev_ms": 48.5, "bias": "early",
                        "finger_ratio_k1_k2": 1.0, "stamina_decay_slope": None},
            "aim": {"avg_snap_error_px": 14.0, "cursor_speed_variance": None,
                    "overshoot_ratio": 0.01, "undershoot_ratio": 0.05},
            "mania": None,
            "critical_incidents": [],
        }
        cause = select_root_cause(evidence, "я рано начинаю стримы")
        self.assertIsNotNone(cause)
        self.assertEqual(cause["id"], "early_stream_anticipation")
        sample = ("**Про жимку:** UR 280.\n\n**Почему так происходит:** Нажатие запаздывает — пальцы залипают.\n\n"
                  "**Что делать:**\n- **D-STD-TAP-01**: короткие серии.\n\nПотренируй это пару подходов и сравни промахи.")
        enriched = enrich_root_cause(align_timing_direction(sample, "я рано начинаю стримы"), evidence,
                                     "я рано начинаю стримы",
                                     json.loads((HERE / "drill_registry.json").read_text(encoding="utf-8")))
        self.assertIn("внутреннего счёта", enriched)
        self.assertNotIn("запаздывает", enriched)
        ok, _ = validate_coach_response(enriched, evidence, str(HERE / "drill_registry.json"))
        self.assertTrue(ok, "enriched answer still passes contract validator")

    def test_late_stream_gets_finger_lock_mechanism(self) -> None:
        evidence = {
            "meta": {"playmode": "standard", "density": 5.2},
            "summary": {"accuracy": 0.88, "count_miss": 2, "ur": 210},
            "tapping": {"mean_offset_ms": 32.0, "std_dev_ms": 28.0, "bias": "late",
                        "finger_ratio_k1_k2": 1.0, "stamina_decay_slope": None},
            "aim": {"avg_snap_error_px": 10.0, "cursor_speed_variance": None,
                    "overshoot_ratio": 0.01, "undershoot_ratio": 0.04},
            "mania": None,
            "critical_incidents": [],
        }
        cause = select_root_cause(evidence, "почему я поздно жму стримы?")
        self.assertIsNotNone(cause)
        self.assertEqual(cause["id"], "late_stream_finger_lock")


    def test_live_early_questions_never_explain_late(self) -> None:
        from coach_engine import align_timing_direction

        live = HERE / "live_coach_log.jsonl"
        if not live.is_file():
            return
        checked = 0
        for line in live.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            q = str(row.get("question") or "")
            if "рано" not in q.lower():
                continue
            answer = str(row.get("teacher_response") or "")
            fixed = align_timing_direction(answer, q)
            self.assertNotIn("нажатие запаздывает", fixed.lower(), f"late claim for early question: {q}")
            self.assertNotIn("нажатие уже на месте, а нажатие", fixed.lower())
            checked += 1
        self.assertGreater(checked, 5, "live early questions present")


    def test_new_player_question_causes(self) -> None:
        from root_causes import select_root_cause

        base = {
            "meta": {"playmode": "standard", "bpm": 210, "density": 5.6},
            "summary": {"accuracy": 0.82, "count_miss": 25, "ur": 310},
            "tapping": {"mean_offset_ms": -14.0, "std_dev_ms": 38.0, "bias": "early",
                        "finger_ratio_k1_k2": 1.0, "stamina_decay_slope": None},
            "aim": {"avg_snap_error_px": 32.0, "cursor_speed_variance": None,
                    "overshoot_ratio": 0.2, "undershoot_ratio": 0.1},
            "mania": None,
            "critical_incidents": [],
        }
        c1 = select_root_cause(base, "контроль хайбпм джампы, 1\\3 ритм")
        c2 = select_root_cause(base, "я не умею играть что делать")
        c3 = select_root_cause(base, "изи мод")
        self.assertEqual(c1["id"], "high_bpm_jump_control")
        self.assertEqual(c2["id"], "foundation_rhythm_reading")
        self.assertEqual(c3["id"], "easy_mod_foundation")


if __name__ == "__main__":
    unittest.main()
