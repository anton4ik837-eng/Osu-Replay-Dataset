"""Verify that every common player error maps to a deep, non-tautological mechanism."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from coach_engine import align_timing_direction, enrich_root_cause, polish_b1_text  # noqa: E402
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
        enriched = enrich_root_cause(align_timing_direction(sample, "я рано начинаю стримы", evidence), evidence,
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


    def test_question_direction_cannot_override_conflicting_replay_bias(self) -> None:
        from coach_engine import align_timing_direction

        evidence = {
            "meta": {"playmode": "standard", "density": 5.2},
            "summary": {"accuracy": 0.88, "count_miss": 2, "ur": 210},
            "tapping": {"mean_offset_ms": 32.0, "std_dev_ms": 28.0, "bias": "late"},
            "aim": {"avg_snap_error_px": 10.0, "overshoot_ratio": 0.01, "undershoot_ratio": 0.04},
            "mania": None,
            "critical_incidents": [],
        }
        question = "почему я рано жму стримы?"
        answer = (
            "**Про стримы:** нажатия уходят раньше ноты.\n\n"
            "**Почему так происходит:** пальцы забегают вперёд.\n\n"
            "**Что делать:**\n- **D-STD-TAP-01**: короткие серии.\n\n"
            "Потренируй это пару подходов и сравни промахи на той же карте."
        )
        aligned = align_timing_direction(answer, question, evidence)
        cause = select_root_cause(evidence, question)
        self.assertIn("поздний тайминг", aligned.lower())
        self.assertNotIn("нажатия уходят раньше ноты", aligned.lower())
        self.assertEqual(cause["id"], "late_stream_finger_lock")

    def test_balanced_timing_does_not_invent_directional_cause(self) -> None:
        from coach_engine import align_timing_direction

        evidence = {
            "meta": {"playmode": "standard"},
            "tapping": {"mean_offset_ms": 2.0, "bias": "balanced"},
        }
        aligned = align_timing_direction(
            "**Про стримы:** ты рано жмёшь.\n\n**Почему так происходит:** пальцы забегают вперёд.",
            "почему я рано жму стримы?",
            evidence,
        )
        cause = select_root_cause(evidence, "почему я рано жму стримы?")
        self.assertIn("не показывают устойчивого смещения", aligned.lower())
        self.assertTrue(cause is None or cause.get("direction") not in {"early", "late"})

        unknown = align_timing_direction(
            "**Про стримы:** нажатия уходят раньше ноты.",
            "почему я рано жму стримы?",
            {"meta": {"playmode": "standard"}, "tapping": {}},
        )
        self.assertIn("метрик для его проверки нет", unknown.lower())
        self.assertNotIn("нажатия уходят раньше ноты", unknown.lower())

    def test_b1_polish_normalizes_heading_and_metric_names(self) -> None:
        evidence = {
            "meta": {"playmode": "standard"},
            "tapping": {"mean_offset_ms": 69.094, "bias": "late"},
        }
        source = "**Про early/late**: mean_offset_ms 69.094, bias late."
        aligned = align_timing_direction(source, "как перестать рано жать стримы?", evidence)
        polished = polish_b1_text(aligned, evidence, "как перестать рано жать стримы?")
        self.assertIn("**Про стримы:**", polished)
        self.assertNotIn("mean_offset_ms", polished)
        self.assertNotIn("bias late", polished)
        self.assertIn("69.094", polished)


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
