import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_diagnostic_model as dm


class DiagnosticModelTests(unittest.TestCase):
    def test_feature_vector_uses_map_and_replay_context(self):
        objects = [
            {"time": i * 500, "x": 60 + i * 35, "y": 80 + i * 20,
             "type": "circle", "end_time": i * 500}
            for i in range(10)
        ]
        frames = []
        for i in range(10):
            frames.append({
                "time": i * 500, "interval": 16,
                "x": 60 + i * 35, "y": 80 + i * 20,
                "buttons": {"left1": i % 2 == 0, "right1": i % 2 == 1,
                            "left2": False, "right2": False, "smoke": False},
            })
        event = {"replay_id": "std_000001", "mode": "standard", "frames": frames}
        beatmap = {"mode": "standard", "bpm_base": 120, "circle_size": 4,
                   "overall_difficulty": 7, "approach_rate": 9, "keys": None}
        result = dm.feature_vector(event, beatmap, objects, 0, 8000)
        self.assertIsNotNone(result)
        vector, radius, local = result
        self.assertEqual(len(vector), len(dm.FEATURES))
        self.assertTrue(np.isfinite(vector).all())
        self.assertGreater(radius, 0)
        self.assertEqual(len(local), 10)

    def test_mania_features_do_not_use_cursor_aim(self):
        objects = [
            {"time": i * 300, "column": i % 4, "type": "circle",
             "end_time": i * 300}
            for i in range(12)
        ]
        frames = []
        for i in range(12):
            frames.append({"time": i * 300, "interval": 16,
                           "x": float(1 << (i % 4)), "y": None, "buttons": None})
        event = {"replay_id": "mania_000001", "mode": "mania", "frames": frames}
        beatmap = {"mode": "mania", "bpm_base": 180, "circle_size": 0,
                   "overall_difficulty": 8, "approach_rate": 9, "keys": 4}
        result = dm.feature_vector(event, beatmap, objects, 0, 8000)
        self.assertIsNotNone(result)
        vector, _, _ = result
        self.assertEqual(vector[0:2], [0.0, 1.0])
        self.assertEqual(vector[17], 0.0)
        self.assertEqual(vector[18], 0.0)

    def test_segment_assessment_reports_measured_strengths_and_weaknesses(self):
        result = dm.assess_segment({
            "timing_abs_median_ms": 12.0,
            "timing_offset_std_ms": 42.0,
            "miss_rate": 0.04,
            "aim_error_radius_ratio": 0.12,
        }, "standard")
        self.assertIn("Точный тайминг", result["strengths"])
        self.assertIn("Нестабильный тайминг", result["weaknesses"])
        self.assertIn("Повышенное число пропусков", result["weaknesses"])
        self.assertIn("Точное позиционирование", result["strengths"])

    def test_mania_assessment_excludes_standard_aim(self):
        result = dm.assess_segment({
            "timing_abs_median_ms": 25.0,
            "aim_error_radius_ratio": 2.0,
            "hold_release_abs_median_ms": 20.0,
        }, "mania")
        self.assertNotIn("Точное позиционирование", result["strengths"])
        self.assertIn("Хороший контроль отпускания hold", result["strengths"])
        self.assertEqual(result["mixed_or_inconclusive"], ["timing_abs_median_ms"])


    def test_missing_player_ids_fall_back_to_replay_disjoint_splits(self):
        samples = []
        groups = {}
        for index in range(12):
            replay_id = f"std_{index:06d}"
            groups[replay_id] = {"ids": [replay_id], "modes": {"standard": 1, "mania": 0}}
            samples.append({"replay_id": replay_id, "group": replay_id, "mode": "standard"})
        splits, player_disjoint = dm.split_groups(samples, groups, seed=7)
        self.assertFalse(player_disjoint)
        owner = {sample["replay_id"]: split for split, rows in splits.items() for sample in rows}
        self.assertEqual(set(owner), set(groups))
        self.assertEqual(len(owner), len(set(owner)))

    def test_five_known_players_remain_player_disjoint(self):
        samples = []
        groups = {}
        for index in range(5):
            replay_id = f"std_{index:06d}"
            group = f"player_hash_{index:03d}"
            groups[group] = {"ids": [replay_id], "modes": {"standard": 1, "mania": 0}}
            samples.append({
                "replay_id": replay_id, "group": group, "mode": "standard",
                "targets": {"timing_abs_median_ms": float(index)}
            })
        prepared, prepared_groups, player_grouping = dm.ensure_independent_split_groups(samples, groups)
        self.assertTrue(player_grouping)
        self.assertEqual(set(prepared_groups), set(groups))
        splits, player_disjoint = dm.split_groups(prepared, prepared_groups, seed=19)
        self.assertTrue(player_disjoint)
        owners = {
            sample["group"]: split
            for split, rows in splits.items()
            for sample in rows
        }
        self.assertEqual(set(owners), set(groups))
        self.assertEqual(set(owners.values()), {"train", "validation", "test"})

    def test_mixed_player_metadata_keeps_known_players_together(self):
        samples = []
        groups = {
            "player-hash-a": {"ids": ["std_000001", "std_000002"], "modes": {"standard": 2, "mania": 0}},
            "std_000003": {"ids": ["std_000003"], "modes": {"standard": 1, "mania": 0}},
            "std_000004": {"ids": ["std_000004"], "modes": {"standard": 1, "mania": 0}},
            "std_000005": {"ids": ["std_000005"], "modes": {"standard": 1, "mania": 0}},
            "std_000006": {"ids": ["std_000006"], "modes": {"standard": 1, "mania": 0}},
        }
        for group, data in groups.items():
            for replay_id in data["ids"]:
                samples.append({"replay_id": replay_id, "group": group, "mode": "standard"})
        splits, player_disjoint = dm.split_groups(samples, groups, seed=11)
        self.assertFalse(player_disjoint)
        owners = {
            sample["replay_id"]: split
            for split, rows in splits.items()
            for sample in rows
        }
        self.assertEqual(owners["std_000001"], owners["std_000002"])

    def test_inference_uses_only_baseline_winning_heads(self):
        legacy = {"target_names": list(dm.TARGETS), "baseline_wins": ["hold_release_abs_median_ms"]}
        self.assertEqual(dm.active_target_names(legacy), ["hold_release_abs_median_ms"])
        current = {"target_names": list(dm.TARGETS), "baseline_wins": ["miss_rate"],
                   "active_target_names": ["timing_abs_median_ms"]}
        self.assertEqual(dm.active_target_names(current), ["timing_abs_median_ms"])

    def test_targets_are_objective_and_mode_aware(self):
        rows = [
            {"miss": False, "offset_ms": -20, "aim_error_px": 10,
             "type": "hold", "release_offset_ms": 30, "release_miss": False},
            {"miss": False, "offset_ms": 10, "aim_error_px": 20,
             "type": "hold", "release_offset_ms": -50, "release_miss": True},
            {"miss": True, "offset_ms": None, "aim_error_px": None,
             "type": "circle"},
        ]
        targets = dm.target_vector(rows, 20)
        self.assertAlmostEqual(targets["timing_abs_median_ms"], 15)
        self.assertAlmostEqual(targets["timing_bias_ms"], -5)
        self.assertAlmostEqual(targets["miss_rate"], 1/3)
        self.assertAlmostEqual(targets["aim_error_radius_ratio"], .75)
        self.assertAlmostEqual(targets["hold_release_abs_median_ms"], 40)
        self.assertAlmostEqual(targets["hold_release_miss_rate"], .5)


    def test_player_split_balances_independent_groups(self):
        samples = []
        groups = {}
        for index in range(20):
            replay_id = f"replay_{index:03d}"
            group = f"player_hash_{index:03d}"
            groups[group] = {"ids": [replay_id], "modes": {"standard": 1, "mania": 0}}
            samples.append({
                "replay_id": replay_id, "group": group, "mode": "standard",
                "targets": {"timing_abs_median_ms": float(index)}
            })
        splits, player_disjoint = dm.split_groups(samples, groups, seed=42)
        self.assertTrue(player_disjoint)
        split_groups = {
            name: {sample["group"] for sample in rows}
            for name, rows in splits.items()
        }
        self.assertGreaterEqual(len(split_groups["validation"]), 3)
        self.assertGreaterEqual(len(split_groups["test"]), 3)
        self.assertGreaterEqual(len(split_groups["train"]), 10)
        self.assertEqual(sum(map(len, split_groups.values())), len(groups))
        self.assertFalse(split_groups["train"] & split_groups["validation"])
        self.assertFalse(split_groups["train"] & split_groups["test"])
        self.assertFalse(split_groups["validation"] & split_groups["test"])

    def test_large_player_groups_cannot_starve_validation_or_test(self):
        samples = []
        groups = {}
        for index in range(23):
            replay_id = f"replay_{index:03d}"
            group = f"player_hash_{index:03d}"
            groups[group] = {"ids": [replay_id], "modes": {"standard": 1, "mania": 0}}
            segment_count = 100 if index < 2 else 1
            for segment in range(segment_count):
                samples.append({
                    "replay_id": replay_id, "group": group, "mode": "standard",
                    "targets": {"timing_abs_median_ms": float(index + segment)}
                })
        splits, player_disjoint = dm.split_groups(samples, groups, seed=42)
        self.assertTrue(player_disjoint)
        counts = {
            name: len({sample["group"] for sample in rows})
            for name, rows in splits.items()
        }
        self.assertGreaterEqual(counts["train"], 3)
        self.assertGreaterEqual(counts["validation"], 3)
        self.assertGreaterEqual(counts["test"], 3)
        self.assertEqual(sum(counts.values()), len(groups))

    def test_target_balanced_loss_gives_sparse_heads_equal_weight(self):
        prediction = np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        targets = np.zeros_like(prediction)
        mask = np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        # First head has four labels with MSE 1; second has one label with MSE 1.
        # Both heads must contribute equally rather than the first receiving 4x weight.
        self.assertAlmostEqual(dm.target_balanced_mse(prediction, targets, mask), 1.0)

    def test_target_balanced_loss_ignores_unlabelled_heads(self):
        prediction = np.array([[0.5, 100.0], [0.5, 100.0]])
        targets = np.zeros_like(prediction)
        mask = np.array([[1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(dm.target_balanced_mse(prediction, targets, mask), 0.25)

    def test_optimizer_learns_synthetic_regression(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(240, 6))
        xv = rng.normal(size=(80, 6))
        y = (0.5 + 0.2 * np.tanh(x[:, 0] - 0.5 * x[:, 1]))[:, None]
        yv = (0.5 + 0.2 * np.tanh(xv[:, 0] - 0.5 * xv[:, 1]))[:, None]
        mask = np.ones_like(y)
        maskv = np.ones_like(yv)
        initial = {
            "w1": rng.normal(0, 0.08, size=(6, 16)),
            "b1": np.zeros(16),
            "w2": rng.normal(0, 0.08, size=(16, 1)),
            "b2": np.zeros(1),
        }
        _, before = dm.forward(xv, initial)
        initial_loss = float(np.mean((before - yv) ** 2))
        params, best_epoch, best_loss, history = dm.train(
            x, y, mask, xv, yv, maskv, epochs=240, seed=11,
            hidden=16, initial_params=initial, patience=60
        )
        self.assertGreater(best_epoch, 0)
        self.assertLess(best_loss, initial_loss)
        self.assertTrue(np.isfinite(best_loss))
        self.assertGreater(len(history), 0)

    def test_64_unit_expansion_preserves_32_unit_checkpoint_predictions(self):
        rng = np.random.default_rng(19)
        old_mean = rng.normal(size=len(dm.FEATURES))
        old_scale = rng.uniform(0.5, 2.0, size=len(dm.FEATURES))
        new_mean = rng.normal(size=len(dm.FEATURES))
        new_scale = rng.uniform(0.5, 2.0, size=len(dm.FEATURES))
        targets = list(dm.TARGETS[:2])
        old = {
            "feature_names": list(dm.FEATURES),
            "target_names": targets,
            "normalization": {"feature_mean": old_mean.tolist(), "feature_scale": old_scale.tolist()},
            "weights": {
                "w1": rng.normal(size=(len(dm.FEATURES), 32)).tolist(),
                "b1": rng.normal(size=32).tolist(),
                "w2": rng.normal(size=(32, len(targets))).tolist(),
                "b2": rng.normal(size=len(targets)).tolist(),
            },
        }
        expanded, warm = dm.warm_start_parameters(old, new_mean, new_scale, targets, seed=5, hidden=64)
        self.assertTrue(warm)
        raw = rng.normal(size=(12, len(dm.FEATURES)))
        old_params = {k: np.asarray(v) for k, v in old["weights"].items()}
        old_prediction = dm.forward((raw - old_mean) / old_scale, old_params)[1]
        new_prediction = dm.forward((raw - new_mean) / new_scale, expanded)[1]
        np.testing.assert_allclose(new_prediction, old_prediction, rtol=1e-10, atol=1e-10)
        self.assertEqual(expanded["w1"].shape, (len(dm.FEATURES), 64))
        self.assertTrue(np.all(expanded["w2"][32:] == 0.0))

    def test_expanded_checkpoint_cannot_be_silently_shrunk(self):
        rng = np.random.default_rng(23)
        previous = {
            "feature_names": list(dm.FEATURES),
            "target_names": list(dm.TARGETS[:2]),
            "normalization": {
                "feature_mean": np.zeros(len(dm.FEATURES)).tolist(),
                "feature_scale": np.ones(len(dm.FEATURES)).tolist(),
            },
            "weights": {
                "w1": rng.normal(size=(len(dm.FEATURES), 64)).tolist(),
                "b1": np.zeros(64).tolist(),
                "w2": rng.normal(size=(64, 2)).tolist(),
                "b2": np.zeros(2).tolist(),
            },
        }
        with self.assertRaisesRegex(ValueError, "Cannot shrink"):
            dm.warm_start_parameters(previous, np.zeros(len(dm.FEATURES)),
                                     np.ones(len(dm.FEATURES)), list(dm.TARGETS[:2]),
                                     seed=1, hidden=32)

    def test_stream_and_burst_targets_are_separated_by_map_onsets(self):
        rows = [
            {"time": 100, "miss": False, "offset_ms": -20},
            {"time": 200, "miss": False, "offset_ms": -10},
            {"time": 300, "miss": False, "offset_ms": 0},
            {"time": 400, "miss": False, "offset_ms": 10},
            {"time": 1000, "miss": False, "offset_ms": 5},
            {"time": 1100, "miss": False, "offset_ms": 15},
            {"time": 1200, "miss": False, "offset_ms": 25},
        ]
        targets = dm.target_vector(rows, 30)
        self.assertAlmostEqual(targets["stream_timing_abs_median_ms"], 10.0)
        self.assertAlmostEqual(targets["stream_timing_bias_ms"], -5.0)
        self.assertAlmostEqual(targets["burst_timing_abs_median_ms"], 15.0)
        self.assertAlmostEqual(targets["burst_timing_bias_ms"], 15.0)
        self.assertIsNotNone(targets["stream_timing_offset_std_ms"])
        self.assertIsNotNone(targets["burst_timing_offset_std_ms"])

    def test_simultaneous_chord_does_not_count_as_a_stream(self):
        rows = [
            {"time": 100, "miss": False, "offset_ms": -5},
            {"time": 100, "miss": False, "offset_ms": 5},
            {"time": 100, "miss": False, "offset_ms": 0},
            {"time": 100, "miss": False, "offset_ms": 10},
            {"time": 1000, "miss": False, "offset_ms": -10},
            {"time": 1100, "miss": False, "offset_ms": 10},
        ]
        targets = dm.target_vector(rows, 30)
        self.assertIsNone(targets["stream_timing_offset_std_ms"])
        self.assertIsNotNone(targets["burst_timing_offset_std_ms"])

    def test_skill_pattern_assessment_uses_measured_segment_evidence(self):
        result = dm.assess_segment({
            "stream_timing_abs_median_ms": 45.0,
            "stream_timing_offset_std_ms": 42.0,
            "burst_timing_abs_median_ms": 12.0,
            "burst_timing_offset_std_ms": 12.0,
        }, "standard")
        self.assertIn("Большая ошибка тайминга на стримах", result["weaknesses"])
        self.assertIn("Нестабильный тайминг на стримах", result["weaknesses"])
        self.assertIn("Точный тайминг на бурстах", result["strengths"])
        self.assertIn("Ровный тайминг на бурстах", result["strengths"])

    def test_skill_targets_require_more_held_out_labels(self):
        self.assertEqual(dm.target_minimums("stream_timing_offset_std_ms"), (40, 10, 20))
        self.assertEqual(dm.target_minimums("burst_timing_bias_ms"), (40, 10, 20))

    def test_patience_zero_runs_all_epochs_with_cosine_learning_rate_decay(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(64, len(dm.FEATURES)))
        xv = rng.normal(size=(24, len(dm.FEATURES)))
        y = (0.5 + 0.15 * np.tanh(x[:, :1])) 
        yv = (0.5 + 0.15 * np.tanh(xv[:, :1]))
        mask = np.ones_like(y)
        maskv = np.ones_like(yv)
        initial = {
            "w1": rng.normal(0, 0.05, size=(len(dm.FEATURES), 16)),
            "b1": np.zeros(16),
            "w2": rng.normal(0, 0.05, size=(16, 1)),
            "b2": np.zeros(1),
        }
        _, _, _, history = dm.train(
            x, y, mask, xv, yv, maskv, epochs=12, seed=13,
            hidden=16, initial_params=initial, patience=0, learning_rate=0.001
        )
        self.assertEqual(len(history), 12)
        self.assertAlmostEqual(history[0]["learning_rate"], 0.001)
        self.assertAlmostEqual(history[-1]["learning_rate"], 0.0001, places=8)

if __name__ == "__main__":
    unittest.main()
