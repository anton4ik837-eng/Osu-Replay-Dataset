import unittest

import numpy as np

from training.analyze_replay import FEATURE_NAMES, encode, frame_matrix, metrics


class ReplayAnalyzerTests(unittest.TestCase):
    def test_frame_matrix_and_metrics(self):
        event = {
            "replay_id": "std_test",
            "mode": "standard",
            "frames": [
                {"interval": 16, "x": 100, "y": 100, "buttons": {"left1": True}},
                {"interval": 17, "x": 110, "y": 105, "buttons": {"left1": False}},
                {"interval": 18, "x": 130, "y": 120, "buttons": {"right1": True}},
            ],
        }
        matrix = frame_matrix(event)
        self.assertEqual(matrix.shape, (3, len(FEATURE_NAMES)))
        report = metrics(event, matrix)
        self.assertEqual(report["frame_count"], 3)
        self.assertEqual(report["coordinate_coverage"], 1.0)
        self.assertIsNotNone(report["cursor_speed_p95_norm"])

    def test_encoder_returns_unit_embedding(self):
        rng = np.random.default_rng(7)
        hidden, latent, n = 4, 3, len(FEATURE_NAMES)
        model = {
            "model_type": "self_supervised_reconstruction_encoder",
            "feature_names": FEATURE_NAMES,
            "normalization": {"mean": [0.0] * n, "scale": [1.0] * n},
            "encoder_weights": {
                "w1": rng.normal(size=(n, hidden)).tolist(),
                "b1": [0.0] * hidden,
                "w2": rng.normal(size=(hidden, latent)).tolist(),
                "b2": [0.0] * latent,
            },
        }
        event = {"mode": "mania", "frames": [
            {"interval": 16, "buttons": {"left1": True}},
            {"interval": 18, "buttons": {"right1": True}},
        ]}
        embedding = encode(frame_matrix(event), model)
        self.assertEqual(embedding.shape, (latent * 2,))
        self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
