import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_model as tm

class TrainingPipelineTests(unittest.TestCase):
    def test_mlp_forward_has_six_bounded_outputs(self):
        params = {
            "w1": np.zeros((4, 8)), "b1": np.zeros(8),
            "w2": np.zeros((8, len(tm.TARGETS))), "b2": np.zeros(len(tm.TARGETS)),
        }
        result = tm.pred(np.zeros((3, 4)), params)
        self.assertEqual(result.shape, (3, 6))
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 1))

    def test_gradient_is_finite(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(5, 4))
        y = rng.uniform(size=(5, 6))
        mask = np.ones_like(y)
        weights = np.ones_like(y)
        params = {
            "w1": rng.normal(size=(4, 8)), "b1": np.zeros(8),
            "w2": rng.normal(size=(8, 6)), "b2": np.zeros(6),
        }
        loss, gradients = tm.objective(x, y, mask, weights, params, 0.001, True)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.isfinite(v).all() for v in gradients.values()))

    def test_split_overlap_is_rejected_before_loading_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "splits").mkdir()
            (root / "splits/train.txt").write_text("same_id\n", encoding="utf-8")
            (root / "splits/validation.txt").write_text("same_id\n", encoding="utf-8")
            (root / "splits/test.txt").write_text("other_id\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Split leakage"):
                tm.load(root)

if __name__ == "__main__":
    unittest.main()
