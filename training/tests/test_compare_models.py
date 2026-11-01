import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import compare_models


class CompareModelsTests(unittest.TestCase):
    def model(self):
        return {
            "feature_names":["a","b"],
            "target_names":["timing_abs_median_ms","hold_release_abs_median_ms"],
            "active_target_names":["timing_abs_median_ms","hold_release_abs_median_ms"],
            "normalization":{"feature_mean":[1.0,2.0],"feature_scale":[2.0,4.0]},
            "weights":{
                "w1":[[1.0,0.0],[0.0,1.0]],"b1":[0.0,0.0],
                "w2":[[1.0,2.0],[3.0,4.0]],"b2":[0.1,0.2]
            }
        }

    def test_model_predictions_uses_model_normalization_and_weights(self):
        result=compare_models.model_predictions(self.model(),np.asarray([[1.0,2.0]]))
        self.assertEqual(result.shape,(1,2))
        self.assertTrue(np.isfinite(result).all())

    def test_model_predictions_rejects_feature_schema_mismatch(self):
        with self.assertRaisesRegex(ValueError,"feature schema"):
            compare_models.model_predictions(self.model(),np.zeros((2,3)))

    def test_head_model_extracts_the_correct_output_column(self):
        source=self.model()
        extracted=compare_models.head_model(source,"hold_release_abs_median_ms")
        self.assertEqual(extracted["target_names"],["hold_release_abs_median_ms"])
        self.assertEqual(np.asarray(extracted["weights"]["w2"]).shape,(2,1))
        self.assertEqual(extracted["weights"]["b2"],[0.2])
        expected=compare_models.model_predictions(source,np.asarray([[1.0,2.0]]))[:,1]
        actual=compare_models.model_predictions(extracted,np.asarray([[1.0,2.0]]))[:,0]
        np.testing.assert_allclose(actual,expected)

    def test_head_model_rejects_missing_target(self):
        with self.assertRaisesRegex(ValueError,"does not contain"):
            compare_models.head_model(self.model(),"miss_rate")


if __name__=="__main__":
    unittest.main()
