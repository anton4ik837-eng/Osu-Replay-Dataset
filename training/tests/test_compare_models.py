import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import compare_models

class CompareModelsTests(unittest.TestCase):
    def test_model_predictions_uses_model_normalization_and_weights(self):
        model={"normalization":{"feature_mean":[1.0,2.0],"feature_scale":[2.0,4.0]},
          "weights":{"w1":[[1.0,0.0],[0.0,1.0]],"b1":[0.0,0.0],
                     "w2":[[1.0],[1.0]],"b2":[0.0]}}
        result=compare_models.model_predictions(model,np.asarray([[1.0,2.0]]))
        self.assertEqual(result.shape,(1,1))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(float(result[0,0]),0.0)
        self.assertLessEqual(float(result[0,0]),1.0)

    def test_model_predictions_rejects_feature_schema_mismatch(self):
        model={"normalization":{"feature_mean":[0.0],"feature_scale":[1.0]},"weights":{}}
        with self.assertRaisesRegex(ValueError,"feature schema"):
            compare_models.model_predictions(model,np.zeros((2,2)))

    def test_different_target_schemas_map_shared_head_by_name(self):
        old={"target_names":["timing_abs_median_ms","hold_release_abs_median_ms"],
             "active_target_names":["hold_release_abs_median_ms"]}
        new={"target_names":["timing_offset_std_ms","hold_release_abs_median_ms"],
             "active_target_names":["hold_release_abs_median_ms"]}
        self.assertEqual(compare_models.shared_active_targets(old,new),
                         [("hold_release_abs_median_ms",1,1)])

    def test_no_shared_validated_head_can_be_added_against_baseline(self):
        old={"target_names":["hold_release_abs_median_ms"],
             "active_target_names":["hold_release_abs_median_ms"]}
        new={"target_names":["timing_offset_std_ms"],
             "active_target_names":["timing_offset_std_ms"]}
        self.assertEqual(compare_models.shared_active_targets(old,new),[])

if __name__=="__main__": unittest.main()
