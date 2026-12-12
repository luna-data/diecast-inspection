"""검사 예산과 불완전한 예측 파일 처리에 대한 회귀 검사."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common
import config as C
from s6_select import pick_B, pick_Bw, quotas


class InspectionTests(unittest.TestCase):
    def test_quota_uses_exact_budget(self):
        run = np.repeat([0, 1, 2], [3, 7, 10])
        for k in range(1, len(run) + 1):
            allocated = quotas(run, k)
            self.assertEqual(sum(allocated.values()), k)
            self.assertTrue(all(0 <= allocated[r] <= (run == r).sum() for r in allocated))

    def test_ties_are_resolved_by_row_id(self):
        ids = np.array([3, 1, 2, 0])
        np.testing.assert_array_equal(pick_B(ids, np.ones(4), 2), [0, 1])

    def test_within_segment_selection_uses_same_total_budget(self):
        run = np.array([0, 0, 1, 1, 1])
        score = np.array([0.2, 0.8, 0.4, 0.9, 0.1])
        selected = pick_Bw(np.arange(5), score, 3, run)
        self.assertEqual(len(selected), 3)
        self.assertEqual(len(np.unique(selected)), 3)
        self.assertEqual(set(selected), {1, 2, 3})

    def test_checkpoint_requires_all_expected_shots_and_labels(self):
        u = pd.DataFrame({"row_id": [0, 1, 2, 3], "y": [0, 1, 0, 1]})
        sp = pd.DataFrame({"p1_s0": [0, 0, 1, 1], "p2_fold": [0, 0, 1, 1]})
        p = pd.DataFrame({"protocol": ["P1", "P1"], "seed": [0, 0],
                          "fold": [0, 0], "model": ["XGB", "XGB"],
                          "row_id": [0, 1], "y": [0, 1], "p": [0.1, 0.9]})
        with patch.object(C, "P1_SEEDS", [0]), patch.object(C, "P1_FOLDS", 2):
            self.assertEqual(common.complete_prediction_splits(p, u, sp), {("P1", 0, 0, "XGB")})
            for bad in [p.iloc[:1], p.assign(row_id=[0, 0]),
                        p.assign(y=[1, 1]), p.assign(p=[0.1, np.nan])]:
                self.assertEqual(common.complete_prediction_splits(bad, u, sp), set())

    def test_partial_cpu_file_cannot_define_its_own_completion(self):
        u = pd.DataFrame({"row_id": [0, 1, 2, 3], "y": [0, 1, 0, 1]})
        sp = pd.DataFrame({"p1_s0": [0, 0, 1, 1], "p2_fold": [0, 0, 1, 1]})
        partial = pd.DataFrame({"protocol": ["P1", "P1"], "seed": [0, 0],
                                "fold": [0, 0], "model": ["XGB", "XGB"],
                                "row_id": [0, 1], "y": [0, 1], "p": [0.1, 0.9]})
        with patch.object(C, "P1_SEEDS", [0]), patch.object(C, "P1_FOLDS", 2), \
             patch.object(common, "load_units", return_value=u), \
             patch.object(common, "load_splits", return_value=sp), \
             patch.object(common, "need", return_value=Path("cpu.csv")), \
             patch.object(pd, "read_csv", return_value=partial), \
             patch.object(Path, "exists", return_value=False):
            with self.assertRaisesRegex(ValueError, "완성된 예측"):
                common.load_predictions()


if __name__ == "__main__":
    unittest.main()
