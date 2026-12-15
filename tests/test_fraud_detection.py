import unittest

import numpy as np
import pandas as pd
from fraud_detection import FEATURES, TARGET, choose_threshold, evaluate, inspect_and_clean, split_data


class FraudPipelineTests(unittest.TestCase):
    def data(self):
        frame = pd.DataFrame({col: np.arange(100, dtype=float) for col in FEATURES})
        frame[TARGET] = np.array([0, 0, 0, 0, 1] * 20)
        return frame

    def test_reject_missing_column(self):
        with self.assertRaisesRegex(ValueError, "Missing required"):
            inspect_and_clean(self.data().drop(columns="Amount"))

    def test_reject_invalid_label(self):
        data = self.data()
        data.loc[0, TARGET] = 2
        with self.assertRaisesRegex(ValueError, "binary labels"):
            inspect_and_clean(data)

    def test_remove_duplicate_and_conflicting_rows(self):
        raw = self.data()
        conflict = raw.iloc[[1]].assign(Class=1)
        cleaned, audit = inspect_and_clean(pd.concat([raw, raw.iloc[[0]], conflict]))
        self.assertEqual(len(cleaned), 99)
        self.assertEqual(audit["exact_duplicate_rows_removed"], 1)
        self.assertEqual(audit["conflicting_rows_removed_after_deduplication"], 2)

    def test_splits_are_disjoint_and_stratified(self):
        train, validation, test = split_data(self.data())
        self.assertEqual([len(d) for d in (train, validation, test)], [60, 20, 20])
        self.assertEqual([int(d.Class.sum()) for d in (train, validation, test)], [12, 4, 4])
        self.assertEqual(len(set(train.index) | set(validation.index) | set(test.index)), 100)

    def test_threshold_selected_on_scores(self):
        threshold = choose_threshold([0, 1, 0, 1], [0.1, 0.8, 0.5, 0.7])
        self.assertAlmostEqual(threshold, 0.7)

    def test_high_accuracy_can_miss_every_fraud(self):
        m = evaluate([0] * 98 + [1] * 2, np.zeros(100), 0.5)
        self.assertAlmostEqual(m["accuracy"], 0.98)
        self.assertEqual(m["missed_fraud"], 2)
        self.assertEqual(m["recall"], 0)

    def test_confusion_counts(self):
        m = evaluate([0, 0, 1, 1], np.array([0.1, 0.8, 0.1, 0.8]), 0.5)
        self.assertEqual([m[key] for key in ("true_normal", "false_alarms", "missed_fraud", "detected_fraud")],
                         [1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
