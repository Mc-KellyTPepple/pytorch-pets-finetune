import unittest

import numpy as np

from petsft import metrics as M
from petsft.splits import limit_per_class, stratified_split


class MetricsTests(unittest.TestCase):
    def test_wilson_matches_known_value(self):
        lo, hi = M.wilson(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)
        self.assertEqual(M.wilson(0, 0), (0.0, 1.0))

    def test_top_k_and_accuracy(self):
        logits = np.array([[0.1, 0.5, 0.4], [0.9, 0.05, 0.05], [0.2, 0.3, 0.5]])
        labels = np.array([2, 0, 0])
        self.assertEqual(M.top_k_correct(logits, labels, 1), 1)      # only row 2 (index 1) is right at top-1
        self.assertEqual(M.top_k_correct(logits, labels, 2), 2)
        s = M.summarize(logits, labels, ["a", "b", "c"])
        self.assertEqual(s["accuracy"]["k"], 1)
        self.assertEqual(s["top5_accuracy"]["k"], 3)                 # k is capped at the number of classes

    def test_macro_f1_perfect_and_wrong(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        self.assertEqual(M.macro_f1(y, y, 3), 1.0)
        self.assertEqual(M.macro_f1((y + 1) % 3, y, 3), 0.0)

    def test_ece_zero_when_confidence_matches_accuracy_and_large_when_overconfident(self):
        probs = np.tile([1.0, 0.0], (10, 1))                          # always 100% sure of class 0
        right = np.zeros(10, dtype=int)
        self.assertAlmostEqual(M.ece(probs, right), 0.0)
        wrong = np.ones(10, dtype=int)
        self.assertAlmostEqual(M.ece(probs, wrong), 1.0)

    def test_confusions_ranked(self):
        pred = np.array([1, 1, 1, 0, 2])
        true = np.array([0, 0, 0, 0, 1])
        top = M.top_confusions(pred, true, ["x", "y", "z"], top=2)
        self.assertEqual(top[0], {"true": "x", "predicted": "y", "count": 3})

    def test_softmax_rows_sum_to_one(self):
        p = M.softmax(np.array([[1000.0, 1001.0], [0.0, 0.0]]))
        np.testing.assert_allclose(p.sum(axis=1), 1.0)


class SplitTests(unittest.TestCase):
    def test_stratified_and_deterministic(self):
        labels = np.repeat(np.arange(5), 20)
        a = stratified_split(labels, 0.2, seed=1)
        b = stratified_split(labels, 0.2, seed=1)
        self.assertEqual(a, b)
        train, val = a
        self.assertEqual(len(val), 20)
        self.assertEqual(set(train) & set(val), set())
        for c in range(5):
            self.assertEqual(int((labels[val] == c).sum()), 4)        # every class contributes equally to validation
        self.assertNotEqual(a, stratified_split(labels, 0.2, seed=2))

    def test_limit_per_class(self):
        labels = np.repeat(np.arange(3), 10)
        kept = limit_per_class(labels, list(range(30)), 2)
        self.assertEqual(len(kept), 6)


if __name__ == "__main__":
    unittest.main()
