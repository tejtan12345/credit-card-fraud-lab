import unittest

import numpy as np
import pandas as pd

from benchmark import alert_stats, alert_threshold, split


class EvaluationTests(unittest.TestCase):
    def test_split_has_no_shared_timestamp(self):
        frame = pd.DataFrame({"Time": np.repeat(range(20), 4), "Class": [0, 1]*40})
        blocks = split(frame)
        self.assertEqual(sum(map(len, blocks)), len(frame))
        for earlier, later in zip(blocks, blocks[1:]):
            self.assertLess(earlier.Time.max(), later.Time.min())

    def test_tied_scores_do_not_exceed_budget(self):
        score = np.array([.9, .8, .8, .2])
        cutoff = alert_threshold(score, .5)
        self.assertEqual(int((score >= cutoff).sum()), 1)
        cutoff = alert_threshold(np.array([.9, .9, .9, .2]), .5)
        self.assertGreater(cutoff, .9)

    def test_alert_counts_and_amount(self):
        result = alert_stats(np.array([1, 0, 1]), np.array([.8, .7, .2]), .7, np.array([9, 2, 3]))
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["flagged_fraud_amount"], 9)
        self.assertEqual(result["recall"], .5)
