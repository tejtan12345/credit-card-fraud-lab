import unittest

import numpy as np

from long_horizon import day_queue, prior


class LongHorizonTests(unittest.TestCase):
    def test_prior_window_excludes_scoring_day_and_future(self):
        daily = np.array([[2], [5], [11], [31]])
        self.assertEqual(prior(daily, 2).ravel().tolist(), [0, 2, 7, 16])
        changed = daily.copy()
        changed[-1] = 999
        np.testing.assert_array_equal(prior(daily, 2), prior(changed, 2))

    def test_delayed_confirmations_do_not_arrive_early(self):
        daily = np.array([[7], [2], [11], [31]])
        self.assertEqual(prior(daily, 1, delay=3).ravel().tolist(), [0, 0, 0, 7])

    def test_queue_cap_and_stable_tiebreak(self):
        selection = day_queue(np.array([0, 0, 0, 1]), np.array([.9,.9,.1,.2]), np.array([9, 2, 4, 1]), 1)
        self.assertEqual(selection.tolist(), [False, True, False, True])
