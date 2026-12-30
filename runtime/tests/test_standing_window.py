"""Device-free tests for the simulation handoff gate."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from standing_window import observe, settled


class StandingWindowTests(unittest.TestCase):
    def step(self, samples, stationary=True, upright=True, command=(0., 0., 0.)):
        return observe(samples, 100+len(samples), upright, stationary, command)

    def test_full_streak_required_after_endpoint(self):
        samples = []
        for _ in range(19):
            self.assertFalse(self.step(samples))
        self.assertTrue(self.step(samples))

    def test_recorded_last_receipt(self):
        samples = []
        # No double contact at ticks 730 and 731, contact restored at 732.
        for tick in range(730, 751):
            self.assertFalse(self.step(samples, tick >= 732))
        self.assertTrue(self.step(samples))

    def test_gap_resets_and_last_possible_streak_passes(self):
        samples = []
        for i in range(50):
            self.assertFalse(self.step(samples, i not in (19, 30)))
        self.assertTrue(self.step(samples))

    def test_timeout_and_intermittent_support(self):
        for intermittent in (False, True):
            samples = []
            for i in range(50):
                self.assertFalse(self.step(samples, intermittent and i % 2 == 0))
            with self.assertRaisesRegex(ValueError, "No sustained"):
                self.step(samples)
            self.assertFalse(settled(samples))

    def test_loss_of_support_and_motion_fail_immediately(self):
        with self.assertRaisesRegex(ValueError, "upright"):
            self.step([True]*19, upright=False)
        with self.assertRaisesRegex(ValueError, "Motion"):
            self.step([True]*19, command=(0., .01, 0.))
        with self.assertRaisesRegex(ValueError, "Discontinuous"):
            observe([], 101, True, True, (0., 0., 0.))

    def test_incomplete_cached_results_rejected(self):
        for stale in (None, [], [True]*19, [True]*52, [1]*20, [True]*19+[False]):
            self.assertFalse(settled(stale))


if __name__ == "__main__":
    unittest.main()
