import math
import unittest

from src.task.gathering import navigation


class TestGatheringNavigation(unittest.TestCase):
    nav = navigation

    def test_rejects_nonfinite_coordinates(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(self.nav.NavigationError):
                    self.nav.Point(value, 0)
                with self.assertRaises(self.nav.NavigationError):
                    self.nav.Point(0, value)

    def guard(self, target=(100, 0), tolerance=3.0):
        return self.nav.ProgressGuard(self.nav.Point(*target), tolerance=tolerance)

    def test_guard_stops_on_arrival_including_first_observation(self):
        guard = self.guard(target=(3, 4), tolerance=5)
        self.assertTrue(guard.observe(self.nav.Point(0, 0)))
        other = self.guard(target=(10, 0), tolerance=1)
        self.assertFalse(other.observe(self.nav.Point(0, 0)))
        self.assertTrue(other.observe(self.nav.Point(9, 0)))

    def test_guard_rejects_second_consecutive_observation_without_progress(self):
        guard = self.guard()
        self.assertFalse(guard.observe(self.nav.Point(0, 0)))
        self.assertFalse(guard.observe(self.nav.Point(0, 0)))
        with self.assertRaises(self.nav.NavigationError):
            guard.observe(self.nav.Point(0, 0))

    def test_guard_counts_one_pixel_progress_and_resets_stall_count(self):
        guard = self.guard()
        for x in (0, 0, 1, 1, 2):
            self.assertFalse(guard.observe(self.nav.Point(x, 0)))

    def test_guard_accumulates_subpixel_progress_without_treating_noise_as_progress(self):
        guard = self.guard()
        for x in (0, 0.6, 1.2):
            self.assertFalse(guard.observe(self.nav.Point(x, 0)))
        noisy = self.guard()
        noisy.observe(self.nav.Point(0, 0))
        noisy.observe(self.nav.Point(0.2, 0))
        with self.assertRaises(self.nav.NavigationError):
            noisy.observe(self.nav.Point(0.4, 0))

    def test_guard_does_not_count_recovering_from_backtracking_as_new_progress(self):
        guard = self.guard()
        guard.observe(self.nav.Point(10, 0))
        guard.observe(self.nav.Point(8, 0))
        with self.assertRaises(self.nav.NavigationError):
            guard.observe(self.nav.Point(9, 0))

    def test_guard_rejects_jump_even_when_it_lands_on_the_target(self):
        guard = self.guard(target=(31, 0))
        guard.observe(self.nav.Point(0, 0))
        with self.assertRaises(self.nav.NavigationError):
            guard.observe(self.nav.Point(31, 0))
        allowed = self.guard(target=(30, 0))
        allowed.observe(self.nav.Point(0, 0))
        self.assertTrue(allowed.observe(self.nav.Point(30, 0)))

    def test_guard_checks_jump_distance_in_two_dimensions(self):
        guard = self.guard(target=(100, 100))
        guard.observe(self.nav.Point(0, 0))
        with self.assertRaises(self.nav.NavigationError):
            guard.observe(self.nav.Point(22, 22))

    def test_guard_allows_forty_steps_but_rejects_the_forty_first_even_at_target(self):
        guard = self.guard(target=(41, 0), tolerance=0)
        for x in range(41):
            self.assertFalse(guard.observe(self.nav.Point(x, 0)))
        with self.assertRaises(self.nav.NavigationError):
            guard.observe(self.nav.Point(41, 0))
        allowed = self.guard(target=(40, 0), tolerance=0)
        for x in range(40):
            self.assertFalse(allowed.observe(self.nav.Point(x, 0)))
        self.assertTrue(allowed.observe(self.nav.Point(40, 0)))

    def test_guard_failure_latches_until_a_new_instance_is_created(self):
        guard = self.guard()
        guard.observe(self.nav.Point(0, 0))
        guard.observe(self.nav.Point(0, 0))
        with self.assertRaises(self.nav.NavigationError):
            guard.observe(self.nav.Point(0, 0))
        with self.assertRaises(self.nav.NavigationError):
            guard.observe(self.nav.Point(5, 0))
        fresh = self.guard()
        self.assertFalse(fresh.observe(self.nav.Point(5, 0)))

    def test_rejects_negative_or_nonfinite_guard_tolerance(self):
        for tolerance in (-1, math.nan, math.inf):
            with self.subTest(tolerance=tolerance), self.assertRaises(self.nav.NavigationError):
                self.guard(tolerance=tolerance)


if __name__ == '__main__':
    unittest.main()
