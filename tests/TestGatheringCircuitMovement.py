"""Ground sector input orchestration, without a browser or game runtime."""

import asyncio
from collections import deque
import gc
from importlib import import_module
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from ok import TaskDisabledException


class FakeSurface:
    def __init__(self):
        self.events = []
        self.failure = None
        self.accepts = True

    async def evaluate(self, source, delta):
        if self.failure:
            raise self.failure
        self.events.append((source, delta))
        return self.accepts


class FakeTask:
    def __init__(self, headings=(350, 350, 20, 20)):
        self.values = deque(headings)
        self.last = None
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.events = []
        self.world = True
        self.surface = FakeSurface()
        self.capture = SimpleNamespace(page=object(), run_in_loop=asyncio.run)
        self.executor = SimpleNamespace(interaction=SimpleNamespace(
            capture=self.capture, send_key_up=lambda key: self.events.append(('up', key))))

    def in_team_and_world(self):
        return self.world

    def prepare_input(self):
        self.events.append(('prepare',))

    def send_key(self, key, **kwargs):
        self.events.append(('key', key, kwargs['down_time']))

    def sleep(self, seconds):
        self.events.append(('sleep', seconds))

    def next_frame(self):
        pass

    def heading(self, frame):
        if self.values:
            self.last = self.values.popleft()
        return self.last


class TestGatheringCircuitMovement(unittest.TestCase):
    def module(self):
        return import_module('src.task.gathering.circuit_movement')

    def run_sector(self, task):
        module = self.module()
        async def surface(page):
            self.assertIs(task.capture.page, page)
            return task.surface
        with patch.object(module, 'get_game_surface', side_effect=surface):
            return module.sweep_sector(task)

    def assert_released(self, task):
        self.assertEqual(set('wasd'), {event[1] for event in task.events if event[0] == 'up'})

    def test_one_sector_moves_left_and_sends_centered_right_events_with_wraparound_measurement(self):
        task = FakeTask()
        result = self.run_sector(task)
        self.assertEqual(30, result['turned_degrees'])
        self.assertTrue(result['calibrated'])
        self.assertEqual(('a', .8, 'right'),
                         (result['lateral_key'], result['lateral_seconds'], result['mouse_direction']))
        self.assertEqual([('key', 'a', .8), ('key', 'w', .08), ('key', 'w', .08)],
                         [event for event in task.events if event[0] == 'key'])
        self.assertEqual(1, task.events.count(('prepare',)))
        self.assertEqual(2, result['events'])
        for source, delta in task.surface.events:
            self.assertGreater(delta, 0)
            self.assertLessEqual(delta, 100)
            self.assertIn('getBoundingClientRect', source)
            self.assertIn('clientX: x', source)
            self.assertIn('clientY: y', source)
            self.assertIn('movementY: 0', source)
        self.assert_released(task)

    def test_real_da24_sector_sensitivities_cannot_reproduce_the_600_to_1200_unit_overshoot(self):
        # Aggregate before/after measurements from da24.../area-01-circuit.json.
        # Model those observed gains deterministically; this is not a live test.
        observed = (
            (338.9624889745782, 63.43494882292201, 1200),
            (83.6598082540901, 173.6598082540901, 1200),
            (196.50436138175502, 301.32869286780414, 1200),
            (308.99099404250546, 47.862405226111754, 1200),
            (46.39718102729638, 85.42607874009914, 600),
            (85.42607874009914, 144.46232220802563, 600),
            (139.63546342690265, 244.3589941756947, 1200),
            (254.93151184050777, 313.60281897270363, 600),
            (310.6012946450045, 42.27368900609374, 1200),
            (55.7842978675626, 153.434948822922, 1200),
            (157.38013505195957, 223.45184230102203, 600),
            (225., 310.6012946450045, 1200),
        )
        for before, after, units in observed:
            with self.subTest(before=before):
                task = FakeTask()
                gain = ((after - before) % 360) / units
                task.heading = lambda frame: (before + sum(dx for _, dx in task.surface.events) * gain) % 360
                result = self.run_sector(task)
                self.assertTrue(result['calibrated'])
                self.assertTrue(24 <= result['turned_degrees'] <= 40)
                self.assertLessEqual(result['mouse_dx_total'], 400)
                self.assertEqual(1, task.events.count(('prepare',)))
                self.assertTrue(all(0 < delta <= 100 for _, delta in task.surface.events))
                self.assert_released(task)

    def test_unchanged_or_unreadable_arrow_returns_uncalibrated_instead_of_aborting_search(self):
        for unavailable in (False, True):
            with self.subTest(unavailable=unavailable):
                task = FakeTask((42, 42))
                if unavailable:
                    def heading(frame):
                        raise RuntimeError('arrow occluded')
                    task.heading = heading
                result = self.run_sector(task)
                self.assertFalse(result['calibrated'])
                self.assertIsNone(result['turned_degrees'])
                self.assertEqual(350, result['mouse_dx_total'])
                self.assertEqual(4, len(task.surface.events))
                self.assert_released(task)

    def test_small_measured_progress_never_exceeds_400_units_or_three_batches(self):
        task = FakeTask()
        task.heading = lambda frame: sum(dx for _, dx in task.surface.events) * .04
        result = self.run_sector(task)
        self.assertFalse(result['calibrated'])
        self.assertEqual(400, result['mouse_dx_total'])
        self.assertEqual(4, len(task.surface.events))
        self.assert_released(task)

    def test_lagged_arrow_waits_for_new_frames_before_sending_another_mouse_batch(self):
        task = FakeTask((350, 350, 350, 351, 14, 14))
        result = self.run_sector(task)
        self.assertTrue(result['calibrated'])
        self.assertEqual(24, result['turned_degrees'])
        self.assertEqual(200, result['mouse_dx_total'])
        self.assertGreaterEqual(task.events.count(('sleep', .15)), 3)
        self.assert_released(task)

    def test_an_unstable_raw_overshoot_above_90_degrees_never_triggers_fallback_input(self):
        task = FakeTask((0, 0, 105, 110, 115, 120))
        result = self.run_sector(task)
        self.assertFalse(result['calibrated'])
        self.assertEqual(200, result['mouse_dx_total'])
        self.assertGreaterEqual(result['turned_degrees'], 105)
        self.assert_released(task)

    def test_fresh_heading_stability_uses_circular_difference_at_north(self):
        task = FakeTask((330, 330, 359, 1))
        result = self.run_sector(task)
        self.assertTrue(result['calibrated'])
        self.assertEqual(31, result['turned_degrees'])
        self.assertEqual(200, result['mouse_dx_total'])

    def test_contradictory_second_batch_angle_stops_without_more_compensation(self):
        task = FakeTask((0, 0, 20, 20, 195, 195))
        result = self.run_sector(task)
        self.assertFalse(result['calibrated'])
        self.assertEqual(300, result['mouse_dx_total'])
        self.assertEqual(195, result['heading_delta_raw'])
        self.assert_released(task)

    def test_unknown_world_and_known_flight_send_no_input(self):
        for flying in (False, True):
            with self.subTest(flying=flying):
                task = FakeTask()
                task.world = flying
                task._flight_in_progress = flying
                with self.assertRaises(RuntimeError):
                    self.run_sector(task)
                self.assertEqual([], task.events)
                self.assertEqual([], task.surface.events)

    def test_unconfirmed_or_failed_surface_dispatch_stops_and_releases_direction_keys(self):
        for failure in (None, ValueError('surface detached')):
            with self.subTest(failure=failure):
                task = FakeTask()
                task.surface.accepts = False
                task.surface.failure = failure
                with self.assertRaises(RuntimeError):
                    self.run_sector(task)
                self.assert_released(task)
                self.assertFalse(any(event[:2] == ('key', 'm') for event in task.events))

    def test_cancelled_task_preserves_exception_identity_and_releases_inputs(self):
        task = FakeTask()
        cancelled = TaskDisabledException('stopped')
        task.surface.failure = cancelled
        with self.assertRaises(TaskDisabledException) as caught:
            self.run_sector(task)
        self.assertIs(cancelled, caught.exception)
        self.assert_released(task)

    def test_swallowed_capture_result_cannot_report_success_or_leak_a_coroutine(self):
        task = FakeTask()
        task.capture.run_in_loop = lambda operation: None
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always', RuntimeWarning)
            with self.assertRaises(RuntimeError):
                self.run_sector(task)
            gc.collect()
        self.assertFalse(any(issubclass(item.category, RuntimeWarning) for item in emitted))
        self.assert_released(task)


if __name__ == '__main__':
    unittest.main()
