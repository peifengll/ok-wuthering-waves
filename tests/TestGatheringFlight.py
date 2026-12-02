import unittest
from types import SimpleNamespace
import numpy as np

from ok import Box
from src.task.gathering.route_task import Task
from src.task.gathering.navigation import Point


class TestGatheringFlight(unittest.TestCase):
    def task(self, equipped=True, start=True, landing=True):
        state = {'phase': 'ground', 'events': []}
        def feature(name, **kwargs):
            valid = ((name == 'scarletthorn_flight_equipped' and equipped and state['phase'] in ('ground', 'boost'))
                     or (name == 'scarletthorn_in_flight' and state['phase'] == 'air'))
            return Box(1, 1, 20, 20, .99) if valid else None
        def key(name, **kwargs):
            state['events'].append(name)
            if name == 't' and start:
                state['phase'] = 'air'
            elif name == 'space' and state['phase'] == 'air':
                state['phase'] = 'glider'
        def wait_feature(name, **kwargs):
            if not feature(name):
                raise RuntimeError('Flight did not start')
            return feature(name)
        def click(**kwargs):
            state['events'].append('land')
            if state['phase'] != 'air':
                state['phase'] = 'ground' if landing else 'boost'
        def stationary():
            state['events'].append('stationary')
            if state['phase'] == 'boost':
                raise RuntimeError('Flight has not stopped')
        def wait_until(predicate, **kwargs):
            if not predicate():
                raise RuntimeError('No confirmed landing')
            return True
        return SimpleNamespace(find_one=feature, prepare_input=lambda: None,
                               send_key=key, wait_feature=wait_feature, mining_attack=lambda *args, **kwargs: click(),
                               screenshot=lambda *args, **kwargs: None, frame=None,
                               verify_stationary_after_flight=stationary,
                               next_frame=lambda: None, defend_if_needed=lambda: False,
                               sleep=lambda duration: None, wait_until=wait_until), state

    def test_restored_tool_during_moving_boost_does_not_finish_flight(self):
        task, state = self.task(landing=False)
        with self.assertRaisesRegex(RuntimeError, 'has not stopped'):
            Task.flight_hop(task, .5)
        self.assertEqual(['t', 'space', 'land', 'stationary'], state['events'])
        self.assertTrue(task._flight_in_progress)

    def test_missing_wings_sends_no_takeoff_or_attack(self):
        task, state = self.task(equipped=False)
        with self.assertRaisesRegex(RuntimeError, '未装备'):
            Task.flight_hop(task, .5)
        self.assertEqual([], state['events'])

    def test_failed_takeoff_never_issues_a_landing_attack(self):
        task, state = self.task(start=False)
        with self.assertRaisesRegex(RuntimeError, 'start'):
            Task.flight_hop(task, .5)
        self.assertEqual(['t'], state['events'])

    def test_confirmed_flight_lands_and_waits_for_ground_controls(self):
        task, state = self.task()
        Task.flight_hop(task, .5)
        self.assertEqual(['t', 'space', 'land', 'stationary'], state['events'])
        self.assertEqual('ground', state['phase'])

    def test_tool_icon_does_not_allow_forward_drift_after_flight(self):
        positions = iter([Point(100, 100), Point(112, 100), Point(124, 100), Point(136, 100)])
        task = SimpleNamespace(defend_if_needed=lambda: False, read_position=lambda: next(positions), sleep=lambda _: None,
            screenshot=lambda *args, **kwargs: None, frame=None)
        with self.assertRaisesRegex(RuntimeError, '飞行尚未停止'):
            Task.verify_stationary_after_flight(task)

    def test_brief_landing_drift_can_settle_before_a_bounded_recheck(self):
        positions = iter([Point(100, 100), Point(102.5, 100), Point(102.8, 100)])
        task = SimpleNamespace(read_position=lambda: next(positions), sleep=lambda _: None,
                               log_info=lambda _: None)
        self.assertEqual(Point(102.8, 100), Task.verify_stationary_after_flight(task))

    def test_settled_flight_allows_small_map_arrow_measurement_noise(self):
        positions = iter([Point(100, 100), Point(100.5, 101)])
        task = SimpleNamespace(defend_if_needed=lambda: False, read_position=lambda: next(positions), sleep=lambda _: None)
        self.assertEqual(Point(100.5, 101), Task.verify_stationary_after_flight(task))

    def test_camera_turns_with_small_deltas_and_resets_cursor_only_on_map(self):
        state = {'heading': 200, 'x': 640, 'map_resets': 0, 'moves': []}
        def read_position():
            state['x'] = task._camera_cursor_x = 640
            state['map_resets'] += 1
            return Point(0, 0)
        def move(x, y):
            delta = x - state['x']
            self.assertLessEqual(abs(delta), 100)
            state['moves'].append(delta)
            state['heading'] = (state['heading'] + delta * .15) % 360
            state['x'] = x
        task = SimpleNamespace(frame=np.zeros((720, 1280, 3), dtype=np.uint8),
            read_position=read_position, defend_if_needed=lambda: False, prepare_input=lambda: None,
            send_key=lambda *args, **kwargs: None, heading=lambda _: state['heading'],
            sleep=lambda _: None, executor=SimpleNamespace(interaction=SimpleNamespace(move=move)))
        Task.align_flight_heading(task, Point(10, 0))
        self.assertLessEqual(abs((state['heading'] + 180) % 360 - 180), 15)
        self.assertGreater(state['map_resets'], 1)
