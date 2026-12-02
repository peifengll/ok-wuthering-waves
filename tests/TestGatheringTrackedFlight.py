"""Offline relative-map geometry and bounded flight orchestration."""

from importlib import import_module
from collections import deque
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from ok import Box, TaskDisabledException
from tests.TestGatheringTracking import FeatureTask


def module():
    return import_module('src.task.gathering.tracked_flight')


class FlightTask:
    def __init__(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.state = 'world'
        self.events = []
        self.equipped = True
        self.flying = False
        self.climbing = False
        self.error = None
        self.map_layers = 1
        self.remaining_layers = 0
        self.executor = SimpleNamespace(interaction=SimpleNamespace(
            move=lambda x, y: self.events.append(('pointer', x, y)),
            send_key_up=lambda key: self.events.append(('up', key)),
            mouse_up=lambda **kwargs: self.events.append(('mouse_up', kwargs))))

    def in_team_and_world(self):
        return self.state == 'world'

    def ocr(self, *, frame, box):
        return [Box(1470, 985, 180, 30, name='切换地图')] if self.state == 'map' else []

    def prepare_input(self):
        self.events.append(('prepare',))

    def send_key(self, key, **kwargs):
        assert (self.events[-1] == ('prepare',) or
                (self.events[-1][0] == 'pointer' and self.events[-2] == ('prepare',)))
        self.events.append(('key', key, kwargs.get('down_time')))
        if key == 'm':
            self.state = 'map'
            self.remaining_layers = self.map_layers
        elif key == 'esc':
            assert self.state == 'map'
            self.remaining_layers -= 1
            self.state = 'world' if self.remaining_layers == 0 else 'map'
        elif key == 't':
            if self.error:
                raise self.error
            self.flying = True
        elif key == 'space':
            self.flying = False

    def next_frame(self):
        return self.frame

    def sleep(self, seconds):
        self.events.append(('sleep', seconds))

    def wait_until(self, condition, **kwargs):
        self.events.append(('wait', kwargs.get('time_out')))
        for _ in range(16):
            result = condition()
            if result:
                return result
        return None

    def wait_in_team_and_world(self, **kwargs):
        return self.in_team_and_world()

    def find_one(self, name, **kwargs):
        if name == 'scarletthorn_flight_equipped':
            return Box(0, 0, 10, 10) if self.equipped else None
        if name == 'scarletthorn_in_flight':
            return Box(0, 0, 10, 10) if self.flying else None
        raise AssertionError(name)

    def heading(self, frame):
        return 0

    def turn_camera(self, delta):
        self.events.append(('turn', delta))

    def leave_wall_if_climbing(self):
        return self.climbing

    def is_climbing(self):
        return self.climbing

    def mining_attack(self, duration, after_sleep):
        self.events.append(('attack', duration, after_sleep))

    def defend_if_needed(self):
        return False

    def read_position(self):
        raise AssertionError('Flight must not use recorded coast coordinates')

    route_anchor = read_position
    map_registration = read_position
    flight_hop = read_position


class TestGatheringTrackedFlight(unittest.TestCase):
    def hud(self, distance):
        from src.task.gathering.minimap_tracking import TrackingObservation
        return TrackingObservation((128., 124.), (128. + distance, 124.), 0., .99)

    def test_lost_cart_after_landing_skips_second_flight_and_returns_to_ground_search(self):
        from src.task.gathering.minimap_tracking import MinimapTrackingError
        task = FlightTask()
        views = [self.hud(d) for d in (50, 50, 50, 50, 32, 32)]
        views.append(MinimapTrackingError('矿车暂时被遮挡'))
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', side_effect=views):
            self.assertTrue(module().approach_distant_tracker(task))
        self.assertEqual(1, sum(e[:2] == ('key', 't') for e in task.events))
        self.assertFalse(task._flight_in_progress)

    def test_normal_hud_flight_uses_no_large_map_before_or_after_landing(self):
        task = FlightTask()
        views = [self.hud(d) for d in (40, 40, 40, 40, 18, 18)]
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', side_effect=views), \
                patch('src.task.gathering.tracked_flight.read_map_relative',
                      side_effect=AssertionError('HUD flight must not open map')):
            self.assertTrue(module().approach_distant_tracker(task))
        self.assertEqual(1, sum(e[:2] == ('key', 't') for e in task.events))
        self.assertFalse(any(e[0] == 'key' and e[1] in ('m', 'esc') for e in task.events))

    def test_edge_clamping_requires_terrain_evidence_for_each_further_hop(self):
        task = FlightTask()
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', return_value=self.hud(60)), \
                patch('src.task.gathering.minimap_tracking.minimap_terrain_motion',
                      side_effect=[(0., 0.), (-2., 0.), (0., 0.), (-2., 0.)]):
            self.assertTrue(module().approach_distant_tracker(task))
        self.assertEqual(2, sum(e[:2] == ('key', 't') for e in task.events))
        self.assertFalse(any(e[:2] == ('key', 'm') for e in task.events))

    def test_unknown_or_stationary_edge_terrain_never_authorizes_second_hop(self):
        for flow in (None, (0., 0.)):
            with self.subTest(flow=flow):
                task = FlightTask()
                with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', return_value=self.hud(60)), \
                        patch('src.task.gathering.minimap_tracking.minimap_terrain_motion', return_value=flow):
                    with self.assertRaises(RuntimeError):
                        module().approach_distant_tracker(task)
                self.assertEqual(1, sum(e[:2] == ('key', 't') for e in task.events))
                self.assertFalse(any(e[:2] == ('key', 'm') for e in task.events))

    def test_initial_hud_failure_uses_only_one_map_and_compares_bearing_not_distance(self):
        from src.task.gathering.minimap_tracking import MinimapTrackingError
        task = FlightTask()
        views = [MinimapTrackingError('occluded')] + [self.hud(d) for d in (40, 40, 40, 40, 18, 18)]
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', side_effect=views), \
                patch('src.task.gathering.tracked_flight.read_map_relative', return_value=self.vector(1)) as map_read:
            self.assertTrue(module().approach_distant_tracker(task))
        self.assertEqual(1, map_read.call_count)
        self.assertEqual(1, sum(e[:2] == ('key', 'm') for e in task.events))
        self.assertEqual(1, sum(e[:2] == ('key', 't') for e in task.events))

    def test_failed_initial_map_correction_cannot_start_flight(self):
        from src.task.gathering.minimap_tracking import MinimapTrackingError
        task = FlightTask()
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking',
                   side_effect=[MinimapTrackingError('occluded'), self.hud(40), self.hud(40)]), \
                patch('src.task.gathering.tracked_flight.read_map_relative', return_value=None) as map_read:
            self.assertFalse(module().approach_distant_tracker(task))
        self.assertEqual(1, map_read.call_count)
        self.assertFalse(any(e[:2] == ('key', 't') for e in task.events))

    def test_late_map_open_is_not_rejected_after_first_two_world_frames(self):
        class SlowMapTask(FlightTask):
            def __init__(self):
                super().__init__()
                self.pending = deque()

            def send_key(self, key, **kwargs):
                super().send_key(key, **kwargs)
                if key == 'm':
                    self.state = 'world'
                    self.pending = deque(('world', 'world', 'world', 'unknown', 'map'))

            def next_frame(self):
                if self.pending:
                    self.state = self.pending.popleft()
                return self.frame

        task = SlowMapTask()
        expected = self.vector(20)
        with patch('src.task.gathering.tracked_flight.read_map_relative', return_value=expected):
            self.assertEqual(expected, module()._world_vector(task))
        self.assertEqual('world', task.state)
        self.assertEqual(['m', 'esc'], [e[1] for e in task.events if e[0] == 'key'])

    def vector(self, distance):
        return module().MapVector((900., 540.), (900. + distance, 540.))

    def wall_task(self):
        class WallTask(FlightTask):
            def __init__(self):
                super().__init__()
                self.wall_seen = False
                self.last_probe = None
                self.camera_angle = 0.

            def send_key(self, key, **kwargs):
                super().send_key(key, **kwargs)
                if key in ('w', 's'):
                    self.last_probe = key

            def leave_wall_if_climbing(self):
                if self.last_probe == 'w' and not self.wall_seen:
                    self.wall_seen = True
                    return True  # The actual method has already sent X and verified exit.
                return False

            def heading(self, frame):
                return (self.camera_angle + (180 if self.last_probe == 's' else 0)) % 360

            def turn_camera(self, delta):
                super().turn_camera(delta)
                self.camera_angle = (self.camera_angle + delta * .1) % 360

        return WallTask()

    def test_first_wall_exit_backs_away_then_aligns_from_reverse_heading(self):
        task = self.wall_task()
        self.assertTrue(module()._align(task, 333, monotonic() + 10))
        keys = [event for event in task.events if event[0] == 'key']
        self.assertEqual(1, sum(event[1] == 'w' for event in keys))
        self.assertTrue(any(event[1] == 's' for event in keys))
        self.assertLessEqual(sum(event[2] for event in keys if event[1] == 's'), .5)
        self.assertLessEqual(abs((333 - task.camera_angle + 180) % 360 - 180), 12)

    def test_backaway_alone_does_not_prove_alignment_or_allow_unbounded_retreat(self):
        task = self.wall_task()
        with self.assertRaises(RuntimeError):
            module()._align(task, 180, monotonic() + 10)
        self.assertLessEqual(sum(event[2] for event in task.events
                                 if event[:2] == ('key', 's')), .5)

    def test_unsafe_repeat_climb_stops_without_takeoff_and_releases(self):
        task = self.wall_task()
        task.is_climbing = lambda: task.last_probe == 's'
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', return_value=self.hud(40)):
            with self.assertRaises(RuntimeError):
                module().approach_distant_tracker(task)
        self.assertFalse(any(event[:2] == ('key', 't') for event in task.events))
        self.assertIn(('up', 's'), task.events)

    def test_takeoff_rechecks_equipment_and_climbing_before_t(self):
        for equipped, climbing in ((False, False), (True, True)):
            with self.subTest(equipped=equipped, climbing=climbing):
                task = FlightTask()
                task.equipped, task.climbing = equipped, climbing
                with self.assertRaises(RuntimeError):
                    module()._hop(task, .2)
                self.assertFalse(any(event[:2] == ('key', 't') for event in task.events))

    def test_cancellation_during_backaway_propagates_and_releases(self):
        task = self.wall_task()
        original = task.send_key
        error = TaskDisabledException('cancel backaway')
        def send_key(key, **kwargs):
            if key == 's':
                raise error
            return original(key, **kwargs)
        task.send_key = send_key
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', return_value=self.hud(40)):
            with self.assertRaises(TaskDisabledException) as caught:
                module().approach_distant_tracker(task)
        self.assertIs(error, caught.exception)
        self.assertIn(('up', 's'), task.events)

    def test_near_or_unreadable_target_returns_world_without_flight(self):
        for vector in (self.vector(20), None):
            with self.subTest(vector=vector):
                task = FlightTask()
                with patch('src.task.gathering.tracked_flight.read_map_relative', return_value=vector):
                    self.assertFalse(module().approach_distant_tracker(task))
                self.assertEqual('world', task.state)
                self.assertFalse(any(e[:2] == ('key', 't') for e in task.events))

    def test_short_flights_release_and_check_relative_progress_and_settling(self):
        task = FlightTask()
        views = [self.hud(d) for d in (40, 40, 40, 40, 32, 32, 32, 32, 18, 18)]
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', side_effect=views):
            self.assertTrue(module().approach_distant_tracker(task))
        self.assertEqual('world', task.state)
        self.assertEqual(2, sum(e[:2] == ('key', 't') for e in task.events))
        self.assertEqual(2, sum(e[:2] == ('key', 'space') for e in task.events))
        self.assertEqual(2, sum(e[0] == 'attack' for e in task.events))
        self.assertIn(('up', 't'), task.events)
        self.assertIn(('mouse_up', {'key': 'left'}), task.events)
        self.assertFalse(any(e[:2] == ('key', 'm') for e in task.events))

    def test_stall_or_unsettled_flight_is_not_success(self):
        for distances in ((40, 40), (32, 28, 30, 26, 28, 24)):
            with self.subTest(distances=distances):
                task = FlightTask()
                with patch('src.task.gathering.minimap_tracking.read_minimap_tracking',
                           side_effect=[self.hud(d) for d in (40, 40, 40, 40) + distances]):
                    with self.assertRaises(RuntimeError):
                        module().approach_distant_tracker(task)
                self.assertEqual('world', task.state)
                self.assertEqual(1, sum(e[:2] == ('key', 't') for e in task.events))

    def test_not_equipped_falls_back_without_takeoff(self):
        task = FlightTask()
        task.equipped = False
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', return_value=self.hud(40)):
            self.assertFalse(module().approach_distant_tracker(task))
        self.assertEqual('world', task.state)
        self.assertFalse(any(e[:2] == ('key', 't') for e in task.events))

    def test_cancel_propagates_same_exception_and_releases_inputs(self):
        task = FlightTask()
        task.error = TaskDisabledException('cancel')
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', return_value=self.hud(40)):
            with self.assertRaises(TaskDisabledException) as caught:
                module().approach_distant_tracker(task)
        self.assertIs(task.error, caught.exception)
        self.assertIn(('up', 'space'), task.events)

    def test_unknown_map_is_not_blindly_closed(self):
        task = FlightTask()
        task.ocr = lambda **kwargs: []
        with self.assertRaises(RuntimeError):
            module().approach_distant_tracker(task)
        self.assertFalse(any(e[:2] == ('key', 'esc') for e in task.events))
        self.assertEqual([3], [e[1] for e in task.events if e[0] == 'wait'])

    def test_open_and_close_wait_through_unknown_transition_without_extra_keys(self):
        class TransitionTask(FlightTask):
            def __init__(self):
                super().__init__()
                self.pending = deque()

            def send_key(self, key, **kwargs):
                super().send_key(key, **kwargs)
                if key in ('m', 'esc'):
                    destination = self.state
                    self.state = 'unknown'
                    self.pending = deque(('unknown', 'unknown', destination))

            def next_frame(self):
                if self.pending:
                    self.state = self.pending.popleft()
                    self.events.append(('observed', self.state))
                return self.frame

        task = TransitionTask()
        with patch('src.task.gathering.tracked_flight.read_map_relative', return_value=self.vector(20)):
            self.assertFalse(module().approach_distant_tracker(task))
        self.assertEqual('world', task.state)
        self.assertEqual(['m', 'esc'], [e[1] for e in task.events if e[0] == 'key'])
        self.assertEqual(4, task.events.count(('observed', 'unknown')))

    def test_three_verified_map_layers_are_closed_then_world_is_observed(self):
        task = FlightTask()
        task.map_layers = 3
        with patch('src.task.gathering.tracked_flight.read_map_relative', return_value=self.vector(20)):
            self.assertFalse(module().approach_distant_tracker(task))
        self.assertEqual('world', task.state)
        self.assertEqual(3, sum(e[:2] == ('key', 'esc') for e in task.events))

    def test_cancel_during_map_observation_does_not_send_extra_escape(self):
        task = FlightTask()
        error = TaskDisabledException('stop map')
        with patch('src.task.gathering.tracked_flight.read_map_relative', side_effect=error):
            with self.assertRaises(TaskDisabledException) as caught:
                module().approach_distant_tracker(task)
        self.assertIs(error, caught.exception)
        self.assertFalse(any(e[:2] == ('key', 'esc') for e in task.events))
        self.assertIn(('up', 't'), task.events)

    def test_cancel_during_map_recovery_takes_precedence_over_read_error(self):
        task = FlightTask()
        error = TaskDisabledException('cancel recovery')
        original_key = task.send_key
        def send_key(key, **kwargs):
            if key == 'esc':
                raise error
            return original_key(key, **kwargs)
        task.send_key = send_key
        with patch('src.task.gathering.tracked_flight.read_map_relative',
                   side_effect=ValueError('bad read')):
            with self.assertRaises(TaskDisabledException) as caught:
                module().approach_distant_tracker(task)
        self.assertIs(error, caught.exception)
        self.assertIn(('up', 't'), task.events)

    def test_confirmed_near_minimap_skips_large_map_and_flight(self):
        from src.task.gathering.minimap_tracking import TrackingObservation
        task = FlightTask()
        close = TrackingObservation((128., 124.), (143., 124.), 0., .99)
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', return_value=close), \
                patch('src.task.gathering.tracked_flight.read_map_relative') as map_read:
            self.assertFalse(module().approach_distant_tracker(task))
        map_read.assert_not_called()
        self.assertEqual('world', task.state)
        self.assertFalse(any(event[0] == 'key' for event in task.events))

    def test_real_panned_maps_give_same_frame_relative_vector(self):
        root = Path(__file__).resolve().parents[1]
        for name, expected in (
                ('scarletthorn-map-tracking-panned.png', (-94.43, 81.31)),
                ('scarletthorn-map-tracking-basket-independent-1080.png', (84.35, -6.70)),
                ('scarletthorn-map-tracking-selected-1080.png', (-114.19, 26.76))):
            with self.subTest(name=name):
                task = FeatureTask()
                task.frame = cv2.imread(str(root / 'tests/images/gathering' / name))
                vector = module().read_map_relative(task, task.frame)
                self.assertIsNotNone(vector)
                self.assertAlmostEqual(expected[0], vector.delta[0], delta=2)
                self.assertAlmostEqual(expected[1], vector.delta[1], delta=2)

    def test_real_world_or_map_without_cart_has_no_vector(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('scarletthorn-world-720.png', 'scarletthorn-map-720.png'):
            task = FeatureTask()
            task.frame = cv2.imread(str(root / 'tests/images/gathering' / name))
            self.assertIsNone(module().read_map_relative(task, task.frame))

    def test_plain_map_source_and_independent_capture_supply_relative_vectors(self):
        root = Path(__file__).resolve().parents[1]
        for path, delta in (
                ('ok_templates/scarletthorn-map-tracking-plain-local-1080.png', (48.50, -23.91)),
                ('tests/images/gathering/scarletthorn-map-tracking-plain-independent-1080.png',
                 (41.87, -28.32))):
            with self.subTest(path=path):
                task = FeatureTask()
                task.frame = cv2.imread(str(root / path))
                self.assertIsNotNone(task.frame)
                vector = module().read_map_relative(task, task.frame)
                self.assertIsNotNone(vector)
                self.assertAlmostEqual(delta[0], vector.delta[0], delta=2)
                self.assertAlmostEqual(delta[1], vector.delta[1], delta=2)

    def test_real_yellow_terrain_does_not_create_five_extra_player_arrows(self):
        task = FeatureTask()
        root = Path(__file__).resolve().parents[1]
        task.frame = cv2.imread(str(root / 'tests/images/gathering/'
                                   'scarletthorn-map-relative-yellow-terrain-1080.png'))
        self.assertIsNotNone(task.frame)
        self.assertFalse(task.frame[1026:1080].any(), 'Account watermark strip must stay redacted')
        vector = module().read_map_relative(task, task.frame)
        self.assertIsNotNone(vector)
        self.assertAlmostEqual(911.5, vector.player[0], delta=2)
        self.assertAlmostEqual(564.5, vector.player[1], delta=2)
        self.assertAlmostEqual(48.5, vector.delta[0], delta=2)
        self.assertAlmostEqual(-24.5, vector.delta[1], delta=2)

    def test_two_real_bright_arrows_are_rejected_instead_of_selecting_nearest(self):
        task = FeatureTask()
        root = Path(__file__).resolve().parents[1]
        frame = cv2.imread(str(root / 'tests/images/gathering/'
                              'scarletthorn-map-relative-yellow-terrain-1080.png'))
        self.assertIsNotNone(frame)
        task.frame = frame.copy()
        # Duplicate real arrow pixels in memory, never author a synthetic asset.
        task.frame[300:365, 600:665] = frame[532:597, 875:940]
        from src.task.gathering.route_task import find_tracking_marker
        self.assertIsNotNone(find_tracking_marker(task, frame=task.frame))
        self.assertIsNone(module().read_map_relative(task, task.frame))


if __name__ == '__main__':
    unittest.main()
