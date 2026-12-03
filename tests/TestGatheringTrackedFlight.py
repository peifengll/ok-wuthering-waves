"""One optional short flight, followed by ground search; no game runtime."""

from types import SimpleNamespace
from itertools import chain, cycle, repeat
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import cv2
from ok import Box, TaskDisabledException
from ok.feature.FeatureSet import FeatureSet

from src.task.gathering import tracked_flight
from src.task.gathering.combat_guard import GatheringCombatEnded
from src.task.gathering.minimap_tracking import TrackingObservation, MinimapTrackingError


class FlightTask:
    def __init__(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.world = True
        self.events = []
        self.equipped = True
        self.flying = False
        self.climbing = False
        self.phase = 'ground'
        self.executor = SimpleNamespace(interaction=SimpleNamespace(
            send_key_up=lambda key: self.events.append(('up', key)),
            mouse_up=lambda **kwargs: self.events.append(('mouse_up', kwargs))))

    def in_team_and_world(self):
        return self.world

    def prepare_input(self):
        self.events.append(('prepare',))

    def send_key(self, key, **kwargs):
        assert next(event for event in reversed(self.events) if event[0] != 'frame') == ('prepare',)
        if key in ('m', 'esc'):
            raise AssertionError('Optional flight must never open/close a map')
        self.events.append(('key', key, kwargs.get('down_time')))
        if key == 't':
            self.flying = True
            self.phase = 'flight'
        elif key == 'space':
            self.flying = False
            self.phase = 'glide'

    def next_frame(self):
        self.events.append(('frame',))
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
        return self.world

    def find_one(self, name, **kwargs):
        if name == 'scarletthorn_flight_equipped':
            return Box(0, 0, 10, 10) if self.equipped else None
        if name == 'scarletthorn_in_flight':
            return Box(0, 0, 10, 10) if self.flying else None
        raise AssertionError(name)

    def heading(self, frame):
        return 0.

    def turn_camera(self, delta):
        self.events.append(('turn', delta))

    def leave_wall_if_climbing(self):
        return self.climbing

    def is_climbing(self):
        return self.climbing

    def mining_attack(self, duration, after_sleep):
        self.events.append(('attack', duration, after_sleep))
        self.phase = 'landed'

    def defend_if_needed(self):
        return False

    def log_info(self, text):
        self.events.append(('log', text))


class TestGatheringTrackedFlight(unittest.TestCase):
    def test_nearby_source_bearing_can_start_walk_while_world_icons_overlap(self):
        from src.task.gathering.tracked_flight import approach_distant_tracker
        task = FlightTask()
        task._nearby_source_bearing = 90.
        with patch('src.task.gathering.tracked_flight._rough_target', return_value=None):
            self.assertFalse(approach_distant_tracker(task))
        keys = [e for e in task.events if e[0] == 'key']
        self.assertTrue(any(e[1] == 'd' for e in keys))
        self.assertLessEqual(sum(e[2] for e in keys), 8)
        self.assertNotIn('t', [e[1] for e in keys])

    def hud(self, distance=40, heading=0):
        return TrackingObservation((128., 124.), (128. + distance, 124.), heading, .99)

    def run_flight(self, task, views=None):
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking',
                   side_effect=views if views is not None else [self.hud(), self.hud()]) as reader, \
                patch('src.task.gathering.minimap_tracking.minimap_terrain_motion',
                      side_effect=AssertionError('Flight does not require terrain flow')):
            result = tracked_flight.approach_distant_tracker(task)
        return result, reader.call_count

    def test_far_target_flies_once_and_immediately_returns_after_safe_landing(self):
        task = FlightTask()
        result, reads = self.run_flight(task)
        self.assertTrue(result)
        self.assertEqual(2, reads, 'No cart/direction/distance check is allowed after alignment or landing')
        self.assertEqual(1, sum(e[:2] == ('key', 't') for e in task.events))
        self.assertEqual(1, sum(e[:2] == ('key', 'space') for e in task.events))
        self.assertFalse(task._flight_in_progress)
        self.assertEqual('landed', task.phase)
        self.assertIn(('up', 't'), task.events)
        self.assertIn(('mouse_up', {'key': 'left'}), task.events)
        self.assertAlmostEqual(.08, sum(e[2] for e in task.events
                                        if e[0] == 'key' and e[1] in 'wasd'))

    def test_missing_or_unstable_cart_skips_flight_without_map(self):
        for views in (repeat(MinimapTrackingError('矿车被遮挡')),
                      cycle([self.hud(), TrackingObservation((128., 124.), (128., 164.), 0., .99)])):
            with self.subTest(views=views):
                task = FlightTask()
                result, _ = self.run_flight(task, views)
                self.assertFalse(result)
                self.assertFalse(any(e[0] == 'key' for e in task.events))

    def test_character_turning_does_not_invalidate_a_stable_target_bearing(self):
        task = FlightTask()
        result, reads = self.run_flight(task, [self.hud(heading=345), self.hud(heading=279)])
        self.assertTrue(result)
        self.assertEqual(2, reads)

    def test_real_edge_hud_pair_keeps_bearing_despite_character_turning(self):
        root = Path(__file__).resolve().parents[1]
        frames = []
        for number in (2, 12):
            crop = cv2.imread(str(root / f'tests/images/gathering/scarletthorn-minimap-edge-view-{number:02d}.png'))
            self.assertIsNotNone(crop)
            canvas = np.zeros((1080, 1920, 3), np.uint8)
            canvas[20:225, 20:235] = crop
            frames.append(canvas)
        task = FlightTask()
        source = iter(frames)
        task.next_frame = lambda: setattr(task, 'frame', next(source))
        features = FeatureSet(False, None, .002, .002, template_folder=str(root / 'assets/templates'))
        task.executor.feature_set = features
        task.find_feature = lambda name, *, frame, **kw: features.find_feature(frame, name, **kw)
        target = tracked_flight._rough_target(task)
        self.assertIsNotNone(target)
        self.assertTrue(50 <= target[0] <= 60)
        self.assertTrue(75 <= target[1] <= 90)

    def test_centered_target_needs_no_approach(self):
        for equipped in (True, False):
            with self.subTest(equipped=equipped):
                task = FlightTask()
                task.equipped = equipped
                result, _ = self.run_flight(task, [self.hud(4), self.hud(4)])
                self.assertFalse(result)
                self.assertFalse(any(e[0] == 'key' for e in task.events))

    def test_missing_equipment_reads_target_then_walks_in_camera_relative_direction(self):
        for facing, expected in ((0, 'w'), (90, 'a'), (180, 's'), (270, 'd')):
            with self.subTest(facing=facing):
                task = FlightTask()
                task.equipped = False
                task.heading = lambda _, facing=facing: facing
                result, reads = self.run_flight(task, repeat(self.hud(40)))
                self.assertFalse(result)
                self.assertGreater(reads, 2)
                keys = [e for e in task.events if e[0] == 'key']
                self.assertEqual('w', keys[0][1])  # Expose the current camera's W direction.
                main_steps = [e for e in keys if e[2] > .08]
                self.assertTrue(main_steps)
                self.assertTrue(all(e[1] == expected for e in main_steps))
                self.assertLessEqual(len(keys), 12)
                self.assertGreater(sum(e[2] for e in keys), 8)
                self.assertLessEqual(sum(e[2] for e in keys), 10 + 1e-9)

    def test_middle_distance_marker_can_stay_fixed_while_walking_up_to_ten_seconds(self):
        task = FlightTask()
        task.equipped = False
        result, reads = self.run_flight(task, repeat(self.hud(33.9)))
        self.assertFalse(result)
        self.assertGreater(reads, 2)
        self.assertLessEqual(reads, 10)
        self.assertAlmostEqual(10, sum(e[2] for e in task.events if e[0] == 'key'))
        self.assertFalse(any(e[:2] == ('key', 't') for e in task.events))

    def test_middle_distance_stops_at_the_first_fresh_near_circle(self):
        task = FlightTask()
        task.equipped = False
        views = [self.hud(33.9), self.hud(33.9), self.hud(18), self.hud(18)]
        result, reads = self.run_flight(task, views)
        self.assertFalse(result)
        self.assertEqual(4, reads)
        keys = [e for e in task.events if e[0] == 'key']
        self.assertEqual([.08, 1.46, 1.46], [e[2] for e in keys])
        self.assertAlmostEqual(3, sum(e[2] for e in keys))

    def test_middle_distance_refreshes_bearing_and_logs_forward_direction(self):
        task = FlightTask()
        task.equipped = False
        south = TrackingObservation((128., 124.), (128., 158.), 0., .99)
        views = [self.hud(34), self.hud(34), south, south, self.hud(18), self.hud(18)]
        result, reads = self.run_flight(task, views)
        self.assertFalse(result)
        self.assertEqual(6, reads)
        main = [e[1] for e in task.events if e[0] == 'key' and e[2] > .08]
        self.assertEqual(['w', 'w', 'd', 'd'], main)
        self.assertTrue(any('90.0' in e[1] and 'W前向0.0' in e[1] and '（d）' in e[1]
                            for e in task.events if e[0] == 'log'))

    def test_middle_distance_hands_off_when_ore_appears_between_short_steps(self):
        task = FlightTask()
        task.equipped = False
        with patch('src.task.gathering.ore_vision.find_visible_ore',
                   side_effect=[[], [], [], [Box(700, 500, 90, 180)]]):
            result, _ = self.run_flight(task, repeat(self.hud(34)))
        self.assertFalse(result)
        self.assertEqual([.08, 1.46], [e[2] for e in task.events if e[0] == 'key'])

    def test_stable_edge_direction_continues_without_requiring_distance_progress(self):
        task = FlightTask()
        task.equipped = False
        result, reads = self.run_flight(task, repeat(self.hud(80)))
        self.assertFalse(result)
        held = sum(e[2] for e in task.events if e[0] == 'key')
        self.assertGreaterEqual(held, 15)
        self.assertLessEqual(held, 24 + 1e-9)
        self.assertLessEqual(reads, 14)
        self.assertFalse(any(e[:2] == ('key', 't') for e in task.events))

    def test_equipped_edge_target_leaves_beacon_before_its_only_longer_flight(self):
        task = FlightTask()
        def observe(*args):
            self.assertEqual('ground', task.phase, 'Landing may not require a cart update')
            return self.hud(80)
        result, _ = self.run_flight(task, observe)
        self.assertTrue(result)
        takeoff = next(i for i, e in enumerate(task.events) if e[:2] == ('key', 't'))
        held_before = sum(e[2] for e in task.events[:takeoff]
                          if e[0] == 'key' and e[1] in 'wasd')
        self.assertGreaterEqual(held_before, 10)
        self.assertLessEqual(held_before, 13)
        self.assertEqual(1, sum(e[:2] == ('key', 't') for e in task.events))
        self.assertGreater(max(e[1] for e in task.events if e[0] == 'sleep'), .8)

    def test_edge_cart_still_missing_after_one_short_segment_hands_off_to_search(self):
        task = FlightTask()
        task.equipped = False
        result, reads = self.run_flight(task, chain([self.hud(80), self.hud(80)],
                                       repeat(MinimapTrackingError('矿车仍不可见'))))
        self.assertFalse(result)
        self.assertGreater(reads, 4)
        self.assertLessEqual(reads, 26)
        keys = [e for e in task.events if e[0] == 'key']
        self.assertEqual([.08, 2., 2., .08, 2.], [e[2] for e in keys])
        self.assertTrue(any('仍' in e[1] and '环搜' in e[1] for e in task.events if e[0] == 'log'))

    def test_temporary_marker_miss_resamples_before_further_coarse_walking(self):
        task = FlightTask()
        task.equipped = False
        views = chain([self.hud(80), self.hud(80), MinimapTrackingError('箭头短时抖动')],
                      repeat(self.hud(80, heading=180)))
        result, reads = self.run_flight(task, views)
        self.assertFalse(result)
        held = sum(e[2] for e in task.events if e[0] == 'key')
        self.assertGreater(held, 15)
        self.assertLessEqual(held, 24 + 1e-9)
        self.assertGreater(reads, 4)

    def test_visible_ore_stops_coarse_movement_before_any_step(self):
        task = FlightTask()
        task.equipped = False
        with patch('src.task.gathering.ore_vision.find_visible_ore', return_value=[Box(700, 500, 90, 180)]):
            result, _ = self.run_flight(task, repeat(self.hud(80)))
        self.assertFalse(result)
        self.assertFalse(any(e[0] == 'key' for e in task.events))

    def test_near_but_not_centered_target_walks_before_search(self):
        task = FlightTask()
        result, reads = self.run_flight(task, [self.hud(15), self.hud(15)])
        self.assertFalse(result)
        self.assertEqual(2, reads)
        keys = [e for e in task.events if e[0] == 'key']
        self.assertTrue(keys)
        self.assertTrue(all(e[1] == 'w' for e in keys))
        self.assertAlmostEqual(1, sum(e[2] for e in keys))

    def test_coarse_ground_hands_off_after_leaving_a_wall(self):
        task = FlightTask()
        task.equipped = False
        task.leave_wall_if_climbing = lambda: True
        result, reads = self.run_flight(task, [self.hud(75), self.hud(75)])
        self.assertFalse(result)
        self.assertEqual(2, reads)
        self.assertEqual([('key', 'w', .08)], [e for e in task.events if e[0] == 'key'])

    def test_boundary_return_value_is_not_a_combat_resume_protocol(self):
        task = FlightTask()
        task.defend_if_needed = lambda: True
        result, reads = self.run_flight(task)
        self.assertTrue(result)
        self.assertEqual(2, reads)
        self.assertEqual(1, sum(e[:2] == ('key', 't') for e in task.events))

    def test_target_retries_a_transient_miss_until_two_fresh_bearings_agree(self):
        task = FlightTask()
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking',
                   side_effect=[MinimapTrackingError('brief miss'), self.hud(80), self.hud(80)]) as reader:
            self.assertEqual((0., 80.), tracked_flight._rough_target(task))
        self.assertEqual(3, reader.call_count)

    def test_target_retry_window_is_bounded_when_fake_sleep_does_not_advance_time(self):
        task = FlightTask()
        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking',
                   side_effect=MinimapTrackingError('still missing')) as reader:
            self.assertIsNone(tracked_flight._rough_target(task))
        self.assertGreater(reader.call_count, 2)
        self.assertLessEqual(reader.call_count, 12)
        self.assertLessEqual(sum(e[1] for e in task.events if e[0] == 'sleep'), 2.5)

    def test_target_pair_finishing_after_sampling_deadline_is_not_accepted(self):
        task = FlightTask()
        now = [0.]
        def observe(*args):
            now[0] += 1.4
            return self.hud(80)
        with patch('src.task.gathering.tracked_flight.monotonic', side_effect=lambda: now[0]), \
                patch('src.task.gathering.minimap_tracking.read_minimap_tracking', side_effect=observe):
            self.assertIsNone(tracked_flight._rough_target(task))

    def test_target_retry_does_not_swallow_capture_causes_or_cancellation(self):
        caused = MinimapTrackingError('capture failed')
        caused.__cause__ = ValueError('surface lost')
        for error in (caused, TaskDisabledException('stop sampling')):
            with self.subTest(error=error):
                task = FlightTask()
                with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', side_effect=error):
                    with self.assertRaises(type(error)) as caught:
                        tracked_flight._rough_target(task)
                self.assertIs(error, caught.exception)

    def test_combat_ended_signal_propagates_from_each_ground_action_boundary_and_releases(self):
        for equipped, boundary in ((False, 1), (False, 2), (False, 3), (True, 2)):
            with self.subTest(equipped=equipped, boundary=boundary):
                task = FlightTask()
                task.equipped = equipped
                stopped = GatheringCombatEnded('fight ended; caller must reenter')
                checks = [0]
                def defend():
                    checks[0] += 1
                    if checks[0] == boundary:
                        task.events.append(('combat_ended',))
                        raise stopped
                task.defend_if_needed = defend
                with patch('src.task.gathering.minimap_tracking.read_minimap_tracking',
                           return_value=self.hud()) as reader:
                    with self.assertRaises(GatheringCombatEnded) as caught:
                        tracked_flight.approach_distant_tracker(task)
                self.assertIs(stopped, caught.exception)
                marker = task.events.index(('combat_ended',))
                self.assertFalse(any(e[0] == 'key' for e in task.events[marker:]))
                self.assertLessEqual(reader.call_count, 2)
                self.assertEqual(set(('w', 'a', 's', 'd', 't', 'space')),
                                 {e[1] for e in task.events if e[0] == 'up'})
                self.assertIn(('mouse_up', {'key': 'left'}), task.events)

    def test_reentry_reads_the_current_hud_instead_of_resuming_the_previous_bearing(self):
        task = FlightTask()
        task.equipped = False
        stopped = GatheringCombatEnded('restart from current HUD')
        checks = [0]
        def defend():
            checks[0] += 1
            if checks[0] == 3:
                raise stopped
        task.defend_if_needed = defend
        with self.assertRaises(GatheringCombatEnded):
            self.run_flight(task, repeat(self.hud(80)))
        task.events.clear()
        task.defend_if_needed = lambda: None
        task.heading = lambda _: 180.
        south = TrackingObservation((128., 124.), (128., 204.), 180., .99)
        result, _ = self.run_flight(task, repeat(south))
        self.assertFalse(result)
        self.assertTrue(any(e[0] == 'key' and e[1] == 'a' for e in task.events))
        self.assertTrue(all(e[1] == 'a' for e in task.events if e[0] == 'key' and e[2] > .08))

    def test_slow_noncombat_check_still_exhausts_ground_deadline_before_input(self):
        task = FlightTask()
        now = [0.]
        def defend():
            now[0] += 100
            return False
        task.defend_if_needed = defend
        with patch('src.task.gathering.tracked_flight.monotonic', side_effect=lambda: now[0]):
            self.assertIsNone(tracked_flight._coarse_ground_approach(task, (0., 80.)))
        self.assertFalse(any(e[0] == 'key' for e in task.events))

    def test_source_hint_is_not_used_after_a_combat_ended_signal(self):
        task = FlightTask()
        task._nearby_source_bearing = 90.
        stopped = GatheringCombatEnded('outer layer clears the hint')
        task.defend_if_needed = lambda: (_ for _ in ()).throw(stopped)
        with patch('src.task.gathering.tracked_flight._rough_target', return_value=None) as reader:
            with self.assertRaises(GatheringCombatEnded) as caught:
                tracked_flight.approach_distant_tracker(task)
        self.assertIs(stopped, caught.exception)
        reader.assert_not_called()
        self.assertFalse(any(e[0] == 'key' for e in task.events))

    def test_coarse_ground_cancellation_propagates_and_releases(self):
        task = FlightTask()
        task.equipped = False
        task.heading = lambda _: 270.
        original = task.send_key
        stopped = TaskDisabledException('ground cancel')
        def send_key(key, **kwargs):
            if key == 'd':
                raise stopped
            original(key, **kwargs)
        task.send_key = send_key
        with self.assertRaises(TaskDisabledException) as caught:
            self.run_flight(task, [self.hud(75), self.hud(75)])
        self.assertIs(stopped, caught.exception)
        self.assertIn(('up', 'd'), task.events)
        self.assertFalse(any(e[:2] == ('key', 't') for e in task.events))

    def test_unreadable_heading_skips_flight_only_on_safe_ground(self):
        task = FlightTask()
        task.heading = lambda _: (_ for _ in ()).throw(RuntimeError('朝向未确认'))
        result, _ = self.run_flight(task)
        self.assertFalse(result)
        self.assertFalse(any(e[:2] == ('key', 't') for e in task.events))

    def test_missing_cart_after_takeoff_is_not_read_and_cannot_block_landing(self):
        task = FlightTask()
        result, reads = self.run_flight(task, [self.hud(40), self.hud(40),
                                             MinimapTrackingError('落地后矿车消失')])
        self.assertTrue(result)
        self.assertEqual(2, reads)
        self.assertEqual(1, sum(e[:2] == ('key', 't') for e in task.events))

    def test_no_progress_and_changed_direction_after_flight_are_not_gates(self):
        task = FlightTask()
        result, reads = self.run_flight(task, [self.hud(40), self.hud(40), self.hud(-40)])
        self.assertTrue(result)
        self.assertEqual(2, reads)

    def test_unknown_world_or_climbing_does_not_masquerade_as_safe_skip(self):
        for world, climbing in ((False, False), (True, True)):
            with self.subTest(world=world, climbing=climbing):
                task = FlightTask()
                task.world, task.climbing = world, climbing
                with self.assertRaises(RuntimeError):
                    self.run_flight(task, [MinimapTrackingError('矿车不可见')])
                self.assertFalse(any(e[:2] == ('key', 't') for e in task.events))

    def test_unconfirmed_takeoff_stops_and_releases(self):
        task = FlightTask()
        original = task.find_one
        task.find_one = lambda name, **kw: None if name == 'scarletthorn_in_flight' else original(name, **kw)
        with self.assertRaises(RuntimeError):
            self.run_flight(task)
        self.assertIn(('up', 'space'), task.events)

    def test_landing_requires_restored_controls_and_world(self):
        for failure in ('equipment', 'world'):
            with self.subTest(failure=failure):
                task = FlightTask()
                original = task.mining_attack
                def attack(*args, **kwargs):
                    original(*args, **kwargs)
                    if failure == 'equipment':
                        task.equipped = False
                    else:
                        task.world = False
                task.mining_attack = attack
                with self.assertRaises(RuntimeError):
                    self.run_flight(task)
                self.assertTrue(task._flight_in_progress)

    def test_combat_error_and_cancellation_propagate_unchanged(self):
        for error in (RuntimeError('战斗失败'), TaskDisabledException('stop')):
            with self.subTest(error=error):
                task = FlightTask()
                task.defend_if_needed = lambda: (_ for _ in ()).throw(error)
                with self.assertRaises(type(error)) as caught:
                    self.run_flight(task)
                self.assertIs(error, caught.exception)
                self.assertIn(('up', 'w'), task.events)

    def test_midair_cancellation_releases_without_issuing_more_actions(self):
        task = FlightTask()
        stopped = TaskDisabledException('midair cancel')
        original = task.sleep
        def sleep(seconds):
            if task.phase == 'flight':
                raise stopped
            original(seconds)
        task.sleep = sleep
        with self.assertRaises(TaskDisabledException) as caught:
            self.run_flight(task)
        self.assertIs(stopped, caught.exception)
        self.assertFalse(any(e[:2] == ('key', 'space') for e in task.events))
        self.assertIn(('up', 'space'), task.events)


if __name__ == '__main__':
    unittest.main()
