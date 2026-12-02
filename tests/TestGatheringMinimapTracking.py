"""Real minimap recognition and bounded navigation without a game runtime."""

import importlib
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ok import TaskDisabledException
from ok.feature.FeatureSet import FeatureSet


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/images/gathering'


class FakeTask:
    def __init__(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.events = []
        self.executor = SimpleNamespace(interaction=SimpleNamespace(
            send_key_up=lambda key: self.events.append(('up', key))))

    def prepare_input(self):
        self.events.append(('prepare',))

    def in_team_and_world(self):
        return True

    def defend_if_needed(self):
        return False

    def next_frame(self):
        pass

    def sleep(self, duration):
        pass

    def send_key(self, key, **kwargs):
        self.events.append(('key', key, kwargs['down_time']))


class TestGatheringMinimapTracking(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module('src.task.gathering.minimap_tracking')
        except ModuleNotFoundError as error:
            if error.name != 'src.task.gathering.minimap_tracking':
                raise
            self.fail('Minimap tracking is missing: implement approach_tracked_area(task).')

    def frame(self, name):
        frame = cv2.imread(str(FIXTURES / name))
        self.assertIsNotNone(frame)
        return frame

    def vision_task(self):
        features = FeatureSet(False, None, .002, .002,
                              template_folder=str(ROOT / 'assets/templates'))
        return SimpleNamespace(find_feature=lambda name, *, frame, **kwargs:
                               features.find_feature(frame, name, **kwargs))

    def observation(self, delta, heading=0):
        return self.module().TrackingObservation((128., 124.),
            (128. + delta[0], 124. + delta[1]), heading, .99)

    def test_real_cart_and_center_arrow_are_read_from_one_world_frame(self):
        module = self.module()
        seen = module.read_minimap_tracking(self.vision_task(),
            self.frame('scarletthorn-daylight-character-platform.png'))
        self.assertTrue(180 <= seen.cart[0] <= 205)
        self.assertTrue(105 <= seen.cart[1] <= 140)
        self.assertLess(np.linalg.norm(np.array(seen.player) - (128, 124)), 15)
        self.assertTrue(20 <= seen.heading <= 80)
        self.assertGreater(seen.distance, 35)

    def test_native_720_capture_keeps_normalized_minimap_coordinates(self):
        module = self.module()
        original = self.frame('scarletthorn-daylight-character-platform.png')
        smaller = cv2.resize(original, (1280, 720), interpolation=cv2.INTER_AREA)
        task = self.vision_task()
        a = module.read_minimap_tracking(task, original)
        b = module.read_minimap_tracking(task, smaller)
        np.testing.assert_allclose(a.cart, b.cart, atol=2)
        np.testing.assert_allclose(a.player, b.player, atol=2)

    def test_untracked_world_inventory_and_map_never_supply_a_minimap_target(self):
        module = self.module()
        for name in ('scarletthorn-world.png', 'scarletthorn-world-720.png',
                     'scarletthorn-inventory-upper.png', 'scarletthorn-map-720.png'):
            with self.subTest(name=name), self.assertRaises(module.MinimapTrackingError):
                module.read_minimap_tracking(self.vision_task(), self.frame(name))

    def test_navigation_primes_camera_direction_then_steps_and_confirms_arrival(self):
        module, task = self.module(), FakeTask()
        views = [self.observation((0, 65)), self.observation((0, 60)),
                 self.observation((0, 16)), self.observation((0, 15))]
        with patch.object(module, 'read_minimap_tracking', side_effect=views):
            seen = module.approach_tracked_area(task)
        self.assertLessEqual(seen.distance, 20)
        self.assertEqual(['w', 'd'], [e[1] for e in task.events if e[0] == 'key'])
        self.assertEqual(set('wasd'), {e[1] for e in task.events if e[0] == 'up'})

    def test_a_static_misdetected_cart_or_stuck_character_cannot_walk_forever(self):
        module, task = self.module(), FakeTask()
        with patch.object(module, 'read_minimap_tracking', return_value=self.observation((65, 0))):
            with self.assertRaises(module.MinimapTrackingError):
                module.approach_tracked_area(task)
        keys = [e for e in task.events if e[0] == 'key']
        self.assertLessEqual(sum(e[2] for e in keys), 8)
        self.assertLess(len(keys), 16)
        self.assertFalse(any(e[1] == 'm' for e in keys))

    def test_one_lateral_detour_recovers_progress_then_confirms_arrival(self):
        module, task = self.module(), FakeTask()
        far = self.observation((65, 0))
        lateral = self.observation((65, 3))
        recovered, near = self.observation((60, 0)), self.observation((15, 0))
        views = [far] * 8 + [lateral, lateral, recovered, near, near]
        with patch.object(module, 'read_minimap_tracking', side_effect=views):
            arrived = module.approach_tracked_area(task)
        keys = [e for e in task.events if e[0] == 'key']
        self.assertLessEqual(arrived.distance, 20)
        self.assertEqual(['w', 'w'] * 3 + ['w', 'a', 'w', 'w'], [e[1] for e in keys])
        self.assertLessEqual(max(e[2] for e in keys[-4:]), .35)

    def test_detour_without_restored_progress_stops_after_one_attempt(self):
        module, task = self.module(), FakeTask()
        with patch.object(module, 'read_minimap_tracking', return_value=self.observation((65, 0))):
            with self.assertRaisesRegex(module.MinimapTrackingError, '绕障.*未能接近'):
                module.approach_tracked_area(task)
        keys = [e for e in task.events if e[0] == 'key']
        self.assertEqual(1, sum(e[1] == 'a' for e in keys))
        self.assertEqual(10, len(keys))
        self.assertEqual(set('wasd'), {e[1] for e in task.events if e[0] == 'up'})

    def test_detour_side_and_retry_follow_the_measured_camera_direction(self):
        module = self.module()
        for heading, side, forward in ((90, 's', 'a'), (180, 'd', 's'), (270, 'w', 'd')):
            with self.subTest(camera_heading=heading):
                task = FakeTask()
                far = self.observation((65, 0), heading)
                recovered = self.observation((60, 0), heading)
                near = self.observation((15, 0), heading)
                views = [far] * 10 + [recovered, near, near]
                with patch.object(module, 'read_minimap_tracking', side_effect=views):
                    module.approach_tracked_area(task)
                keys = [e[1] for e in task.events if e[0] == 'key']
                self.assertEqual(['w', forward] * 3 + ['w', side, 'w', forward], keys)

    def test_recovered_navigation_cannot_start_a_second_detour(self):
        module, task = self.module(), FakeTask()
        far, recovered = self.observation((65, 0)), self.observation((60, 0))
        views = chain([far] * 10 + [recovered], repeat(recovered))
        with patch.object(module, 'read_minimap_tracking', side_effect=views):
            with self.assertRaisesRegex(module.MinimapTrackingError, '再次.*未能接近'):
                module.approach_tracked_area(task)
        keys = [e for e in task.events if e[0] == 'key']
        self.assertEqual(1, sum(e[1] == 'a' for e in keys))

    def test_stalled_but_unstable_cart_does_not_authorize_a_detour(self):
        module, task = self.module(), FakeTask()
        far, shifted = self.observation((65, 0)), self.observation((65, 9))
        with patch.object(module, 'read_minimap_tracking', side_effect=[far] * 6 + [shifted]):
            with self.assertRaisesRegex(module.MinimapTrackingError, '矿车.*不稳定'):
                module.approach_tracked_area(task)
        self.assertEqual(['w', 'w'] * 3, [e[1] for e in task.events if e[0] == 'key'])

    def test_world_loss_after_lateral_step_stops_before_forward_retry(self):
        module, task = self.module(), FakeTask()
        task.in_team_and_world = lambda: len([e for e in task.events if e[0] == 'key']) < 8
        with patch.object(module, 'read_minimap_tracking', return_value=self.observation((65, 0))):
            with self.assertRaisesRegex(module.MinimapTrackingError, '大世界'):
                module.approach_tracked_area(task)
        keys = [e[1] for e in task.events if e[0] == 'key']
        self.assertEqual(['w', 'w'] * 3 + ['w', 'a'], keys)

    def test_detour_consumes_the_existing_total_key_budget(self):
        module, task = self.module(), FakeTask()
        def motion(*args):
            held = sum(e[2] for e in task.events if e[0] == 'key')
            return (-2., 0.) if held <= 17.7 else (0., 0.)
        with patch.object(module, 'read_minimap_tracking', return_value=self.observation((65, 0))), \
                patch.object(module, 'minimap_terrain_motion', side_effect=motion):
            with self.assertRaisesRegex(module.MinimapTrackingError, '上限'):
                module.approach_tracked_area(task)
        held = sum(e[2] for e in task.events if e[0] == 'key')
        self.assertGreater(held, 19.75)
        self.assertLessEqual(held, 20)

    def test_detour_cannot_restart_the_original_elapsed_time_budget(self):
        module, task = self.module(), FakeTask()
        task.clock = 0.
        send = task.send_key
        def timed_send(key, **kwargs):
            send(key, **kwargs)
            task.clock = 91 if key == 'a' else task.clock + 10
        task.send_key = timed_send
        with patch.object(module, 'monotonic', side_effect=lambda: task.clock), \
                patch.object(module, 'read_minimap_tracking', return_value=self.observation((65, 0))):
            with self.assertRaisesRegex(module.MinimapTrackingError, '时间上限'):
                module.approach_tracked_area(task)
        keys = [e[1] for e in task.events if e[0] == 'key']
        self.assertEqual(['w', 'w'] * 3 + ['w', 'a'], keys)

    def test_cancel_during_detour_is_not_converted_to_another_route(self):
        module, task = self.module(), FakeTask()
        stopped = TaskDisabledException('stopped')
        send = task.send_key
        def interrupt_side_step(key, **kwargs):
            send(key, **kwargs)
            if key == 'a':
                raise stopped
        task.send_key = interrupt_side_step
        with patch.object(module, 'read_minimap_tracking', return_value=self.observation((65, 0))):
            with self.assertRaises(TaskDisabledException) as caught:
                module.approach_tracked_area(task)
        self.assertIs(stopped, caught.exception)
        self.assertEqual('a', [e[1] for e in task.events if e[0] == 'key'][-1])
        self.assertEqual(set('wasd'), {e[1] for e in task.events if e[0] == 'up'})

    def test_missing_target_stops_before_any_movement(self):
        module, task = self.module(), FakeTask()
        with patch.object(module, 'read_minimap_tracking',
                          side_effect=module.MinimapTrackingError('标记无法确认')):
            with self.assertRaises(module.MinimapTrackingError):
                module.approach_tracked_area(task)
        self.assertFalse(any(e[0] == 'key' for e in task.events))

    def test_transient_missing_marker_is_reobserved_without_moving(self):
        module, task = self.module(), FakeTask()
        close = self.observation((15, 0))
        with patch.object(module, 'read_minimap_tracking', side_effect=[
                module.MinimapTrackingError('动画帧未确认'), close, close]):
            arrived = module.approach_tracked_area(task)
        self.assertLessEqual(arrived.distance, 20)
        self.assertFalse(any(e[0] == 'key' for e in task.events))

    def test_pinned_edge_marker_uses_real_terrain_progress_instead_of_distance_alone(self):
        module = self.module()
        self.assertTrue(callable(getattr(module, 'minimap_terrain_motion', None)))
        far, near = self.observation((65, 0)), self.observation((15, 0))
        for offset in ((0, 0), (-30, 0)):
            with self.subTest(offset=offset):
                task = FakeTask()
                views = [far] * 10 + [near, near]
                with patch.object(module, 'read_minimap_tracking', side_effect=views), \
                        patch.object(module, 'minimap_terrain_motion', return_value=(-2., 0.)):
                    arrived = module.approach_tracked_area(task, offset=offset)
                self.assertLessEqual(arrived.distance, 20)
                self.assertGreater(len([e for e in task.events if e[0] == 'key']), 6)

    def test_edge_navigation_still_has_a_shared_total_key_budget(self):
        module, task = self.module(), FakeTask()
        with patch.object(module, 'read_minimap_tracking', return_value=self.observation((65, 0))), \
                patch.object(module, 'minimap_terrain_motion', return_value=(-2., 0.)):
            with self.assertRaises(module.MinimapTrackingError):
                module.approach_tracked_area(task)
        held = sum(event[2] for event in task.events if event[0] == 'key')
        self.assertGreater(held, 10)
        self.assertLessEqual(held, 20)

    def test_edge_terrain_moving_away_from_target_does_not_count_as_progress(self):
        module, task = self.module(), FakeTask()
        with patch.object(module, 'read_minimap_tracking', return_value=self.observation((65, 0))), \
                patch.object(module, 'minimap_terrain_motion', return_value=(2., 0.)):
            with self.assertRaises(module.MinimapTrackingError):
                module.approach_tracked_area(task)
        self.assertLess(sum(e[2] for e in task.events if e[0] == 'key'), 4)

    def test_minimap_cart_is_recognized_in_independent_real_step_captures(self):
        module = self.module()
        for name in ('scarletthorn-minimap-before-step.png', 'scarletthorn-minimap-after-step.png'):
            with self.subTest(name=name):
                canvas = np.zeros((1080, 1920, 3), np.uint8)
                canvas[20:225, 20:235] = self.frame(name)
                seen = module.read_minimap_tracking(self.vision_task(), canvas)
                self.assertGreaterEqual(seen.confidence, .85)

    def test_real_minimap_terrain_translation_is_distinct_from_a_stationary_frame(self):
        module = self.module()
        self.assertTrue(callable(getattr(module, 'minimap_terrain_motion', None)))
        frames = []
        for name in ('scarletthorn-minimap-before-step.png', 'scarletthorn-minimap-after-step.png'):
            crop = self.frame(name)
            canvas = np.zeros((1080, 1920, 3), np.uint8)
            canvas[20:225, 20:235] = crop
            frames.append(canvas)
        moved = module.minimap_terrain_motion(*frames, (115, 140))
        self.assertIsNotNone(moved)
        np.testing.assert_allclose(moved, (2.45, -3.33), atol=.6)
        still = module.minimap_terrain_motion(frames[0], frames[0], (115, 140))
        self.assertIsNotNone(still)
        self.assertLess(np.linalg.norm(still), .2)

    def test_a_marker_jump_during_the_forward_probe_stops_before_the_main_step(self):
        module, task = self.module(), FakeTask()
        far, jumped = self.observation((65, 0)), self.observation((-65, 0))
        with patch.object(module, 'read_minimap_tracking', side_effect=[far, jumped, jumped]):
            with self.assertRaises(module.MinimapTrackingError):
                module.approach_tracked_area(task)
        self.assertEqual(['w'], [e[1] for e in task.events if e[0] == 'key'])

    def test_combat_failure_and_user_cancel_propagate_without_navigation_fallback(self):
        module = self.module()
        for failure in (RuntimeError('角色倒下'), TaskDisabledException('stopped')):
            with self.subTest(error=type(failure)):
                task = FakeTask()
                def fail():
                    raise failure
                task.defend_if_needed = fail
                with self.assertRaises(type(failure)) as caught:
                    module.approach_tracked_area(task)
                self.assertIs(failure, caught.exception)
                self.assertFalse(any(e[0] == 'key' for e in task.events))

    def test_interrupted_movement_releases_all_direction_keys(self):
        module, task = self.module(), FakeTask()
        failure = RuntimeError('input interrupted')
        def send(*args, **kwargs):
            raise failure
        task.send_key = send
        with patch.object(module, 'read_minimap_tracking', return_value=self.observation((65, 0))):
            with self.assertRaises(RuntimeError) as caught:
                module.approach_tracked_area(task)
        self.assertIs(failure, caught.exception)
        self.assertEqual(set('wasd'), {e[1] for e in task.events if e[0] == 'up'})

    def test_offset_is_local_to_the_cart_and_is_bounded_before_input(self):
        module, task = self.module(), FakeTask()
        with self.assertRaises(ValueError):
            module.approach_tracked_area(task, offset=(31, 0))
        self.assertEqual([], task.events)
        seen = self.observation((45, 0))
        with patch.object(module, 'read_minimap_tracking', return_value=seen):
            arrived = module.approach_tracked_area(task, offset=(-30, 0))
        self.assertLessEqual(arrived.distance, 20)
        self.assertFalse(any(e[0] == 'key' for e in task.events))


if __name__ == '__main__':
    unittest.main()
