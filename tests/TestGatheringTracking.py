from importlib import import_module, util
from pathlib import Path
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from ok import Box
from src.task.gathering.navigation import Point
from tests.TestGatheringMapVision import FeatureTask as SingleFeatureTask


class FeatureTask(SingleFeatureTask):
    def find_feature(self, name, *, frame, **kwargs):
        return self.features.find_feature(frame, name, **kwargs)


class FakeTrackingTask:
    def __init__(self, *, cart=True, title='红针晶簇富集区域', prompt=True, anchor=True, closer=False):
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.cart = Box(1000 / 1.5, 500 / 1.5, 40 / 1.5, 40 / 1.5, .95) if cart else None
        self.anchor = (Box(700, 600, 200, 150, .95), (720, 810)) if anchor else None
        self.title = title
        self.prompt = prompt
        self.closer = closer
        self.phase = 'map'
        self.events = []

    def find_one(self, name, **kwargs):
        assert name in ('scarletthorn_map_tracking', 'scarletthorn_map_tracking_selected',
                        'scarletthorn_map_tracking_core',
                        'scarletthorn_map_tracking_selected_1080',
                        'scarletthorn_map_tracking_basket_1080', 'scarletthorn_map_tracking_plain_1080')
        assert kwargs['frame'].shape == (720, 1280, 3)
        assert kwargs['threshold'] == .85
        return self.cart

    def find_feature(self, name, **kwargs):
        cart = self.find_one(name, **kwargs)
        return [cart] if cart is not None else []

    def route_anchor(self, frame):
        return self.anchor

    def map_registration(self, frame):
        anchor, origin = self.anchor
        return SimpleNamespace(to_reference=lambda point: (
            point[0] - anchor.x + origin[0], point[1] - anchor.y + origin[1]))

    def prepare_input(self):
        self.events.append('prepare')

    def click_relative(self, x, y, **kwargs):
        assert self.events[-1] == 'prepare'
        self.events.append(('click', x, y))
        if self.phase == 'map':
            self.phase = 'panel'
        elif self.phase == 'panel':
            self.phase = 'popup' if self.prompt else 'world'
        elif self.phase == 'popup':
            self.phase = 'closer' if self.closer else 'world'
        elif self.phase == 'closer':
            self.phase = 'world'

    def next_frame(self):
        return self.frame

    def sleep(self, timeout):
        pass

    def ocr(self, *, frame, box):
        if self.phase == 'panel':
            return [Box(1400, 50, 360, 60, name=self.title),
                    Box(1450, 950, 240, 60, name='前往')]
        if self.phase == 'popup':
            return [Box(500, 400, 900, 60, name='是否快速旅行至附近信标并追踪目标'),
                    Box(600, 700, 200, 60, name='取消'),
                    Box(1050, 700, 200, 60, name='确认')]
        if self.phase == 'closer':
            return [Box(450, 400, 1000, 60, name='当前位置更接近目标点，是否确认使用快速旅行'),
                    Box(600, 700, 200, 60, name='取消'),
                    Box(1050, 700, 200, 60, name='确认')]
        return []

    def in_team_and_world(self):
        return self.phase == 'world'

    def wait_in_team_and_world(self, time_out):
        self.events.append(('wait', time_out))
        return self.phase == 'world'


class TestGatheringTracking(unittest.TestCase):
    def test_plain_cart_matches_one_position_on_an_independent_real_map(self):
        task = FeatureTask()
        root = Path(__file__).resolve().parents[1]
        task.frame = cv2.imread(str(root / 'tests/images/gathering/'
                                   'scarletthorn-map-tracking-plain-independent-1080.png'))
        self.assertIsNotNone(task.frame)
        marker = import_module('src.task.gathering.route_task').find_tracking_marker(task)
        self.assertIsNotNone(marker)
        self.assertAlmostEqual(960, marker.x + marker.width / 2, delta=1)
        self.assertAlmostEqual(540, marker.y + marker.height / 2, delta=1)
        self.assertGreaterEqual(marker.confidence, .85)
        matches = task.find_feature('scarletthorn_map_tracking_plain_1080', threshold=.85,
                                    frame=task.frame, box=Box(96, 108, 1728, 918))
        self.assertEqual(1, len(matches))

    def test_plain_cart_does_not_turn_the_adjacent_beacon_into_a_target(self):
        task = FeatureTask()
        root = Path(__file__).resolve().parents[1]
        task.frame = cv2.imread(str(root / 'tests/images/gathering/'
                                   'scarletthorn-map-tracking-plain-independent-1080.png'))
        self.assertIsNotNone(task.frame)
        matches = task.find_feature('scarletthorn_map_tracking_plain_1080', threshold=.85,
                                    frame=task.frame, box=Box(850, 510, 44, 75))
        self.assertEqual([], matches)
        task.frame[510:580, 935:990] = 0
        self.assertIsNone(import_module('src.task.gathering.route_task').find_tracking_marker(task))

    def test_two_plain_cart_bodies_are_rejected(self):
        task = FeatureTask()
        root = Path(__file__).resolve().parents[1]
        frame = cv2.imread(str(root / 'ok_templates/scarletthorn-map-tracking-plain-local-1080.png'))
        self.assertIsNotNone(frame)
        task.frame = frame.copy()
        task.frame[700:748, 1100:1140] = frame[522:570, 940:980]
        with self.assertRaisesRegex(RuntimeError, '多个.*富集区标记'):
            import_module('src.task.gathering.route_task').find_tracking_marker(task)

    def test_bare_basket_uses_the_selection_circle_as_its_reference_center(self):
        task = FeatureTask()
        root = Path(__file__).resolve().parents[1]
        path = root / 'ok_templates/scarletthorn-map-tracking-basket-1080.png'
        task.frame = cv2.imread(str(path))
        self.assertIsNotNone(task.frame)
        marker = import_module('src.task.gathering.route_task').find_tracking_marker(task)
        self.assertIsNotNone(marker)
        self.assertGreaterEqual(marker.confidence, .85)
        self.assertAlmostEqual(960, marker.x + marker.width / 2, delta=1)
        self.assertAlmostEqual(540, marker.y + marker.height / 2, delta=1)

    def test_bare_basket_matches_an_independent_real_1080_capture(self):
        task = FeatureTask()
        path = Path(__file__).resolve().parent / 'images/gathering/scarletthorn-map-tracking-basket-independent-1080.png'
        task.frame = cv2.imread(str(path))
        self.assertIsNotNone(task.frame)
        marker = import_module('src.task.gathering.route_task').find_tracking_marker(task)
        self.assertIsNotNone(marker)
        self.assertGreaterEqual(marker.confidence, .85)
        self.assertAlmostEqual(960, marker.x + marker.width / 2, delta=2)
        self.assertAlmostEqual(540, marker.y + marker.height / 2, delta=2)

    def test_two_native_basket_bodies_are_rejected_after_center_calibration(self):
        task = FeatureTask()
        root = Path(__file__).resolve().parents[1]
        original = cv2.imread(str(root / 'ok_templates/scarletthorn-map-tracking-basket-1080.png'))
        self.assertIsNotNone(original)
        task.frame = original.copy()
        task.frame[700:740, 1100:1150] = original[528:568, 935:985]
        matches = task.find_feature('scarletthorn_map_tracking_basket_1080', threshold=.85,
                                    frame=task.frame, box=Box(96, 108, 1728, 918))
        self.assertGreaterEqual(len(matches), 2)
        with self.assertRaisesRegex(RuntimeError, '多个.*富集区标记'):
            import_module('src.task.gathering.route_task').find_tracking_marker(task)

    def test_tracking_marker_and_terrain_anchor_use_one_capture(self):
        class ChangingFrameTask(FakeTrackingTask):
            frame_reads = 0
            def __getattribute__(self, name):
                if name == 'frame':
                    value = object.__getattribute__(self, 'frame_reads') + 1
                    self.frame_reads = value
                    return np.full((720, 1280, 3), value, dtype=np.uint8)
                return super().__getattribute__(name)
            def find_feature(self, name, **kwargs):
                self.marker_frame = int(kwargs['frame'][0, 0, 0])
                return super().find_feature(name, **kwargs)
            def route_anchor(self, frame):
                self.anchor_frame = int(frame[0, 0, 0])
                return self.anchor
        task = ChangingFrameTask()
        import_module('src.task.gathering.route_task').select_tracked_scarletthorn(task)
        self.assertEqual(task.marker_frame, task.anchor_frame)

    def test_native_1080_selected_marker_matches_an_independent_real_capture(self):
        task = FeatureTask()
        path = Path(__file__).resolve().parent / 'images/gathering/scarletthorn-map-tracking-selected-1080.png'
        task.frame = cv2.imread(str(path))
        self.assertIsNotNone(task.frame)
        self.assertEqual((1080, 1920, 3), task.frame.shape)
        marker = import_module('src.task.gathering.route_task').find_tracking_marker(task)
        self.assertIsNotNone(marker)
        self.assertGreaterEqual(marker.confidence, .85)
        self.assertAlmostEqual(959, marker.x + marker.width / 2, delta=2)
        self.assertAlmostEqual(539, marker.y + marker.height / 2, delta=2)

    def test_legacy_selected_capture_still_matches_at_720_and_1080(self):
        root = Path(__file__).resolve().parents[1]
        original = cv2.imread(str(root / 'ok_templates/scarletthorn-map-tracking-selected.png'))
        self.assertIsNotNone(original)
        task = FeatureTask()
        for scale in (1, 1.5):
            with self.subTest(scale=scale):
                task.frame = original if scale == 1 else cv2.resize(
                    original, (1920, 1080), interpolation=cv2.INTER_CUBIC)
                marker = import_module('src.task.gathering.route_task').find_tracking_marker(task)
                self.assertIsNotNone(marker)
                self.assertGreaterEqual(marker.confidence, .85)
                self.assertAlmostEqual(960, marker.x + marker.width / 2, delta=3)
                self.assertAlmostEqual(540, marker.y + marker.height / 2, delta=3)

    def test_two_native_1080_selected_markers_are_rejected(self):
        task = FeatureTask()
        path = Path(__file__).resolve().parent / 'images/gathering/scarletthorn-map-tracking-selected-1080.png'
        original = cv2.imread(str(path))
        self.assertIsNotNone(original)
        task.frame = original.copy()
        # Duplicate real icon pixels in memory; do not export an invented asset.
        task.frame[700:762, 1100:1172] = original[508:570, 923:995]
        matches = task.find_feature('scarletthorn_map_tracking_selected_1080', threshold=.85,
                                    frame=task.frame, box=Box(96, 108, 1728, 918))
        self.assertGreaterEqual(len(matches), 2)
        with self.assertRaisesRegex(RuntimeError, '多个.*标记'):
            import_module('src.task.gathering.route_task').find_tracking_marker(task)

    def test_two_real_matches_of_the_same_cart_template_are_rejected(self):
        root = Path(__file__).resolve().parents[1]
        original = cv2.imread(str(root / 'ok_templates/scarletthorn-map-tracking.png'))
        self.assertIsNotNone(original)
        task = FeatureTask()
        task.frame = original.copy()
        # Only this in-memory test frame is altered; exported assets stay real.
        task.frame[400:434, 800:839] = original[336:370, 679:718]
        matches = task.find_feature('scarletthorn_map_tracking', threshold=.85,
                                    frame=task.frame, box=Box(64, 72, 1152, 612))
        self.assertGreaterEqual(len(matches), 2)
        with self.assertRaisesRegex(RuntimeError, '多个.*富集区标记'):
            import_module('src.task.gathering.route_task').find_tracking_marker(task)

    def test_changed_tracking_circle_keeps_the_original_cart_center(self):
        task = FeatureTask()
        path = Path(__file__).resolve().parent / 'images/gathering/scarletthorn-map-tracking-circle.png'
        task.frame = cv2.imread(str(path))
        self.assertIsNotNone(task.frame)
        marker = import_module('src.task.gathering.route_task').find_tracking_marker(task)
        self.assertIsNotNone(marker)
        self.assertGreaterEqual(marker.confidence, .85)
        self.assertAlmostEqual(1037.25, marker.x + marker.width / 2, delta=1)
        self.assertAlmostEqual(526.5, marker.y + marker.height / 2, delta=1)

    def test_non_cart_maps_and_world_do_not_match_tracking_marker(self):
        root = Path(__file__).resolve().parents[1]
        paths = [root / 'ok_templates/scarletthorn-map-start.png']
        paths += [root / 'tests/images/gathering' / name for name in (
            'scarletthorn-map-selected.png', 'scarletthorn-world-720.png',
            'scarletthorn-map-720.png')]
        task = FeatureTask()
        for path in paths:
            with self.subTest(name=path.name):
                task.frame = cv2.imread(str(path))
                self.assertIsNotNone(task.frame)
                self.assertIsNone(import_module('src.task.gathering.route_task').find_tracking_marker(task))

    def test_native_match_preserves_confidence_in_real_panned_map(self):
        module = import_module('src.task.gathering.route_task')
        helper = getattr(module, 'find_tracking_marker', None)
        self.assertTrue(callable(helper), 'Native marker matching helper is not implemented')
        task = FeatureTask()
        path = Path(__file__).resolve().parent / 'images/gathering/scarletthorn-map-tracking-panned.png'
        task.frame = cv2.imread(str(path))
        self.assertIsNotNone(task.frame)
        marker = helper(task)
        self.assertIsNotNone(marker)
        self.assertGreaterEqual(marker.confidence, .85)
        self.assertAlmostEqual(863.25, marker.x + marker.width / 2, delta=1)
        self.assertAlmostEqual(624, marker.y + marker.height / 2, delta=1)

    def test_missing_tracking_marker_tries_automatic_tracking_without_western_fallback(self):
        from src.task.gathering.route_task import Task
        task = FakeTrackingTask(cart=False)
        task.config = {'Western camp route': False}
        task.select_start_beacon = lambda: task.events.append('west')
        task.open_scarletthorn_tracking_from_bag = lambda: task.events.append('auto-bag')
        with self.assertRaisesRegex(RuntimeError, '富集区标记'):
            Task.choose_destination(task)
        self.assertEqual(['auto-bag'], task.events)

    def test_default_route_selects_its_material_even_if_another_resource_was_tracked(self):
        from src.task.gathering.route_task import Task
        task = FakeTrackingTask(title='植珀富集区域')
        task.config = {'Western camp route': False}
        def select_own_material():
            task.events.append('auto-bag')
            task.title = '红针晶簇富集区域'
        task.open_scarletthorn_tracking_from_bag = select_own_material
        self.assertEqual(Point(1040, 730), Task.choose_destination(task))
        self.assertEqual('auto-bag', task.events[0])

    def test_repeat_travel_handles_the_second_closer_location_confirmation(self):
        task = FakeTrackingTask(closer=True)
        self.assertEqual(Point(1040, 730), self.select(task))
        self.assertEqual(4, len(self.clicks(task)))
        self.assertEqual('world', task.phase)

    def select(self, task):
        self.assertIsNotNone(util.find_spec('src.task.gathering.route_task'))
        return import_module('src.task.gathering.route_task').select_tracked_scarletthorn(task)

    def clicks(self, task):
        return [event for event in task.events if isinstance(event, tuple) and event[0] == 'click']

    def test_missing_cart_does_not_click_or_require_anchor(self):
        task = FakeTrackingTask(cart=False, anchor=False)
        self.assertIsNone(self.select(task))
        self.assertEqual([], task.events)

    def test_wrong_panel_identity_never_clicks_travel(self):
        task = FakeTrackingTask(title='植珀富集区域')
        with self.assertRaisesRegex(RuntimeError, '红针晶簇|identity|title'):
            self.select(task)
        self.assertEqual(1, len(self.clicks(task)))

    def test_prompt_selects_only_confirm_and_returns_reference_point(self):
        task = FakeTrackingTask(prompt=True)
        self.assertEqual(Point(1040, 730), self.select(task))
        clicks = self.clicks(task)
        self.assertEqual(3, len(clicks))
        self.assertAlmostEqual(1020 / 1920, clicks[0][1])
        self.assertAlmostEqual(520 / 1080, clicks[0][2])
        self.assertAlmostEqual(1150 / 1920, clicks[2][1])
        self.assertIn(('wait', 45), task.events)

    def test_saved_no_prompt_preference_does_not_click_again(self):
        task = FakeTrackingTask(prompt=False)
        self.assertEqual(Point(1040, 730), self.select(task))
        self.assertEqual(2, len(self.clicks(task)))

    def test_missing_anchor_and_outside_cart_stop_before_clicking(self):
        for task in (FakeTrackingTask(anchor=False), FakeTrackingTask()):
            if task.anchor is not None:
                task.cart = Box(1810 / 1.5, 500 / 1.5, 40 / 1.5, 40 / 1.5, .95)
            with self.subTest(anchor=task.anchor), self.assertRaises(RuntimeError):
                self.select(task)
            self.assertEqual([], self.clicks(task))

    def test_two_template_states_for_different_markers_are_rejected(self):
        task = FakeTrackingTask()
        task.find_one = lambda name, **kwargs: (task.cart if name == 'scarletthorn_map_tracking'
                                               else Box(1200 / 1.5, 500 / 1.5,
                                                        40 / 1.5, 40 / 1.5, .95))
        with self.assertRaisesRegex(RuntimeError, '多个.*富集区标记'):
            self.select(task)
        self.assertEqual([], self.clicks(task))


if __name__ == '__main__':
    unittest.main()
