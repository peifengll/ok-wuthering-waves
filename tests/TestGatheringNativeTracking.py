"""Real panel OCR and explicit UI fakes; no map or game interaction."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import logging
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from ok import Box, TaskDisabledException


def module():
    return import_module('src.task.gathering.native_tracking')


class TrackingTask:
    def __init__(self, *, title='红针晶簇富集区域', button='前往', dialog=None, notice=None):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.title, self.button, self.dialog, self.notice = title, button, dialog, notice
        self.phase = 'panel'
        self.events = []

    def ocr(self, *, frame, box):
        self.events.append(('ocr', box.x, box.y, box.width, box.height))
        if box.y == 140:
            return [Box(450, 300, 1000, 60, name=self.notice)] if self.notice else []
        if self.phase == 'dialog':
            return [Box(500, 400, 900, 60, name=self.dialog),
                    Box(1050, 700, 200, 60, name='确认')]
        if self.phase == 'panel':
            return ([Box(1400, 50, 380, 60, name=self.title)] if self.title else []) + (
                [Box(1450, 950, 240, 60, name=self.button)] if self.button else [])
        return []

    def prepare_input(self):
        self.events.append(('prepare',))

    def click_relative(self, x, y, **kwargs):
        assert self.events[-1] == ('prepare',)
        self.events.append(('click', x, y))
        self.phase = 'dialog' if self.phase == 'panel' and self.dialog else 'world'

    def next_frame(self):
        return self.frame

    def in_team_and_world(self):
        return self.phase == 'world'

    def wait_in_team_and_world(self, time_out):
        self.events.append(('wait', time_out))
        return self.phase == 'world'

    def sleep(self, seconds):
        pass

    def route_anchor(self, *args):
        raise AssertionError('Native tracking must not use terrain anchors')

    find_feature = route_anchor
    find_one = route_anchor
    map_registration = route_anchor


class CancelToWorldTask(TrackingTask):
    """The verified closer-location dialog closes directly into the world."""

    def __init__(self):
        super().__init__(dialog='当前位置更接近目标点，是否确认使用快速旅行')

    def ocr(self, *, frame, box):
        rows = super().ocr(frame=frame, box=box)
        if self.phase == 'dialog':
            rows.append(Box(500, 670, 200, 60, name='取消'))
        return rows

    def click_relative(self, x, y, **kwargs):
        if self.phase == 'dialog':
            assert x < .4, 'The closer-location prompt must be cancelled.'
        return super().click_relative(x, y, **kwargs)


class TestGatheringNativeTracking(unittest.TestCase):
    def test_module_and_selected_panel_are_available_without_terrain(self):
        result = module().inspect_selected_resource(TrackingTask())
        self.assertEqual('travel_available', result.status)
        self.assertEqual('红针晶簇富集区域', result.evidence[0])

    def test_travel_handles_confirmed_or_immediate_travel(self):
        for prompt, clicks in [(None, 1), ('是否快速旅行至附近信标并追踪目标', 2)]:
            with self.subTest(prompt=prompt):
                task = TrackingTask(dialog=prompt)
                result = module().travel_selected_resource(task)
                self.assertEqual('arrived', result.status)
                self.assertEqual(clicks, sum(e[0] == 'click' for e in task.events))
                self.assertIn(('wait', 45), task.events)

    def test_stay_near_target_when_game_says_player_is_closer(self):
        class Nearby(TrackingTask):
            def ocr(self, *, frame, box):
                rows = super().ocr(frame=frame, box=box)
                if self.phase == 'dialog':
                    rows.append(Box(500, 670, 200, 60, name='取消'))
                if self.phase == 'nearby':
                    return [Box(1410, 40, 370, 50, name='红针晶簇富集区域'),
                            Box(1350, 950, 200, 60, name='追踪')]
                return rows

            def click_relative(self, x, y, **kwargs):
                phase = self.phase
                super().click_relative(x, y, **kwargs)
                if phase == 'dialog':
                    self.assert_cancel = x < .4
                    self.phase = 'nearby' if self.assert_cancel else 'world'

        task = Nearby(dialog='当前位置更接近目标点，是否确认使用快速旅行')
        self.assertEqual('already_tracked', module().travel_selected_resource(task).status)
        self.assertTrue(task.assert_cancel)
        self.assertEqual(3, sum(e[0] == 'click' for e in task.events))

    def test_cancelled_closer_dialog_can_return_directly_to_world_with_two_stable_carts(self):
        task = CancelToWorldTask()
        carts = iter(((165., 110.), (166., 111.)))
        def read(parent, frame):
            self.assertIs(task, parent)
            self.assertEqual('world', parent.phase)
            cart = next(carts)
            parent.events.append(('minimap', cart))
            return SimpleNamespace(cart=cart)

        with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', side_effect=read) as reader:
            result = module().travel_selected_resource(task)

        self.assertEqual('arrived', result.status)
        self.assertEqual(2, reader.call_count)
        self.assertEqual(2, sum(e[0] == 'click' for e in task.events))
        self.assertNotIn(('wait', 45), task.events)  # No new teleport was accepted.

    def test_world_without_confirmed_stable_cart_never_counts_as_arrival(self):
        from src.task.gathering.minimap_tracking import MinimapTrackingError
        for observations in (
                [MinimapTrackingError('矿车未确认')] * 5,
                [SimpleNamespace(cart=(100 + index * 20., 110.)) for index in range(5)]):
            with self.subTest(observations=observations):
                task = CancelToWorldTask()
                with patch('src.task.gathering.minimap_tracking.read_minimap_tracking',
                           side_effect=observations) as reader:
                    with self.assertRaisesRegex(RuntimeError, '未能确认红针追踪'):
                        module().travel_selected_resource(task)
                self.assertEqual(5, reader.call_count)
                self.assertEqual(2, sum(e[0] == 'click' for e in task.events))

    def test_closer_world_confirmation_does_not_swallow_failure_or_cancel(self):
        from src.task.gathering.minimap_tracking import MinimapTrackingError
        template_error = MinimapTrackingError('小地图模板不可用')
        template_error.__cause__ = ValueError('missing template')
        for error in (RuntimeError('capture failed'), TaskDisabledException('stopped'), template_error):
            with self.subTest(error=type(error)):
                task = CancelToWorldTask()
                with patch('src.task.gathering.minimap_tracking.read_minimap_tracking', side_effect=error):
                    with self.assertRaises(type(error)) as caught:
                        module().travel_selected_resource(task)
                self.assertIs(error, caught.exception)
                self.assertEqual(2, sum(e[0] == 'click' for e in task.events))

    def test_already_tracked_is_not_arrival_and_does_not_click(self):
        for button in ('已追踪', '取消追踪'):
            task = TrackingTask(button=button)
            self.assertEqual('already_tracked', module().travel_selected_resource(task).status)
            self.assertFalse(any(e[0] in ('click', 'wait') for e in task.events))

    def test_missing_marker_or_button_and_wrong_resource_never_mean_exhausted(self):
        for title, button in [(None, None), ('红针晶簇富集区域', None),
                              ('红针晶簇富集区域', '追踪'), ('灯笼莓富集区域', '前往')]:
            task = TrackingTask(title=title, button=button)
            self.assertEqual('unrecognized', module().inspect_selected_resource(task).status)
            with self.assertRaises(RuntimeError):
                module().travel_selected_resource(task)
            self.assertFalse(any(e[0] == 'click' for e in task.events))

    def test_unrelated_confirmation_is_not_clicked(self):
        task = TrackingTask(dialog='是否消耗道具恢复体力')
        with self.assertRaises(RuntimeError):
            module().travel_selected_resource(task)
        self.assertEqual(1, sum(e[0] == 'click' for e in task.events))

    def test_reopen_source_is_bounded_to_one_call(self):
        task = TrackingTask(title=None, button=None)
        calls = []
        def reopen():
            calls.append('source')
            task.title, task.button = '红针晶簇富集区域', '前往'
        self.assertEqual('arrived', module().travel_selected_resource(task, reopen_source=reopen).status)
        self.assertEqual(['source'], calls)

    def test_unrecognized_reopen_is_attempted_only_once_and_never_clicks(self):
        task = TrackingTask(title=None, button=None)
        calls = []
        with self.assertRaises(RuntimeError):
            module().travel_selected_resource(task, reopen_source=lambda: calls.append('source'))
        self.assertEqual(['source'], calls)
        self.assertFalse(any(e[0] == 'click' for e in task.events))

    def test_disabled_task_propagates_unchanged_before_input(self):
        task = TrackingTask()
        error = TaskDisabledException('stopped')
        def disabled():
            raise error
        task.prepare_input = disabled
        with self.assertRaises(TaskDisabledException) as caught:
            module().travel_selected_resource(task)
        self.assertIs(error, caught.exception)
        self.assertFalse(any(e[0] == 'click' for e in task.events))

    def test_conflicting_notices_are_not_a_terminal_state(self):
        task = TrackingTask(title=None, button=None, notice=(
            '当前区域采集完成，已追踪下一区域当前无该种类资源富集区域，请等待明日刷新'))
        self.assertIsNone(module().read_tracking_notice(task))
        self.assertEqual('unrecognized', module().inspect_selected_resource(task).status)

    def test_only_exact_client_notice_can_establish_advance_or_refresh(self):
        examples = [('当前区域采集完成，已追踪下一区域', 'advanced'),
                    ('当前无该种类资源富集区域，请等待明日刷新', 'refresh_pending'),
                    ('当前已探索范围无富集区域，请继续探索', None),
                    ('没有对应的富集区', None), ('请等待明日刷新', None),
                    ('当前区域采集完成', None)]
        for text, expected in examples:
            with self.subTest(text=text):
                task = TrackingTask(title=None, button=None, notice=text)
                self.assertEqual(expected, module().read_tracking_notice(task))
                self.assertTrue(all(e[1:] != (0, 0, 1920, 1080) for e in task.events if e[0] == 'ocr'))
        task = TrackingTask(title=None, button=None, notice=examples[1][0])
        selection = module().travel_selected_resource(task)
        self.assertEqual('refresh_pending', selection.status)
        self.assertFalse(any(e[0] == 'click' for e in task.events))


class TestNativeTrackingRealPanels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from onnxocr.onnx_paddleocr import ONNXPaddleOcr
        logger = logging.getLogger('native-tracking-offline')
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.ERROR)
        cls.reader = ONNXPaddleOcr(use_angle_cls=False, use_openvino=True,
                                  use_npu=False, logger=logger)

    def task_for(self, path):
        task = TrackingTask()
        task.frame = cv2.imread(str(Path(__file__).resolve().parents[1] / path))
        self.assertIsNotNone(task.frame)
        def ocr(*, frame, box):
            crop = frame[box.y:box.y + box.height, box.x:box.x + box.width]
            results = self.reader.ocr(crop, cls=False)[0] or []
            boxes = []
            for polygon, (text, confidence) in results:
                points = np.asarray(polygon)
                x, y = points.min(axis=0)
                right, bottom = points.max(axis=0)
                boxes.append(Box(box.x + x, box.y + y, right - x, bottom - y,
                                 confidence=confidence, name=text))
            return boxes
        task.ocr = ocr
        return task

    def test_independent_real_native_720_and_1080_source_panels(self):
        for path in ('ok_templates/scarletthorn-map-tracking-selected.png',
                     'tests/images/gathering/scarletthorn-map-tracking-selected-1080.png',
                     'tests/images/gathering/scarletthorn-map-tracking-basket-independent-1080.png'):
            with self.subTest(path=path):
                selection = module().inspect_selected_resource(self.task_for(path))
                self.assertEqual('travel_available', selection.status, selection)

    def test_real_world_and_wrong_map_panel_are_not_completion(self):
        for path in ('tests/images/gathering/scarletthorn-world-720.png',
                     'tests/images/gathering/scarletthorn-map-selected.png'):
            with self.subTest(path=path):
                self.assertEqual('unrecognized', module().inspect_selected_resource(self.task_for(path)).status)


if __name__ == '__main__':
    unittest.main()
