"""Late game notices are sampled after mining without recounting receipts."""

from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
from ok import Box, TaskDisabledException

from src.task.gathering.receipts import ScarletthornReceipts
from src.task.gathering.route_task import Task


class TestGatheringTrackingNotice(unittest.TestCase):
    def bind_observer(self, task):
        observer = getattr(Task, 'observe_tracking_notice', None)
        self.assertTrue(callable(observer), 'Implement observe_tracking_notice(task).')
        task.observe_tracking_notice = MethodType(observer, task)

    def mining_task(self, notice, appears_at=2.2):
        path = Path(__file__).resolve().parents[1] / 'ok_templates/scarletthorn-nodes-close.png'
        task = SimpleNamespace(frame=cv2.imread(str(path)), _native_tracking=True,
                               _tracking_notice=None, elapsed=0., attacks=0, events=[])
        self.assertIsNotNone(task.frame)
        self.bind_observer(task)
        task.loot_texts = MethodType(Task.loot_texts, task)
        task.box_of_screen = lambda *args: Box(0, 0, 10, 10, name='loot')
        task.next_frame = lambda: None
        task.prepare_input = lambda: None
        task.in_team_and_world = lambda: True
        task.defend_if_needed = lambda: False
        task.leave_wall_if_climbing = lambda: False
        task.send_key = lambda *args, **kwargs: None
        task.log_info = lambda *args: None
        task.screenshot = lambda *args, **kwargs: None
        def sleep(seconds):
            task.elapsed += seconds
            task.events.append(('wait', seconds))
        def attack(*args, **kwargs):
            task.attacks += 1
            task.events.append(('attack', task.elapsed))
        def ocr(*, box, **kwargs):
            if box.name == 'loot':
                return [Box(0, 0, 1, 1, name='红针晶簇×1')] if task.attacks else []
            self.assertEqual((180, 140, 1560, 700), (box.x, box.y, box.width, box.height))
            return ([Box(400, 300, 1000, 60, name=notice)]
                    if notice and task.elapsed >= appears_at else [])
        task.sleep, task.mining_attack, task.ocr = sleep, attack, ocr
        return task

    def test_notice_after_receipt_is_observed_without_more_attacks_or_receipt_inflation(self):
        examples = (('当前区域采集完成，已追踪下一区域', 'advanced'),
                    ('当前无该种类资源富集区域，请等待明日刷新', 'refresh_pending'))
        for text, state in examples:
            with self.subTest(state=state):
                task = self.mining_task(text)
                counter = ScarletthornReceipts()
                with patch('time.monotonic', side_effect=lambda: task.elapsed):
                    self.assertEqual(1, Task.mine_visible_nodes(task, counter, expected=1))
                self.assertEqual(state, task._tracking_notice)
                self.assertEqual(1, counter.total)
                self.assertEqual(3, task.attacks)
                self.assertGreaterEqual(task.elapsed, 2.2)
                self.assertLessEqual(task.elapsed, 3.01)

    def test_notice_state_survives_empty_frames_and_refresh_takes_priority(self):
        task = SimpleNamespace(_native_tracking=True, _tracking_notice=None)
        self.bind_observer(task)
        with patch('src.task.gathering.native_tracking.read_tracking_notice',
                   side_effect=('advanced', None, 'refresh_pending', 'advanced', None)):
            self.assertEqual(['advanced', 'advanced', 'refresh_pending', 'refresh_pending', 'refresh_pending'],
                             [task.observe_tracking_notice() for _ in range(5)])

    def test_no_notice_has_a_bounded_passive_wait_without_further_attack(self):
        task = self.mining_task(None)
        with patch('time.monotonic', side_effect=lambda: task.elapsed):
            self.assertEqual(1, Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=1))
        self.assertIsNone(task._tracking_notice)
        self.assertLessEqual(task.elapsed, 3.01)
        self.assertEqual(3, task.attacks)

    def test_cancel_during_late_notice_wait_propagates_unchanged(self):
        task = self.mining_task(None)
        stopped = TaskDisabledException('stopped')
        def cancel(seconds):
            raise stopped
        task.sleep = cancel
        with self.assertRaises(TaskDisabledException) as caught:
            Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=1)
        self.assertIs(stopped, caught.exception)
        self.assertEqual(3, task.attacks)

    def test_legacy_mode_skips_notice_ocr(self):
        task = SimpleNamespace(_native_tracking=False)
        self.bind_observer(task)
        with patch('src.task.gathering.native_tracking.read_tracking_notice') as read:
            self.assertIsNone(task.observe_tracking_notice())
        read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
