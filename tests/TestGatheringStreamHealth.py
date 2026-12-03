import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ok import TaskDisabledException
from ok.device.interaction_methods.browser import BrowserInteraction
from src.task.gathering.stream_health import ensure_cloud_frames_advance


def frame(timestamp, source='video-1', **kwargs):
    return dict(source=source, timestamp=timestamp, state='live', muted=False, ended=False, **kwargs)


class Capture:
    capture_mode = 'webrtc'

    def __init__(self, values):
        self.values = list(values)
        self.calls = 0
        self.page = SimpleNamespace(evaluate=self.evaluate)

    async def evaluate(self, source):
        self.calls += 1
        value = self.values.pop(0) if len(self.values) > 1 else self.values[0]
        if isinstance(value, Exception):
            raise value
        return value

    def run_in_loop(self, operation):
        return asyncio.run(operation)


class TestGatheringStreamHealth(unittest.TestCase):
    def task(self, values):
        capture = Capture(values)
        task = SimpleNamespace(executor=SimpleNamespace(interaction=BrowserInteraction(capture)),
                               is_browser=lambda: True, sleep=Mock())
        return task, capture

    def test_advancing_same_source_passes_after_one_short_wait(self):
        task, capture = self.task([frame(100), frame(200)])
        self.assertTrue(ensure_cloud_frames_advance(task))
        self.assertEqual(2, capture.calls)
        task.sleep.assert_called_once_with(0.1)

    def test_nonempty_old_frame_is_rejected_with_a_bound(self):
        task, capture = self.task([frame(100)])
        with self.assertRaisesRegex(RuntimeError, 'advanc'):
            ensure_cloud_frames_advance(task, timeout=0.3)
        self.assertLessEqual(capture.calls, 4)
        self.assertLessEqual(task.sleep.call_count, 3)

    def test_source_change_needs_its_own_advancing_pair(self):
        task, capture = self.task([frame(100), frame(10, 'video-2'), frame(20, 'video-2')])
        self.assertTrue(ensure_cloud_frames_advance(task))
        self.assertEqual(3, capture.calls)

    def test_unhealthy_metadata_and_async_errors_stop(self):
        bad = [None, frame(None), frame(float('nan')), {**frame(100), 'muted': True},
               {**frame(100), 'ended': True}, {**frame(100), 'state': 'ended'},
               ValueError('page closed')]
        for value in bad:
            with self.subTest(value=value):
                task, _ = self.task([value])
                with self.assertRaises(RuntimeError):
                    ensure_cloud_frames_advance(task)

    def test_other_devices_skip_without_reading_page(self):
        task, capture = self.task([frame(100)])
        capture.capture_mode = 'wgc'
        self.assertFalse(ensure_cloud_frames_advance(task))
        self.assertEqual(0, capture.calls)
        capture.capture_mode = 'webrtc'
        task.is_browser = lambda: False
        self.assertFalse(ensure_cloud_frames_advance(task))

    def test_invalid_time_budget_is_rejected(self):
        task, _ = self.task([frame(100)])
        for timeout in (0, -1, 6, float('nan')):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    ensure_cloud_frames_advance(task, timeout=timeout)

    def test_slow_page_read_is_cancelled_at_the_shared_deadline(self):
        task, capture = self.task([frame(100)])
        cancelled = []
        async def slow_read(source):
            try:
                await asyncio.sleep(0.06)
                return frame(100)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
        capture.page.evaluate = slow_read
        with self.assertRaises(RuntimeError):
            ensure_cloud_frames_advance(task, timeout=0.02)
        self.assertTrue(cancelled)

    def test_late_advancing_pair_cannot_exceed_the_total_budget(self):
        task, capture = self.task([frame(100)])
        calls = []
        async def slow_read(source):
            calls.append(True)
            await asyncio.sleep(0.06)
            return frame(100 * len(calls))
        capture.page.evaluate = slow_read
        with self.assertRaises(RuntimeError):
            ensure_cloud_frames_advance(task, timeout=0.1)

    def timed_task(self, values):
        task, capture = self.task(values)
        clock = SimpleNamespace(elapsed=0.)
        def sleep(seconds):
            clock.elapsed += seconds
        task.sleep.side_effect = sleep
        return task, capture, clock

    def test_static_live_inventory_frame_can_refresh_after_2_150148_seconds(self):
        task, capture, clock = self.timed_task([frame(100)])
        async def low_rate_frame(source):
            capture.calls += 1
            return frame(200 if clock.elapsed >= 2.150148 else 100)
        capture.page.evaluate = low_rate_frame
        with patch('src.task.gathering.stream_health.monotonic', side_effect=lambda: clock.elapsed):
            try:
                advanced = ensure_cloud_frames_advance(task)
            except RuntimeError as error:
                self.fail(f'A healthy 2.15-second refresh must fit the default budget: {error}')
        self.assertTrue(advanced)
        self.assertGreaterEqual(clock.elapsed, 2.150148)
        self.assertLessEqual(clock.elapsed, 2.3)
        self.assertGreater(capture.calls, 10)

    def test_longer_budget_is_not_silently_capped_at_ten_samples(self):
        task, capture, clock = self.timed_task([frame(100)])
        with patch('src.task.gathering.stream_health.monotonic', side_effect=lambda: clock.elapsed):
            with self.assertRaises(RuntimeError):
                ensure_cloud_frames_advance(task, timeout=3.5)
        self.assertAlmostEqual(3.5, clock.elapsed)
        self.assertLessEqual(capture.calls, 36)
        self.assertLessEqual(task.sleep.call_count, 35)

    def test_continuously_replaced_sources_share_the_same_default_deadline(self):
        task, capture, clock = self.timed_task([frame(100)])
        async def replaced_source(source):
            capture.calls += 1
            return frame(capture.calls * 100, source=f'video-{capture.calls}')
        capture.page.evaluate = replaced_source
        with patch('src.task.gathering.stream_health.monotonic', side_effect=lambda: clock.elapsed):
            with self.assertRaises(RuntimeError):
                ensure_cloud_frames_advance(task)
        self.assertAlmostEqual(3.5, clock.elapsed)
        self.assertLessEqual(capture.calls, 36)

    def test_dynamic_frames_return_at_the_first_100ms_advance(self):
        task, capture, clock = self.timed_task([frame(100), frame(200)])
        with patch('src.task.gathering.stream_health.monotonic', side_effect=lambda: clock.elapsed):
            self.assertTrue(ensure_cloud_frames_advance(task))
        self.assertEqual(2, capture.calls)
        self.assertAlmostEqual(.1, clock.elapsed)

    def test_reversed_timestamp_stops_without_waiting_out_the_budget(self):
        task, capture, clock = self.timed_task([frame(200), frame(100)])
        with patch('src.task.gathering.stream_health.monotonic', side_effect=lambda: clock.elapsed):
            with self.assertRaisesRegex(RuntimeError, 'backwards'):
                ensure_cloud_frames_advance(task)
        self.assertEqual(2, capture.calls)
        self.assertAlmostEqual(.1, clock.elapsed)

    def test_cancelled_task_keeps_its_exception_during_wait_or_page_read(self):
        for phase in ('sleep', 'capture', 'evaluate'):
            with self.subTest(phase=phase):
                task, capture = self.task([frame(100)])
                cancelled = TaskDisabledException('stopped')
                if phase == 'sleep':
                    task.sleep.side_effect = cancelled
                elif phase == 'capture':
                    capture.run_in_loop = Mock(side_effect=cancelled)
                else:
                    async def cancelled_read(source):
                        raise cancelled
                    capture.page.evaluate = cancelled_read
                with self.assertRaises(TaskDisabledException) as caught:
                    ensure_cloud_frames_advance(task)
                self.assertIs(cancelled, caught.exception)
