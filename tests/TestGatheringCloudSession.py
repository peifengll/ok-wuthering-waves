import asyncio
import gc
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ok.device.interaction_methods.browser import BrowserInteraction
from src.task.gathering.cloud_session import ensure_cloud_session_connected


class FakeBody:
    def __init__(self, text, error=None):
        self.text = text
        self.error = error
        self.reads = 0

    async def inner_text(self):
        self.reads += 1
        if self.error:
            raise self.error
        return self.text


class FakeCapture:
    def __init__(self, body, swallow=False):
        self.body = body
        self.page = SimpleNamespace(locator=Mock(return_value=body))
        self.swallow = swallow
        self.calls = 0

    def run_in_loop(self, operation):
        self.calls += 1
        if self.swallow:
            return None
        return asyncio.run(operation)


class TestGatheringCloudSession(unittest.TestCase):
    def make_task(self, text='延迟：15ms 丢包率：0% 带宽：2MB/s FPS：60',
                  *, browser=True, browser_interaction=True, error=None, swallow=False):
        body = FakeBody(text, error)
        capture = FakeCapture(body, swallow)
        task = SimpleNamespace(
            executor=SimpleNamespace(interaction=BrowserInteraction(capture)
                                     if browser_interaction else object()),
            is_browser=Mock(return_value=browser), click=Mock(), send_key=Mock())
        self.addCleanup(task.click.assert_not_called)
        self.addCleanup(task.send_key.assert_not_called)
        return task, capture

    def test_allows_normal_game_header(self):
        task, capture = self.make_task()
        self.assertTrue(ensure_cloud_session_connected(task))
        capture.page.locator.assert_called_once_with('body')
        self.assertEqual(1, capture.body.reads)

    def test_non_browser_devices_have_no_dom_effects(self):
        for options in ({'browser': False}, {'browser_interaction': False}):
            with self.subTest(options=options):
                task, capture = self.make_task(**options)
                self.assertFalse(ensure_cloud_session_connected(task))
                self.assertEqual(0, capture.calls)
                capture.page.locator.assert_not_called()

    def test_rejects_real_disconnect_messages_without_exposing_body(self):
        for text in ('云服务错误（1020）', '与服务器断开连接', '长时间未进行操作，已退出游戏'):
            with self.subTest(text=text):
                task, _ = self.make_task(text + '\n账号：private-account-123')
                with self.assertRaisesRegex(RuntimeError, 'disconnected') as raised:
                    ensure_cloud_session_connected(task)
                self.assertNotIn('private-account-123', str(raised.exception))

    def test_rejects_cloud_homepage(self):
        for text in ('首页\n进入游戏', '充值\n进入游戏'):
            with self.subTest(text=text):
                task, _ = self.make_task(text)
                with self.assertRaisesRegex(RuntimeError, 'homepage'):
                    ensure_cloud_session_connected(task)

    def test_rejects_known_connection_and_loading_states(self):
        for text in ('正在连接服务器', '连接中，请稍候', '正在加载', '加载中',
                     '正在排队', '排队中', '正在重连', '正在启动游戏'):
            with self.subTest(text=text):
                task, _ = self.make_task(text)
                with self.assertRaisesRegex(RuntimeError, 'ready'):
                    ensure_cloud_session_connected(task)

    def test_rejects_empty_or_non_text_confirmation(self):
        for text in ('', '  \n', None):
            with self.subTest(text=text):
                task, _ = self.make_task(text)
                with self.assertRaises(RuntimeError):
                    ensure_cloud_session_connected(task)

    def test_reports_async_failure_across_capture_boundary(self):
        task, _ = self.make_task(error=RuntimeError('renderer unavailable'))
        with self.assertRaisesRegex(RuntimeError, 'verify'):
            ensure_cloud_session_connected(task)

    def test_dom_read_has_one_second_async_timeout(self):
        task, capture = self.make_task()
        async def hanging_read():
            await asyncio.Event().wait()
        capture.body.inner_text = hanging_read
        original_wait_for = asyncio.wait_for
        async def shortened_wait_for(operation, timeout):
            self.assertEqual(1.0, timeout)
            return await original_wait_for(operation, .001)
        with patch('src.task.gathering.cloud_session.asyncio.wait_for', shortened_wait_for):
            with self.assertRaisesRegex(RuntimeError, 'verify'):
                ensure_cloud_session_connected(task)

    def test_capture_swallowed_failure_closes_unused_coroutine(self):
        task, _ = self.make_task(swallow=True)
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always', RuntimeWarning)
            with self.assertRaises(RuntimeError):
                ensure_cloud_session_connected(task)
            gc.collect()
        self.assertFalse([item for item in emitted if issubclass(item.category, RuntimeWarning)])


if __name__ == '__main__':
    unittest.main()
