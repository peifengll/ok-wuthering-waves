import asyncio
import gc
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import Mock

from ok.device.interaction_methods.browser import BrowserInteraction
from src.task.gathering.browser_focus import focus_cloud_game_video


class FakeVideo:
    def __init__(self, page, *, visible=True, box=None, accepts_focus=True, error=None):
        self.page = page
        self.visible = visible
        self.box = box or {'x': 0, 'y': 0, 'width': 1920, 'height': 1080}
        self.accepts_focus = accepts_focus
        self.error = error

    async def is_visible(self):
        return self.visible

    async def bounding_box(self):
        return self.box

    async def focus(self):
        if self.error:
            raise self.error
        if self.accepts_focus and self.page.active_element is not self:
            self.page.active_element = self
            self.page.focus_events.append('focus')
            self.page.input_enabled = True

    async def evaluate(self, expression):
        if expression == '(video) => video.blur()':
            if self.page.active_element is self:
                self.page.active_element = None
                self.page.focus_events.append('blur')
                self.page.input_enabled = False
            return None
        return self.page.active_element is self


class FakePage:
    def __init__(self):
        self.videos = []
        self.active_element = None
        self.focus_events = []
        self.input_enabled = False
        self.mouse = SimpleNamespace(click=Mock())

    async def query_selector_all(self, selector):
        if selector != 'video':
            raise AssertionError(f'Unexpected selector: {selector}')
        return self.videos


class FakeCapture:
    width = 1920
    height = 1080

    def __init__(self, page, *, swallow_error=False):
        self.page = page
        self.swallow_error = swallow_error
        self.run_calls = 0

    def run_in_loop(self, coroutine):
        self.run_calls += 1
        if self.swallow_error:
            # BrowserCaptureMethod can swallow a failed asynchronous call.
            return None
        return asyncio.run(coroutine)


class TestGatheringBrowserFocus(unittest.TestCase):
    def make_task(self, *, browser=True, browser_interaction=True, swallow_error=False):
        page = FakePage()
        capture = FakeCapture(page, swallow_error=swallow_error)
        interaction = BrowserInteraction(capture) if browser_interaction else object()
        task = SimpleNamespace(
            executor=SimpleNamespace(interaction=interaction),
            is_browser=lambda: browser,
            click=Mock(),
            click_relative=Mock(),
        )
        self.addCleanup(page.mouse.click.assert_not_called)
        self.addCleanup(task.click.assert_not_called)
        self.addCleanup(task.click_relative.assert_not_called)
        return task, capture, page

    def test_focuses_largest_visible_video_in_the_capture(self):
        task, capture, page = self.make_task()
        small = FakeVideo(page, box={'x': 0, 'y': 0, 'width': 120, 'height': 80})
        game = FakeVideo(page)
        outside = FakeVideo(page, box={'x': 2000, 'y': 0, 'width': 1920, 'height': 1080})
        page.videos = [small, outside, game]

        self.assertTrue(focus_cloud_game_video(task))
        self.assertIs(page.active_element, game)

    def test_skips_native_devices_and_non_browser_interactions(self):
        for options in ({'browser': False}, {'browser_interaction': False}):
            with self.subTest(options=options):
                task, capture, page = self.make_task(**options)

                self.assertFalse(focus_cloud_game_video(task))
                self.assertEqual(0, capture.run_calls)
                self.assertIsNone(page.active_element)

    def test_refreshes_input_after_mouseleave_while_video_still_has_focus(self):
        task, capture, page = self.make_task()
        game = FakeVideo(page)
        page.videos = [game]
        # The SDK disables input on mouseleave without clearing activeElement.
        page.active_element = game
        page.input_enabled = False

        self.assertTrue(focus_cloud_game_video(task))

        self.assertTrue(page.input_enabled)
        self.assertIs(page.active_element, game)
        self.assertEqual(['blur', 'focus'], page.focus_events)

    def test_rejects_no_visible_video_in_the_capture(self):
        task, capture, page = self.make_task()
        page.videos = [FakeVideo(page, visible=False)]

        with self.assertRaisesRegex(RuntimeError, 'visible.*video'):
            focus_cloud_game_video(task)

    def test_rejects_focus_that_stays_on_the_page_body(self):
        task, capture, page = self.make_task()
        page.videos = [FakeVideo(page, accepts_focus=False)]

        with self.assertRaisesRegex(RuntimeError, 'focus'):
            focus_cloud_game_video(task)
        self.assertIsNone(page.active_element)

    def test_reports_asynchronous_playwright_failure(self):
        task, capture, page = self.make_task()
        page.videos = [FakeVideo(page, error=TimeoutError('video detached'))]

        with self.assertRaisesRegex(RuntimeError, 'video detached'):
            focus_cloud_game_video(task)

    def test_rejects_missing_confirmation_when_capture_swallows_an_error(self):
        task, capture, page = self.make_task(swallow_error=True)
        page.videos = [FakeVideo(page)]

        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always', RuntimeWarning)
            with self.assertRaisesRegex(RuntimeError, 'confirm'):
                focus_cloud_game_video(task)
            gc.collect()
        self.assertEqual([], [str(item.message) for item in emitted
                              if issubclass(item.category, RuntimeWarning)])


if __name__ == '__main__':
    unittest.main()
