"""Model the public Playwright boundary without a browser or game inputs."""

import asyncio
import gc
from importlib import import_module
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import warnings

from ok.device.interaction_methods.browser import BrowserInteraction


class Surface:
    def __init__(self, page, tag='VIDEO', *, visible=True, box=None,
                 element_id='', classes='', accepts_focus=True, tabindex=None):
        self.page, self.tag = page, tag
        self.visible = visible
        self.box = box if box is not None else dict(x=0, y=0, width=1920, height=1080)
        self.element_id, self.classes = element_id, classes
        self.accepts_focus = accepts_focus
        self.attributes = {} if tabindex is None else {'tabindex': str(tabindex)}
        self.focus_calls = 0
        self.first_focus_error = None
        self.click = Mock()

    async def is_visible(self):
        return self.visible

    async def bounding_box(self):
        return self.box

    async def focus(self):
        self.focus_calls += 1
        if self.focus_calls == 1 and self.first_focus_error:
            raise self.first_focus_error
        focusable = self.tag == 'VIDEO' or 'tabindex' in self.attributes
        if self.accepts_focus and focusable and self.page.active is not self:
            self.page.active = self
            self.page.events.append('focus')
            self.page.input_enabled = True

    async def get_attribute(self, name):
        return self.attributes.get(name)

    async def evaluate(self, expression, arg=None):
        if '.blur(' in expression:
            if self.page.active is self:
                self.page.active = None
                self.page.events.append('blur')
                self.page.input_enabled = False
            return None
        if 'setAttribute' in expression:
            if 'tabindex' not in expression.lower() or '-1' not in expression:
                raise AssertionError('Only the native canvas tabindex fallback may mutate DOM')
            self.attributes['tabindex'] = '-1'
            self.page.attribute_events.append(('tabindex', '-1'))
            return None
        if 'document.activeElement' in expression:
            return self.page.active is self
        if 'elementFromPoint' in expression:
            return self.page.center_element is self
        if 'tabIndex' in expression and 'hasAttribute' in expression:
            return self.tab_index < 0 and 'tabindex' not in self.attributes
        if 'hasAttribute' in expression:
            return 'tabindex' in self.attributes
        if 'getAttribute' in expression:
            return self.attributes.get('tabindex')
        if 'tabIndex' in expression:
            return self.tab_index
        if 'tagName' in expression:
            return self.tag
        raise AssertionError(f'Unexpected element evaluation: {expression}')

    @property
    def tab_index(self):
        return int(self.attributes.get('tabindex', -1))


class Page:
    viewport_size = {'width': 1920, 'height': 1080}

    def __init__(self):
        self.elements = []
        self.active = None
        self.center_element = None
        self.events = []
        self.attribute_events = []
        self.input_enabled = False
        self.block_query = False
        self.query_error = None
        self.mouse = SimpleNamespace(click=Mock())

    def add(self, tag='VIDEO', **kwargs):
        element = Surface(self, tag, **kwargs)
        self.elements.append(element)
        return element

    def game_canvas(self, **kwargs):
        return self.add('CANVAS', element_id='sr-canvas', classes='gmsdk-video-player', **kwargs)

    async def query_selector_all(self, selector):
        if self.query_error:
            raise self.query_error
        if self.block_query:
            await asyncio.Future()
        if selector.lower() == 'video':
            return [e for e in self.elements if e.tag == 'VIDEO']
        if selector == 'canvas#sr-canvas.gmsdk-video-player':
            return [e for e in self.elements if e.tag == 'CANVAS'
                    and e.element_id == 'sr-canvas'
                    and 'gmsdk-video-player' in e.classes.split()]
        raise AssertionError(f'Unexpected surface selector: {selector}')

    async def evaluate(self, expression, arg=None):
        if 'innerWidth' in expression and 'innerHeight' in expression:
            return self.viewport_size.copy()
        if 'elementFromPoint' in expression:
            return self.center_element is arg
        raise AssertionError(f'Unexpected page evaluation: {expression}')


class Capture:
    width, height = 1920, 1080

    def __init__(self, page, swallow=False):
        self.page, self.swallow = page, swallow
        self.run_calls = 0

    def run_in_loop(self, operation):
        self.run_calls += 1
        if self.swallow:
            # The actual capture may return without consuming the coroutine.
            return None

        async def bounded_test_harness():
            # A missing production deadline must fail this test within 2s.
            return await asyncio.wait_for(operation, 2)

        return asyncio.run(bounded_test_harness())


class TestGatheringCloudSurface(unittest.TestCase):
    def api(self):
        try:
            return import_module('src.task.gathering.cloud_surface')
        except ModuleNotFoundError as error:
            if error.name != 'src.task.gathering.cloud_surface':
                raise
            self.fail('Cloud game surface support is missing: implement cloud_surface.')

    def page(self):
        page = Page()
        self.addCleanup(page.mouse.click.assert_not_called)
        return page

    def task(self, page, *, browser=True, browser_interaction=True, swallow=False):
        capture = Capture(page, swallow)
        interaction = BrowserInteraction(capture) if browser_interaction else object()
        task = SimpleNamespace(executor=SimpleNamespace(interaction=interaction),
                               is_browser=lambda: browser, click=Mock(), click_relative=Mock())
        self.addCleanup(task.click.assert_not_called)
        self.addCleanup(task.click_relative.assert_not_called)
        self.addCleanup(lambda: [e.click.assert_not_called() for e in page.elements])
        return task, capture

    def selected(self, page):
        return asyncio.run(self.api().get_game_surface(page))

    def test_unique_visible_video_has_priority_over_official_canvas(self):
        page = self.page()
        video = page.add()
        page.game_canvas()
        page.center_element = video

        self.assertIs(video, self.selected(page))
        self.assertEqual([], page.events)

    def test_video_focus_refreshes_sdk_even_when_active_element_never_changed(self):
        page = self.page()
        video = page.add()
        page.center_element = page.active = video
        page.input_enabled = False
        task, _ = self.task(page)

        self.assertTrue(self.api().focus_game_surface(task))

        self.assertIs(video, page.active)
        self.assertTrue(page.input_enabled)
        self.assertEqual(['blur', 'focus'], page.events)
        self.assertEqual([], page.attribute_events)

    def test_hidden_video_uses_official_canvas_and_makes_native_canvas_focusable(self):
        page = self.page()
        page.add(visible=False)
        canvas = page.game_canvas()
        page.center_element = canvas
        task, _ = self.task(page)

        self.assertTrue(self.api().focus_game_surface(task))

        self.assertIs(canvas, page.active)
        self.assertGreaterEqual(canvas.focus_calls, 2)  # Native focus is tried first.
        self.assertEqual({'tabindex': '-1'}, canvas.attributes)
        self.assertEqual([('tabindex', '-1')], page.attribute_events)
        self.assertEqual(0, page.elements[0].focus_calls)

    def test_existing_canvas_tabindex_is_not_overwritten(self):
        page = self.page()
        canvas = page.game_canvas(tabindex=0)
        page.center_element = canvas
        task, _ = self.task(page)

        self.assertTrue(self.api().focus_game_surface(task))

        self.assertIs(canvas, page.active)
        self.assertEqual({'tabindex': '0'}, canvas.attributes)
        self.assertEqual([], page.attribute_events)

    def test_native_canvas_focus_exception_can_use_the_same_public_tabindex_fallback(self):
        page = self.page()
        canvas = page.game_canvas()
        canvas.first_focus_error = RuntimeError('Element is not focusable')
        page.center_element = canvas
        task, _ = self.task(page)

        self.assertTrue(self.api().focus_game_surface(task))

        self.assertIs(canvas, page.active)
        self.assertEqual([('tabindex', '-1')], page.attribute_events)

    def test_arbitrary_or_hidden_canvas_is_not_a_cloud_game_surface(self):
        for options in ({'element_id': 'other', 'classes': 'gmsdk-video-player'},
                        {'element_id': 'sr-canvas', 'classes': 'advertisement'},
                        {'element_id': 'sr-canvas', 'classes': 'gmsdk-video-player', 'visible': False}):
            with self.subTest(options=options):
                page = self.page()
                page.center_element = page.add('CANVAS', **options)
                with self.assertRaises(RuntimeError):
                    self.selected(page)

    def test_overlay_or_small_centered_advertisement_is_rejected_without_canvas_fallback(self):
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                page = self.page()
                video = page.add(box=None if blocked else
                                 dict(x=96, y=54, width=1728, height=972))
                page.game_canvas()
                page.center_element = object() if blocked else video
                with self.assertRaises(RuntimeError):
                    self.selected(page)

    def test_multiple_visible_surfaces_are_rejected_instead_of_picking_largest(self):
        for tag in ('VIDEO', 'CANVAS'):
            with self.subTest(tag=tag):
                page = self.page()
                add = page.add if tag == 'VIDEO' else page.game_canvas
                first = add()
                add()
                page.center_element = first
                with self.assertRaises(RuntimeError):
                    self.selected(page)

    def test_visible_corner_video_makes_a_second_video_ambiguous(self):
        page = self.page()
        game = page.add()
        page.add(box=dict(x=0, y=0, width=320, height=180))
        page.center_element = game

        with self.assertRaises(RuntimeError):
            self.selected(page)

    def test_coverage_counts_only_the_visible_viewport_intersection(self):
        page = self.page()
        video = page.add(box=dict(x=-500, y=0, width=1920, height=1080))
        page.center_element = video

        with self.assertRaises(RuntimeError):
            self.selected(page)

    def test_missing_surface_fails_clearly(self):
        with self.assertRaises(RuntimeError):
            self.selected(self.page())

    def test_focus_failure_cannot_report_success_or_click_the_game(self):
        for canvas in (False, True):
            with self.subTest(canvas=canvas):
                page = self.page()
                surface = page.game_canvas(accepts_focus=False) if canvas else page.add(accepts_focus=False)
                page.center_element = surface
                task, _ = self.task(page)
                with self.assertRaises(RuntimeError):
                    self.api().focus_game_surface(task)
                self.assertIsNone(page.active)
                if not canvas:
                    self.assertEqual([], page.attribute_events)

    def test_playwright_exception_cannot_be_swallowed_as_success(self):
        page = self.page()
        page.query_error = TimeoutError('surface detached')
        task, _ = self.task(page)

        with self.assertRaises(RuntimeError):
            self.api().focus_game_surface(task)

    def test_capture_none_is_failure_and_leaks_no_unawaited_coroutine(self):
        page = self.page()
        page.center_element = page.add()
        task, _ = self.task(page, swallow=True)
        api = self.api()

        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always', RuntimeWarning)
            with self.assertRaises(RuntimeError):
                api.focus_game_surface(task)
            gc.collect()
        self.assertEqual([], [str(w.message) for w in emitted
                              if issubclass(w.category, RuntimeWarning)])

    def test_non_browser_devices_do_not_touch_capture_or_dom(self):
        for options in ({'browser': False}, {'browser_interaction': False}):
            with self.subTest(options=options):
                page = self.page()
                task, capture = self.task(page, **options)
                self.assertFalse(self.api().focus_game_surface(task))
                self.assertEqual(0, capture.run_calls)
                self.assertEqual([], page.events)

    def test_hung_playwright_query_has_one_second_production_deadline(self):
        page = self.page()
        page.block_query = True
        task, _ = self.task(page)
        api = self.api()
        start = monotonic()

        with self.assertRaises(RuntimeError):
            api.focus_game_surface(task)

        self.assertLess(monotonic() - start, 1.6)


if __name__ == '__main__':
    unittest.main()
