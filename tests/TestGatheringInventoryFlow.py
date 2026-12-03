"""Inventory orchestration only; real matching lives in InventoryVision tests."""

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from ok import Box

from src.task.gathering import route_task


class InventoryInteraction:
    def __init__(self, task):
        self.task = task
        self.events = []
        self.move_error = None
        self.stuck = False
        self.drag_start = None

    def mouse_down(self, x, y):
        self.events.append(('down', x, y))
        self.drag_start = (self.task.thumb_top, self.task.page)

    def move(self, x, y):
        self.events.append(('move', x, y))
        if self.move_error:
            raise self.move_error
        if not self.stuck:
            self.task.thumb_top = y * 1.5 - self.task.thumb_height / 2

    def mouse_up(self):
        self.events.append(('up',))
        if self.drag_start is not None:
            old_top, old_page = self.drag_start
            if not self.stuck and self.task.thumb_top != old_top:
                self.task.page = 0 if self.task.thumb_top < old_top else old_page + 1
            self.drag_start = None


class InventoryTask:
    """Supply observed states to the real production control methods, never a GUI."""

    inventory_header = route_task.ScarletthornTask.inventory_header
    inventory_features = route_task.ScarletthornTask.inventory_features
    drag_inventory_thumb = route_task.ScarletthornTask.drag_inventory_thumb
    open_scarletthorn_tracking_from_bag = route_task.ScarletthornTask.open_scarletthorn_tracking_from_bag

    def leave_overlays(self, allow_inventory=False):
        return route_task.ScarletthornTask.leave_overlays(self, allow_inventory=allow_inventory)

    def read_selected_scarletthorn_count(self):
        return route_task.ScarletthornTask.read_selected_scarletthorn_count(self)

    TAB = Box(48, 477, 48, 48)
    ITEM = Box(210, 240, 54, 54)
    SOURCE = Box(1390, 610, 350, 45, name='富集区采集获得')
    USE = Box(1650, 980, 140, 45, name='使用')

    def __init__(self, *, state='map', bag_key='b', item_page=0,
                 tab_feature='scarletthorn_materials_tab_unselected',
                 detail_names=('红针晶簇', '红针晶簇'), source_text='富集区采集获得',
                 count_texts=(('拥有11',), ('拥有11',))):
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.state = state
        self.key_config = {'Bag Key': bag_key}
        self.item_page = item_page
        self.tab_feature = tab_feature
        self.detail_names = deque(detail_names)
        self.last_detail_name = detail_names[-1] if detail_names else ''
        self.source_text = source_text
        self.count_texts = deque(count_texts)
        self.page = 0
        self.thumb_top = 138
        self.thumb_height = 80
        self.events = []
        self.elapsed = 0
        self.overlay_stuck = False
        self.features_requested = []
        self.interaction = InventoryInteraction(self)
        self.executor = SimpleNamespace(interaction=self.interaction)

    def prepare_input(self):
        self.events.append(('prepare',))

    def info_set(self, *args):
        pass

    def route_anchor(self, frame):
        return ((Box(720, 810, 150, 150), (720, 810))
                if self.state in ('map', 'selected_map', 'tracking_map') else None)

    def in_team_and_world(self):
        return self.state == 'world'

    def send_key(self, key, **kwargs):
        self.events.append(('key', key))
        if key == 'esc':
            if self.state == 'world' or self.state == 'unknown':
                raise AssertionError(f'Esc must never be sent in {self.state}')
            if not self.overlay_stuck:
                self.state = {'selected_map': 'map', 'map': 'world',
                              'tracking_map': 'materials'}.get(self.state, 'world')
        elif key == 'm' and self.state == 'map':
            self.state = 'world'
        elif key == 'm' and self.state == 'world':
            self.state = 'map'
        elif key == self.key_config['Bag Key'] and self.state == 'world':
            self.state = 'weapons'
        else:
            raise AssertionError(f'Unexpected key {key!r} in {self.state}')

    def wait_in_team_and_world(self, **kwargs):
        self.events.append(('world_check', self.state))
        if self.state != 'world':
            raise RuntimeError('Not in the world')
        return True

    def wait_until(self, predicate, **kwargs):
        for _ in range(4):
            if value := predicate():
                return value
        if kwargs.get('raise_if_not_found'):
            raise RuntimeError('State did not appear')
        return False

    def next_frame(self):
        # Captured pixels change when the simulated UI layer changes. OCR is
        # still injected independently; this is not a template-matching test.
        states = ('unknown', 'map', 'selected_map', 'tracking_map', 'world',
                  'weapons', 'materials', 'selected', 'terminal')
        self.frame[10, 10, 0] = states.index(self.state) if self.state in states else 0
        return self.frame

    def sleep(self, duration):
        self.elapsed += duration

    def find_feature(self, name, **kwargs):
        # Recognition is injected here; no claim about the black fixture's pixels.
        self.features_requested.append((name, kwargs.get('use_gray_scale', False)))
        if self.state == 'weapons' and name == self.tab_feature:
            box = self.TAB
        elif (self.state in ('materials', 'selected') and name == 'scarletthorn_bag_item'
              and self.page == self.item_page):
            box = self.ITEM
        else:
            return []
        return [Box(box.x / 1.5, box.y / 1.5, box.width / 1.5,
                    box.height / 1.5, confidence=.96, name=name)]

    def ocr(self, *, frame, box):
        if (box.x, box.y) == (35, 25):
            if self.state == 'weapons':
                return [Box(50, 35, 180, 35, name='武器 10/2000')]
            if self.state in ('materials', 'selected'):
                return [Box(50, 35, 180, 35, name='素材 28/2000')]
            return []
        if (box.x, box.y) == (1300, 105) and self.state == 'selected':
            name = self.detail_names.popleft() if self.detail_names else self.last_detail_name
            self.events.append(('detail', name))
            return [Box(1380, 125, 320, 45, name=name)]
        if (box.x, box.y) == (1310, 350) and self.state == 'selected':
            texts = self.count_texts.popleft() if self.count_texts else ()
            self.events.append(('count', texts))
            return [Box(1330, 365, 220, 40, name=text) for text in texts]
        if box.x == 1280 and box.height == 1080 and self.state == 'selected':
            return [Box(self.SOURCE.x, self.SOURCE.y, self.SOURCE.width,
                        self.SOURCE.height, name=self.source_text), self.USE]
        if box.x == 1280 and box.height == 250 and self.state == 'tracking_map':
            return [Box(1380, 40, 400, 55, name='红针晶簇富集区域')]
        return []

    def click_relative(self, x, y, **kwargs):
        x, y = x * 1920, y * 1080
        for category, box in (('materials', self.TAB), ('item', self.ITEM),
                              ('source', self.SOURCE), ('use', self.USE)):
            if box.x <= x <= box.x + box.width and box.y <= y <= box.y + box.height:
                self.events.append(('click', category))
                self.state = {'materials': 'materials', 'item': 'selected',
                              'source': 'tracking_map', 'use': 'used'}[category]
                return
        raise AssertionError(f'Unexpected click {(x, y)}')

    def thumb(self, frame):
        return Box(1228, self.thumb_top, 6, self.thumb_height)


class TestGatheringInventoryFlow(unittest.TestCase):
    def test_bag_icon_ocr_before_category_does_not_hide_materials_header(self):
        labels = [Box(53, 52, 16, 20, name='日', confidence=.52),
                  Box(83, 52, 153, 20, name='素材 149/1000', confidence=.96)]
        task = SimpleNamespace(frame=np.zeros((1080, 1920, 3), np.uint8), ocr=lambda **_: labels)
        self.assertEqual('素材', route_task.ScarletthornTask.inventory_header(task))
        labels.append(Box(270, 52, 54, 20, name='武器', confidence=.95))
        self.assertIsNone(route_task.ScarletthornTask.inventory_header(task))

    def run_flow(self, task):
        with patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
            task.open_scarletthorn_tracking_from_bag()

    def clicks(self, task):
        return [event[1] for event in task.events if event[0] == 'click']

    def test_inventory_verification_reads_two_equal_counts_without_opening_tracking(self):
        self.assertTrue(callable(getattr(route_task.ScarletthornTask,
                                         'read_selected_scarletthorn_count', None)))
        task = InventoryTask(count_texts=(('拥 有 1 1',), ('拥有11',)))
        with TemporaryDirectory() as folder:
            task.artifact_directory = Path(folder)
            with patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
                count = task.open_scarletthorn_tracking_from_bag(open_tracking=False)
            self.assertEqual(11, count)
            self.assertEqual(11, task._last_inventory_count)
            self.assertEqual('selected', task.state)
            self.assertEqual(['materials', 'item'], self.clicks(task))
            self.assertEqual(1, len(list(Path(folder).glob('inventory-selected-*.png'))))
        detail_events = [i for i, event in enumerate(task.events) if event[0] == 'detail']
        count_events = [i for i, event in enumerate(task.events) if event[0] == 'count']
        self.assertEqual(2, len(count_events))
        self.assertLess(detail_events[-1], count_events[0])

    def test_invalid_or_changing_inventory_counts_never_open_tracking_or_guess_zero(self):
        cases = (
            ((), ()),
            (('11',), ('11',)),
            (('拥有11个',), ('拥有11个',)),
            (('拥有1000000000',), ('拥有1000000000',)),
            (('拥有11', '拥有11'), ('拥有11',)),
            (('拥有11',), ('拥有12',)),
        )
        for texts in cases:
            with self.subTest(texts=texts):
                task = InventoryTask(count_texts=texts)
                with patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
                    with self.assertRaisesRegex(RuntimeError, '库存|拥有'):
                        task.open_scarletthorn_tracking_from_bag()
                self.assertEqual(['materials', 'item'], self.clicks(task))
                self.assertFalse(hasattr(task, '_last_inventory_count'))

    def test_an_explicit_zero_inventory_count_is_valid(self):
        task = InventoryTask(count_texts=(('拥有0',), ('拥有0',)))
        with patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
            self.assertEqual(0, task.open_scarletthorn_tracking_from_bag(open_tracking=False))
        self.assertEqual(0, task._last_inventory_count)

    def test_default_tracking_preserves_flow_and_records_the_inventory_count(self):
        task = InventoryTask()
        self.assertIsNone(self.run_flow(task))
        self.assertEqual('tracking_map', task.state)
        self.assertEqual(11, task._last_inventory_count)
        self.assertEqual(['materials', 'item', 'source'], self.clicks(task))

    def test_untracked_map_opens_configured_bag_and_verified_material_source(self):
        task = InventoryTask(bag_key='i')
        self.run_flow(task)
        self.assertEqual('tracking_map', task.state)
        self.assertEqual(['esc', 'i'], [e[1] for e in task.events if e[0] == 'key'])
        self.assertEqual(['materials', 'item', 'source'], self.clicks(task))
        item_index = task.events.index(('click', 'item'))
        source_index = task.events.index(('click', 'source'))
        self.assertEqual([('detail', '红针晶簇')] * 2,
                         [e for e in task.events[item_index:source_index] if e[0] == 'detail'])

    def test_both_material_tab_appearances_are_searched_in_gray(self):
        for appearance in ('scarletthorn_materials_tab', 'scarletthorn_materials_tab_unselected'):
            with self.subTest(appearance=appearance):
                task = InventoryTask(tab_feature=appearance)
                self.run_flow(task)
                for name in ('scarletthorn_materials_tab', 'scarletthorn_materials_tab_unselected'):
                    self.assertIn((name, True), task.features_requested)
                self.assertEqual(['materials', 'item', 'source'], self.clicks(task))

    def test_selected_map_may_require_two_close_keys_before_world(self):
        task = InventoryTask(state='selected_map')
        self.run_flow(task)
        self.assertEqual(['esc', 'esc', 'b'], [e[1] for e in task.events if e[0] == 'key'])

    def test_material_tracking_map_can_return_to_underlying_inventory(self):
        task = InventoryTask(state='tracking_map')
        self.run_flow(task)
        self.assertEqual('tracking_map', task.state)
        self.assertEqual(['esc'], [e[1] for e in task.events if e[0] == 'key'])

    def test_already_open_materials_need_no_bag_or_map_hotkeys(self):
        task = InventoryTask(state='materials')
        self.run_flow(task)
        self.assertEqual([], [e for e in task.events if e[0] == 'key'])
        self.assertEqual(['item', 'source'], self.clicks(task))

    def test_incorrect_or_changing_detail_name_never_clicks_source_or_use(self):
        for names in (('植珀',), ('红针晶簇', '植珀')):
            with self.subTest(names=names):
                task = InventoryTask(detail_names=names)
                with self.assertRaisesRegex(RuntimeError, '名称'):
                    self.run_flow(task)
                self.assertEqual(['materials', 'item', 'item'], self.clicks(task))
                self.assertFalse(hasattr(task, '_last_inventory_count'))

    def test_delayed_detail_updates_without_a_second_item_click(self):
        task = InventoryTask(detail_names=('栖云翼', '栖云翼', '红针晶簇', '红针晶簇'))

        self.run_flow(task)

        self.assertEqual(['materials', 'item', 'source'], self.clicks(task))
        self.assertEqual([('detail', name) for name in
                          ('栖云翼', '栖云翼', '红针晶簇', '红针晶簇')],
                         [e for e in task.events if e[0] == 'detail'])
        self.assertEqual(11, task._last_inventory_count)

    def test_two_second_detail_delay_waits_up_to_three_seconds_without_reclick(self):
        task = InventoryTask(state='materials',
                             detail_names=('栖云翼',) * 11 + ('红针晶簇', '红针晶簇'))

        self.run_flow(task)

        self.assertEqual(['item', 'source'], self.clicks(task))
        self.assertGreaterEqual(task.elapsed, 2.4)
        self.assertEqual(11, task._last_inventory_count)

    def test_already_selected_material_is_verified_twice_without_reclicking(self):
        task = InventoryTask(state='selected')

        self.run_flow(task)

        self.assertEqual(['source'], self.clicks(task))
        self.assertEqual([('detail', '红针晶簇')] * 2,
                         [event for event in task.events if event[0] == 'detail'])
        self.assertEqual(11, task._last_inventory_count)

    def test_detail_confirmation_requires_two_consecutive_exact_names(self):
        task = InventoryTask(detail_names=('红针晶簇', '栖云翼', '红针晶簇', '红针晶簇'))

        self.run_flow(task)

        details = [e for e in task.events if e[0] == 'detail']
        self.assertEqual(4, len(details))
        self.assertEqual([('detail', '红针晶簇')] * 2, details[-2:])
        self.assertEqual(['materials', 'item', 'source'], self.clicks(task))

    def test_one_retry_relocates_the_unique_item_instead_of_reusing_old_coordinates(self):
        task = InventoryTask()
        read, locate = task.ocr, task.inventory_features
        relocations = []
        def detail(*, frame, box):
            if ((box.x, box.y) == (1300, 105)
                    and self.clicks(task).count('item') == 1):
                task.events.append(('detail', '栖云翼'))
                return [Box(1380, 125, 320, 45, name='栖云翼')]
            return read(frame=frame, box=box)
        def fresh_location(names, bounds, **kwargs):
            if names == ('scarletthorn_bag_item',) and task.state == 'selected':
                task.ITEM = Box(410, 360, 54, 54)
                relocations.append(task.ITEM)
                return [task.ITEM]
            return locate(names, bounds, **kwargs)
        task.ocr, task.inventory_features = detail, fresh_location

        self.run_flow(task)

        self.assertEqual(1, len(relocations))
        self.assertEqual(['materials', 'item', 'item', 'source'], self.clicks(task))
        self.assertEqual(16, [e for e in task.events if e[0] == 'detail'].count(('detail', '栖云翼')))
        self.assertEqual(11, task._last_inventory_count)

    def test_missing_or_ambiguous_retry_item_stops_without_a_blind_second_click(self):
        for count in (0, 2):
            with self.subTest(matches=count):
                task = InventoryTask(detail_names=('栖云翼',))
                locate = task.inventory_features
                def candidates(names, bounds, **kwargs):
                    if names == ('scarletthorn_bag_item',) and task.state == 'selected':
                        return [task.ITEM] * count
                    return locate(names, bounds, **kwargs)
                task.inventory_features = candidates

                with self.assertRaisesRegex(RuntimeError, '唯一.*图标'):
                    self.run_flow(task)

                self.assertEqual(['materials', 'item'], self.clicks(task))
                self.assertFalse(hasattr(task, '_last_inventory_count'))

    def test_similar_source_label_cannot_fall_back_to_use(self):
        task = InventoryTask(source_text='富集区采集获得（推荐）')
        with self.assertRaisesRegex(RuntimeError, '富集区采集获得'):
            self.run_flow(task)
        self.assertEqual(['materials', 'item'], self.clicks(task))

    def test_item_on_a_later_page_is_found_by_real_scrollbar_drag(self):
        task = InventoryTask(item_page=2)
        self.run_flow(task)
        self.assertEqual('tracking_map', task.state)
        self.assertEqual(2, sum(e[0] == 'down' for e in task.interaction.events))
        self.assertEqual(2, sum(e[0] == 'up' for e in task.interaction.events))
        self.assertNotIn('use', self.clicks(task))

    def test_initial_scrolled_page_resets_to_top_before_search(self):
        task = InventoryTask(item_page=0)
        task.page, task.thumb_top = 4, 400
        self.run_flow(task)
        self.assertEqual(0, task.page)
        moves = [e for e in task.interaction.events if e[0] == 'move']
        self.assertEqual(6, len(moves))
        self.assertAlmostEqual((138 + task.thumb_height / 2) / 1.5, moves[-1][2])

    def test_cached_jump_waits_for_delayed_item_without_resetting_to_top(self):
        task = InventoryTask(state='materials', item_page=2)
        task._inventory_thumb_fraction = (300 - 138) / (905 - 138 - task.thumb_height)
        drag, find = task.drag_inventory_thumb, task.find_feature
        ready = [None]
        def cached_drag(thumb, target):
            self.assertGreater(target, 250, 'Cached hit must not fall back to a top reset.')
            drag(thumb, target)
            ready[0] = task.elapsed + 2.15
        def delayed_find(name, **kwargs):
            if ready[0] is not None and task.elapsed >= ready[0]:
                task.page = 2
            return find(name, **kwargs)
        task.drag_inventory_thumb, task.find_feature = cached_drag, delayed_find

        with patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
            self.assertEqual(11, task.open_scarletthorn_tracking_from_bag(open_tracking=False))

        self.assertEqual(1, sum(e[0] == 'down' for e in task.interaction.events))
        self.assertEqual(['item'], self.clicks(task))
        self.assertGreaterEqual(task.elapsed, 3.15)

    def test_scrolling_waits_for_unknown_category_without_more_inputs(self):
        for stage in ('cached', 'top', 'next'):
            with self.subTest(stage=stage):
                task = InventoryTask(state='materials', item_page=1 if stage != 'top' else 0)
                if stage == 'cached':
                    task._inventory_thumb_fraction = .25
                elif stage == 'top':
                    task.page, task.thumb_top = 4, 400
                drag, read = task.drag_inventory_thumb, task.ocr
                blank_until = [None]
                def delayed_drag(thumb, target):
                    drag(thumb, target)
                    blank_until[0] = task.elapsed + .6
                def ocr(*, frame, box):
                    if ((box.x, box.y) == (35, 25) and blank_until[0] is not None
                            and task.elapsed < blank_until[0]):
                        return []
                    return read(frame=frame, box=box)
                task.drag_inventory_thumb, task.ocr = delayed_drag, ocr
                with patch('time.monotonic', side_effect=lambda: task.elapsed), \
                        patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
                    self.assertEqual(11, task.open_scarletthorn_tracking_from_bag(open_tracking=False))
                self.assertEqual(1, sum(e[0] == 'down' for e in task.interaction.events))
                self.assertEqual(['item'], self.clicks(task))
                self.assertGreaterEqual(task.elapsed, blank_until[0])

    def test_cached_category_unknown_timeout_is_bounded_without_new_drag_or_click(self):
        task = InventoryTask(state='materials', item_page=1)
        task._inventory_thumb_fraction = .25
        drag, read = task.drag_inventory_thumb, task.ocr
        started = [None]
        def delayed_drag(thumb, target):
            drag(thumb, target)
            started[0] = task.elapsed
        def ocr(*, frame, box):
            if (box.x, box.y) == (35, 25) and started[0] is not None:
                return []
            return read(frame=frame, box=box)
        task.drag_inventory_thumb, task.ocr = delayed_drag, ocr
        with patch('time.monotonic', side_effect=lambda: task.elapsed), \
                patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
            with self.assertRaisesRegex(RuntimeError, '未能识别.*分类'):
                task.open_scarletthorn_tracking_from_bag(open_tracking=False)
        self.assertGreaterEqual(task.elapsed - started[0], 2.99)
        self.assertLessEqual(task.elapsed - started[0], 3.01)
        self.assertEqual(1, sum(e[0] == 'down' for e in task.interaction.events))
        self.assertEqual([], self.clicks(task))

    def test_cached_explicit_other_category_stops_immediately(self):
        task = InventoryTask(state='materials', item_page=1)
        task._inventory_thumb_fraction = .25
        drag, read = task.drag_inventory_thumb, task.ocr
        started = [None]
        def changed_drag(thumb, target):
            drag(thumb, target)
            started[0] = task.elapsed
        def ocr(*, frame, box):
            if (box.x, box.y) == (35, 25) and started[0] is not None:
                return [Box(50, 35, 180, 35, name='武器 10/2000')]
            return read(frame=frame, box=box)
        task.drag_inventory_thumb, task.ocr = changed_drag, ocr
        with patch('time.monotonic', side_effect=lambda: task.elapsed), \
                patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
            with self.assertRaisesRegex(RuntimeError, '分类发生变化'):
                task.open_scarletthorn_tracking_from_bag(open_tracking=False)
        self.assertEqual(started[0], task.elapsed)
        self.assertEqual(1, sum(e[0] == 'down' for e in task.interaction.events))
        self.assertEqual([], self.clicks(task))

    def test_partial_top_reset_at_181_is_rechecked_then_dragged_to_top(self):
        task = InventoryTask(state='materials', item_page=0)
        task.page, task.thumb_top = 4, 400
        drag = task.drag_inventory_thumb
        calls = []
        def partial_reset(thumb, target):
            calls.append(thumb.y)
            drag(thumb, target)
            if len(calls) == 1:
                task.thumb_top, task.page = 181, 3
        task.drag_inventory_thumb = partial_reset

        with patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
            self.assertEqual(11, task.open_scarletthorn_tracking_from_bag(open_tracking=False))

        self.assertEqual([400, 181], calls)
        self.assertEqual(['item'], self.clicks(task))

    def test_reset_with_no_observed_progress_stops_without_repeated_drags(self):
        task = InventoryTask(state='materials', item_page=0)
        task.page, task.thumb_top = 4, 400
        task.interaction.stuck = True

        with patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
            with self.assertRaisesRegex(RuntimeError, '回到开头'):
                task.open_scarletthorn_tracking_from_bag(open_tracking=False)

        self.assertEqual(1, sum(e[0] == 'down' for e in task.interaction.events))
        self.assertGreaterEqual(task.elapsed, 3)
        self.assertLessEqual(task.elapsed, 4.01)
        self.assertEqual([], self.clicks(task))

    def test_missing_item_stops_at_the_page_limit_without_other_item_clicks(self):
        task = InventoryTask(item_page=None)
        # A short handle reaches neither the bottom nor the item within 64 pages.
        task.thumb_height = 10
        with self.assertRaisesRegex(RuntimeError, '未找到红针晶簇'):
            self.run_flow(task)
        self.assertEqual(['materials'], self.clicks(task))
        self.assertEqual(64, sum(e[0] == 'down' for e in task.interaction.events))
        self.assertEqual(64, sum(e[0] == 'up' for e in task.interaction.events))

    def test_stalled_scrollbar_stops_without_blind_item_clicks(self):
        task = InventoryTask(item_page=None)
        task.interaction.stuck = True
        with self.assertRaisesRegex(RuntimeError, '未能向下滚动'):
            self.run_flow(task)
        self.assertEqual(['materials'], self.clicks(task))
        self.assertEqual((['down'] + ['move'] * 6 + ['up']) * 2,
                         [e[0] for e in task.interaction.events])

    def test_delayed_scroll_frame_is_reobserved_before_reporting_stalled(self):
        task = InventoryTask(item_page=1)
        original = task.thumb
        delayed = False
        def thumb(frame):
            nonlocal delayed
            if task.page == 1 and not delayed:
                delayed = True
                return Box(1228, 138, 6, 80)
            return original(frame)
        task.thumb = thumb
        self.run_flow(task)
        self.assertEqual('tracking_map', task.state)
        self.assertTrue(delayed)

    def test_drag_failure_releases_the_mouse_button(self):
        task = InventoryTask(state='materials')
        task.interaction.move_error = RuntimeError('drag interrupted')
        with self.assertRaisesRegex(RuntimeError, 'drag interrupted'):
            task.drag_inventory_thumb(Box(1228, 200, 6, 80), 400)
        self.assertEqual(['down', 'move', 'up'], [e[0] for e in task.interaction.events])
        self.assertEqual([], self.clicks(task))

    def test_drag_waits_after_press_then_moves_in_six_linear_steps_before_release(self):
        events = []
        task = SimpleNamespace(
            frame=np.zeros((720, 1280, 3), dtype=np.uint8),
            inventory_header=lambda: '素材', prepare_input=lambda: events.append(('prepare',)),
            sleep=lambda seconds: events.append(('sleep', seconds)),
            next_frame=lambda: events.append(('frame',)),
            executor=SimpleNamespace(interaction=SimpleNamespace(
                mouse_down=lambda x, y: events.append(('down', x, y)),
                move=lambda x, y: events.append(('move', x, y)),
                mouse_up=lambda: events.append(('up',)))))
        route_task.ScarletthornTask.drag_inventory_thumb(task, Box(1228, 200, 6, 80), 420)
        self.assertEqual(('prepare',), events[0])
        self.assertEqual(('down', 1231 / 1.5, 160), events[1])
        self.assertEqual(('sleep', .15), events[2])
        moves = [event for event in events if event[0] == 'move']
        self.assertEqual(6, len(moves))
        for index, event in enumerate(moves, 1):
            self.assertAlmostEqual(1231 / 1.5, event[1])
            self.assertAlmostEqual((240 + 180 * index / 6) / 1.5, event[2])
        self.assertEqual(6, events.count(('sleep', .05)))
        self.assertEqual([('sleep', .1), ('up',), ('sleep', .45), ('frame',)], events[-4:])

    def test_drag_interrupted_during_press_wait_releases_without_moving(self):
        task = InventoryTask(state='materials')
        def interrupted_wait(seconds):
            raise RuntimeError('press wait interrupted')
        task.sleep = interrupted_wait
        with self.assertRaisesRegex(RuntimeError, 'press wait interrupted'):
            task.drag_inventory_thumb(Box(1228, 200, 6, 80), 400)
        self.assertEqual(['down', 'up'], [e[0] for e in task.interaction.events])


class TestInventoryRetryRecovery(unittest.TestCase):
    def test_retry_closes_a_known_inventory_with_escape(self):
        task = InventoryTask(state='materials', bag_key='v')
        self.assertTrue(route_task.ScarletthornTask.close_inventory_if_open(task))
        self.assertEqual('world', task.state)
        self.assertEqual(['esc'], [e[1] for e in task.events if e[0] == 'key'])

    def test_retry_does_not_toggle_the_bag_from_other_screens(self):
        task = SimpleNamespace(inventory_header=lambda: None)
        self.assertFalse(route_task.ScarletthornTask.close_inventory_if_open(task))


class TestInventoryOverlayRecovery(unittest.TestCase):
    def test_overlay_closing_rechecks_the_screen_after_input_preparation(self):
        for native in (False, True):
            with self.subTest(native=native):
                task = InventoryTask(state='map')
                task._native_tracking = native
                task.ocr = lambda **kwargs: ([Box(1480, 960, 250, 60, name='切换地图')]
                    if task.state == 'map' and (kwargs['box'].x, kwargs['box'].y) == (1410, 925) else [])
                task.prepare_input = lambda: setattr(task, 'state', 'world')
                self.assertEqual('world', task.leave_overlays())
                self.assertEqual([], [e for e in task.events if e[0] == 'key'])

    def test_same_old_map_pixels_do_not_authorize_escape_when_title_ocr_flickers(self):
        task = InventoryTask(state='selected_map')
        task._native_tracking = True
        task.overlay_stuck = True
        reads = [0]
        def ocr(*, frame, box):
            if (box.x, box.y) == (1280, 0):
                reads[0] += 1
                if reads[0] <= 2:
                    return [Box(1400, 40, 400, 60, name='红针晶簇富集区域')]
            if (box.x, box.y) == (1410, 925):
                return [Box(1480, 960, 250, 60, name='切换地图')]
            return []
        task.ocr = ocr
        with patch('time.monotonic', side_effect=lambda: task.elapsed):
            with self.assertRaisesRegex(RuntimeError, '界面|恢复'):
                task.leave_overlays()
        self.assertEqual(['esc'], [e[1] for e in task.events if e[0] == 'key'])

    def test_same_old_inventory_does_not_authorize_escape_when_category_ocr_changes(self):
        task = InventoryTask(state='materials')
        task._native_tracking = True
        task.overlay_stuck = True
        reads = [0]
        def header():
            reads[0] += 1
            return '素材' if reads[0] <= 2 else '武器'
        task.inventory_header = header
        with patch('time.monotonic', side_effect=lambda: task.elapsed):
            with self.assertRaisesRegex(RuntimeError, '界面|恢复'):
                task.leave_overlays()
        self.assertEqual(['esc'], [e[1] for e in task.events if e[0] == 'key'])

    def test_transient_world_after_escape_is_not_reported_as_overlay_closed(self):
        task = InventoryTask(state='map')
        task._native_tracking = True
        task.ocr = lambda **kwargs: ([Box(1480, 960, 250, 60, name='切换地图')]
            if task.state == 'map' and (kwargs['box'].x, kwargs['box'].y) == (1410, 925) else [])
        original_sleep = task.sleep
        def sleep(seconds):
            original_sleep(seconds)
            if task.state == 'world':
                task.state = 'terminal'
        task.sleep = sleep
        with patch('time.monotonic', side_effect=lambda: task.elapsed):
            with self.assertRaisesRegex(RuntimeError, '界面|恢复'):
                task.leave_overlays()
        self.assertEqual(['esc'], [e[1] for e in task.events if e[0] == 'key'])

    def test_native_close_waits_for_two_second_delayed_layer_changes(self):
        class DelayedLayers(InventoryTask):
            def __init__(self):
                super().__init__(state='selected_map')
                self._native_tracking = True
                self.pending = None

            def ocr(self, *, frame, box):
                if self.state == 'selected_map' and (box.x, box.y) == (1280, 0):
                    return [Box(1400, 40, 400, 60, name='红针晶簇富集区域')]
                if self.state == 'map' and (box.x, box.y) == (1410, 925):
                    return [Box(1480, 960, 250, 60, name='切换地图')]
                return super().ocr(frame=frame, box=box)

            def next_frame(self):
                if self.pending and self.elapsed >= self.pending[1]:
                    self.state = self.pending[0]
                    self.pending = None
                return super().next_frame()

            def send_key(self, key, **kwargs):
                self.assert_no_duplicate_escape()
                self.events.append(('key', key))
                assert key == 'esc'
                target = {'selected_map': 'map', 'map': 'materials', 'materials': 'world'}[self.state]
                self.pending = (target, self.elapsed + 2.15)
                self.sleep(kwargs.get('after_sleep', 0))

            def assert_no_duplicate_escape(self):
                if self.pending:
                    raise AssertionError('A second Escape was sent before the visible layer changed.')

        for allow_inventory, result, presses in ((False, 'world', 3), (True, 'inventory', 2)):
            with self.subTest(allow_inventory=allow_inventory):
                task = DelayedLayers()
                with patch('time.monotonic', side_effect=lambda: task.elapsed):
                    self.assertEqual(result, task.leave_overlays(allow_inventory=allow_inventory))
                self.assertEqual(['esc'] * presses, [e[1] for e in task.events if e[0] == 'key'])
                self.assertLess(task.elapsed, 8)

    def test_native_stuck_map_is_not_closed_repeatedly_on_the_same_old_frame(self):
        task = InventoryTask(state='map')
        task._native_tracking = True
        task.overlay_stuck = True
        task.ocr = lambda **kwargs: ([Box(1480, 960, 250, 60, name='切换地图')]
                                    if (kwargs['box'].x, kwargs['box'].y) == (1410, 925) else [])

        with patch('time.monotonic', side_effect=lambda: task.elapsed):
            with self.assertRaisesRegex(RuntimeError, '界面|恢复'):
                task.leave_overlays()

        self.assertEqual(['esc'], [e[1] for e in task.events if e[0] == 'key'])
        self.assertLessEqual(task.elapsed, 8.01)

    def test_world_stops_without_sending_escape(self):
        self.assertTrue(callable(getattr(route_task.ScarletthornTask, 'leave_overlays', None)))
        task = InventoryTask(state='world')
        self.assertEqual('world', task.leave_overlays())
        self.assertEqual([], [e for e in task.events if e[0] == 'key'])

    def test_selected_map_closes_two_layers_then_stops_at_world(self):
        task = InventoryTask(state='selected_map')
        self.assertEqual('world', task.leave_overlays())
        self.assertEqual(['esc', 'esc'], [e[1] for e in task.events if e[0] == 'key'])

    def test_map_from_bag_can_stop_at_inventory_or_continue_to_world(self):
        for allow_inventory, expected, presses in ((True, 'inventory', 1), (False, 'world', 2)):
            with self.subTest(allow_inventory=allow_inventory):
                task = InventoryTask(state='tracking_map')
                self.assertEqual(expected, task.leave_overlays(allow_inventory=allow_inventory))
                self.assertEqual(['esc'] * presses,
                                 [e[1] for e in task.events if e[0] == 'key'])

    def test_unknown_screen_times_out_without_blind_escape(self):
        task = InventoryTask(state='unknown')
        with patch('time.monotonic', side_effect=lambda: task.elapsed):
            with self.assertRaisesRegex(RuntimeError, '界面|恢复'):
                task.leave_overlays()
        self.assertEqual([], [e for e in task.events if e[0] == 'key'])
        self.assertLessEqual(task.elapsed, 8.01)

    def test_a_stuck_verified_map_sends_only_one_escape_before_waiting(self):
        task = InventoryTask(state='map')
        task.overlay_stuck = True
        with self.assertRaisesRegex(RuntimeError, '界面|恢复'):
            task.leave_overlays()
        self.assertEqual(['esc'], [e[1] for e in task.events if e[0] == 'key'])

    def test_safe_return_leaves_map_and_bag_before_opening_its_route_map(self):
        task = InventoryTask(state='tracking_map')
        task._safe_beacon = ('beacon', ('小型信标',))
        def travel(**kwargs):
            self.assertEqual('map', task.state)
            task.state = 'world'
        task.select_start_beacon = travel
        route_task.ScarletthornTask.return_to_safe_beacon(task)
        self.assertEqual(['esc', 'esc', 'm', 'm'],
                         [e[1] for e in task.events if e[0] == 'key'])
        self.assertEqual('map', task.state)


if __name__ == '__main__':
    unittest.main()
