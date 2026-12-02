"""Inventory orchestration only; real matching lives in InventoryVision tests."""

from collections import deque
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

    def mouse_down(self, x, y):
        self.events.append(('down', x, y))

    def move(self, x, y):
        self.events.append(('move', x, y))
        if self.move_error:
            raise self.move_error
        if not self.stuck:
            old = self.task.thumb_top
            self.task.thumb_top = y * 1.5 - self.task.thumb_height / 2
            self.task.page = 0 if self.task.thumb_top < old else self.task.page + 1

    def mouse_up(self):
        self.events.append(('up',))


class InventoryTask:
    """Supply observed states to the real production control methods, never a GUI."""

    inventory_header = route_task.ScarletthornTask.inventory_header
    inventory_features = route_task.ScarletthornTask.inventory_features
    drag_inventory_thumb = route_task.ScarletthornTask.drag_inventory_thumb
    open_scarletthorn_tracking_from_bag = route_task.ScarletthornTask.open_scarletthorn_tracking_from_bag

    TAB = Box(48, 477, 48, 48)
    ITEM = Box(210, 240, 54, 54)
    SOURCE = Box(1390, 610, 350, 45, name='富集区采集获得')
    USE = Box(1650, 980, 140, 45, name='使用')

    def __init__(self, *, state='map', bag_key='b', item_page=0,
                 tab_feature='scarletthorn_materials_tab_unselected',
                 detail_names=('红针晶簇', '红针晶簇'), source_text='富集区采集获得'):
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.state = state
        self.key_config = {'Bag Key': bag_key}
        self.item_page = item_page
        self.tab_feature = tab_feature
        self.detail_names = deque(detail_names)
        self.source_text = source_text
        self.page = 0
        self.thumb_top = 138
        self.thumb_height = 80
        self.events = []
        self.features_requested = []
        self.interaction = InventoryInteraction(self)
        self.executor = SimpleNamespace(interaction=self.interaction)

    def prepare_input(self):
        self.events.append(('prepare',))

    def info_set(self, *args):
        pass

    def route_anchor(self, frame):
        return (Box(720, 810, 150, 150), (720, 810)) if self.state == 'map' else None

    def send_key(self, key, **kwargs):
        self.events.append(('key', key))
        if key == 'm' and self.state == 'map':
            self.state = 'world'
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
        return self.frame

    def sleep(self, duration):
        pass

    def find_feature(self, name, **kwargs):
        # Recognition is injected here; no claim about the black fixture's pixels.
        self.features_requested.append((name, kwargs.get('use_gray_scale', False)))
        if self.state == 'weapons' and name == self.tab_feature:
            box = self.TAB
        elif (self.state == 'materials' and name == 'scarletthorn_bag_item'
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
            name = self.detail_names.popleft() if self.detail_names else '红针晶簇'
            self.events.append(('detail', name))
            return [Box(1380, 125, 320, 45, name=name)]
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
    def run_flow(self, task):
        with patch.object(route_task, 'inventory_scroll_thumb', side_effect=task.thumb):
            task.open_scarletthorn_tracking_from_bag()

    def clicks(self, task):
        return [event[1] for event in task.events if event[0] == 'click']

    def test_untracked_map_opens_configured_bag_and_verified_material_source(self):
        task = InventoryTask(bag_key='i')
        self.run_flow(task)
        self.assertEqual('tracking_map', task.state)
        self.assertEqual(['m', 'i'], [e[1] for e in task.events if e[0] == 'key'])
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
        task = InventoryTask()
        original = task.send_key
        first = True
        def send(key, **kwargs):
            nonlocal first
            if key == 'm' and first:
                first = False
                task.events.append(('key', key))
                return
            original(key, **kwargs)
        task.send_key = send
        self.run_flow(task)
        self.assertEqual(['m', 'm', 'b'], [e[1] for e in task.events if e[0] == 'key'])

    def test_material_tracking_map_can_return_to_underlying_inventory(self):
        task = InventoryTask()
        original = task.send_key
        def send(key, **kwargs):
            if key == 'm' and task.state == 'map':
                task.events.append(('key', key))
                task.state = 'materials'
                return
            original(key, **kwargs)
        task.send_key = send
        self.run_flow(task)
        self.assertEqual('tracking_map', task.state)
        self.assertEqual(['m'], [e[1] for e in task.events if e[0] == 'key'])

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
                self.assertEqual(['materials', 'item'], self.clicks(task))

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
        self.assertEqual(1, len(moves))
        self.assertAlmostEqual((138 + task.thumb_height / 2) / 1.5, moves[0][2])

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
        self.assertEqual(['down', 'move', 'up'] * 2, [e[0] for e in task.interaction.events])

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


class TestInventoryRetryRecovery(unittest.TestCase):
    def test_retry_closes_a_known_inventory_with_its_configured_key(self):
        events = []
        task = SimpleNamespace(inventory_header=lambda: '素材', key_config={'Bag Key': 'v'},
            prepare_input=lambda: events.append('focus'),
            send_key=lambda key, **kwargs: events.append(key),
            wait_in_team_and_world=lambda **kwargs: events.append('world'))
        self.assertTrue(route_task.ScarletthornTask.close_inventory_if_open(task))
        self.assertEqual(['focus', 'v', 'world'], events)

    def test_retry_does_not_toggle_the_bag_from_other_screens(self):
        task = SimpleNamespace(inventory_header=lambda: None)
        self.assertFalse(route_task.ScarletthornTask.close_inventory_if_open(task))


if __name__ == '__main__':
    unittest.main()
