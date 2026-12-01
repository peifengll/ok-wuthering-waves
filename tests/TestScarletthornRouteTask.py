from pathlib import Path
import unittest
from types import SimpleNamespace
import json
import tempfile

import cv2

from tests.TestGatheringMapVision import FeatureTask
from src.task.gathering.route_task import Task
from src.task.gathering.navigation import Point
from ok import Box
from src.task.gathering.receipts import ScarletthornReceipts


FIXTURES = Path(__file__).resolve().parent / 'images/gathering'


class TestScarletthornRouteTask(unittest.TestCase):
    def receipt_task(self, readings):
        events, logs = [], []
        sequence = iter(readings)
        def loot():
            texts = next(sequence, [])
            events.append(('ocr', tuple(texts)))
            return texts
        frame = cv2.imread(str(FIXTURES.parents[2] / 'ok_templates/scarletthorn-nodes-close.png'))
        task = SimpleNamespace(frame=frame, next_frame=lambda: None,
            prepare_input=lambda: None, send_key=lambda *args, **kwargs: None,
            in_team_and_world=lambda: True,
            sleep=lambda duration: events.append(('wait', duration)),
            loot_texts=loot, log_info=logs.append,
            mining_attack=lambda duration, **kwargs: events.append(('attack', duration)),
            screenshot=lambda *args, **kwargs: None)
        return task, events, logs

    def test_separate_two_then_one_receipts_sum_without_attacking_during_clear_wait(self):
        receipt = '红针晶簇×1'
        task, events, logs = self.receipt_task([[], [receipt, receipt], [receipt, receipt], [], [], [receipt]])
        counter = ScarletthornReceipts()
        self.assertEqual(3, Task.mine_visible_nodes(task, counter, expected=3))
        self.assertEqual(3, counter.total)
        self.assertEqual(6, sum(event[0] == 'attack' for event in events))
        first = events.index(('ocr', (receipt, receipt)))
        next_attack = next(i for i in range(first + 1, len(events)) if events[i][0] == 'attack')
        self.assertEqual([('wait', .5), ('ocr', (receipt, receipt)),
                          ('wait', .5), ('ocr', ()), ('wait', .5), ('ocr', ())],
                         events[first + 1:next_attack])
        self.assertTrue(any('+2' in message and '2/3' in message for message in logs))
        self.assertTrue(any('+1' in message and '3/3' in message for message in logs))

    def test_late_receipt_during_clear_wait_stays_in_the_same_batch(self):
        receipt = '红针晶簇×1'
        task, events, _ = self.receipt_task([[], [receipt], [], [receipt, receipt]])
        self.assertEqual(2, Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=2))
        self.assertEqual(3, sum(event[0] == 'attack' for event in events))

    def test_persistent_receipt_times_out_without_more_attacks_or_double_counting(self):
        receipt = '红针晶簇×1'
        task, events, _ = self.receipt_task([[]] + [[receipt]] * 30)
        counter = ScarletthornReceipts()
        with self.assertRaisesRegex(RuntimeError, 'clear'):
            Task.mine_visible_nodes(task, counter, expected=3)
        self.assertEqual(3, sum(event[0] == 'attack' for event in events))
        self.assertLessEqual(sum(event[1] for event in events if event[0] == 'wait'), 8)
        self.assertEqual(1, counter.total)
        counter.start_window([])  # Error also closed the partial window.

    def test_mining_returns_only_the_new_deposit_increment(self):
        counter = ScarletthornReceipts()
        counter.start_window([])
        counter.observe(['红针晶簇×2'])
        counter.finish_window()
        task, _, _ = self.receipt_task([[], ['红针晶簇×1']])
        self.assertEqual(1, Task.mine_visible_nodes(task, counter, expected=1))
        self.assertEqual(3, counter.total)

    def test_mining_hold_preserves_duration_and_releases_without_moving_pointer(self):
        events = []
        interaction = SimpleNamespace(mouse_down=lambda **kw: events.append('down'),
            mouse_up=lambda **kw: events.append('up'))
        task = SimpleNamespace(executor=SimpleNamespace(interaction=interaction),
            sleep=lambda duration: events.append(duration))
        Task.mining_attack(task, 1.4, after_sleep=.5)
        self.assertEqual(['down', 1.4, 'up', .5], events)

    def test_interrupted_mining_hold_still_releases_the_button(self):
        events = []
        def fail(_):
            raise RuntimeError('stopped')
        task = SimpleNamespace(executor=SimpleNamespace(interaction=SimpleNamespace(
            mouse_down=lambda **kw: events.append('down'), mouse_up=lambda **kw: events.append('up'))),
            sleep=fail)
        with self.assertRaisesRegex(RuntimeError, 'stopped'):
            Task.mining_attack(task, 1.4, after_sleep=.5)
        self.assertEqual(['down', 'up'], events)

    def test_repeated_nearby_attempt_restores_the_same_coastal_beacon(self):
        actions = []
        task = SimpleNamespace(frame=None, map_position=lambda frame: Point(1210, 967),
            select_start_beacon=lambda **kwargs: actions.append(kwargs['reference']),
            prepare_input=lambda: None,
            send_key=lambda key, **kwargs: actions.append(key))
        self.assertTrue(Task.restore_nearby_tracking(task))
        self.assertEqual([Point(1128, 975), 'm'], actions)
        task.map_position = lambda frame: Point(1116, 973)
        self.assertFalse(Task.restore_nearby_tracking(task))
        self.assertEqual(2, len(actions))

    def test_tracked_area_uses_recorded_deposit_positions_before_attacking(self):
        visits = []
        def mine(counter, expected):
            if not visits or visits[-1] != Point(1224, 950):
                raise RuntimeError('The resource area center is not a deposit')
            counter.start_window([])
            counter.observe(['红针晶簇×1'] * expected)
            return counter.finish_window()
        with tempfile.TemporaryDirectory() as directory:
            task = SimpleNamespace(_start_ready=True, _tracked_target=Point(1208, 966),
                artifact_directory=directory, frame=cv2.imread(str(FIXTURES / 'scarletthorn-world-720.png')),
                info_set=lambda *args: None,
                walk_to_reference=lambda point, **kwargs: visits.append(point) or point,
                fly_to_reference=lambda point, **kwargs: visits.append(point) or point,
                next_frame=lambda: None, mine_visible_nodes=mine,
                executor=SimpleNamespace(interaction=SimpleNamespace(
                    send_key_up=lambda key: None, mouse_up=lambda key: None)),
                log_warning=lambda text: None)
            Task.run(task)
            result = json.loads((Path(directory) / 'result.json').read_text())
            self.assertEqual(3, result['confirmed_scarletthorn'])
            self.assertNotIn(Point(1208, 966), visits)
            self.assertEqual([Point(1224, 950)], visits)

    def test_western_route_requires_receipts_from_both_stops(self):
        visits, releases, infos = [], [], []
        def mine(counter, expected):
            counter.start_window([])
            counter.observe([f'红针晶簇×{expected}'])
            return counter.finish_window()
        with tempfile.TemporaryDirectory() as directory:
            task = SimpleNamespace(_start_ready=True, _tracked_target=None,
                artifact_directory=directory, frame=cv2.imread(str(FIXTURES / 'scarletthorn-world-720.png')),
                info_set=lambda name, value: infos.append(value),
                walk_to_reference=lambda point, **kwargs: visits.append(point) or point,
                next_frame=lambda: None, mine_visible_nodes=mine,
                executor=SimpleNamespace(interaction=SimpleNamespace(
                    send_key_up=lambda key: releases.append(key),
                    mouse_up=lambda key: releases.append(key))), log_warning=lambda text: None)
            Task.run(task)
            result = json.loads((Path(directory) / 'result.json').read_text())
            self.assertEqual(3, result['confirmed_scarletthorn'])
            self.assertEqual('western-camp-three', result['mode'])
            self.assertEqual(2, len(visits))
            self.assertEqual([0, 2, 3], infos)
            self.assertFalse(task._start_ready)
            self.assertEqual({'w', 'a', 's', 'd', 't', 'space', 'left', 'middle', 'right'}, set(releases))

    def test_mining_failure_does_not_write_a_success_result_and_releases_inputs(self):
        releases = []
        def fail(*args, **kwargs):
            raise RuntimeError('No confirmed loot')
        with tempfile.TemporaryDirectory() as directory:
            task = SimpleNamespace(_start_ready=True, _tracked_target=Point(1210, 965),
                artifact_directory=directory, frame=cv2.imread(str(FIXTURES / 'scarletthorn-world-720.png')),
                info_set=lambda *args: None, walk_to_reference=lambda point, **kwargs: point,
                fly_to_reference=lambda point, **kwargs: point,
                next_frame=lambda: None, mine_visible_nodes=fail,
                executor=SimpleNamespace(interaction=SimpleNamespace(
                    send_key_up=lambda key: releases.append(key),
                    mouse_up=lambda key: releases.append(key))), log_warning=lambda text: None)
            with self.assertRaisesRegex(RuntimeError, 'No confirmed loot'):
                Task.run(task)
            self.assertFalse((Path(directory) / 'result.json').exists())
            self.assertFalse(task._start_ready)
            self.assertEqual(9, len(releases))

    def test_no_receipt_stops_after_twelve_normal_and_two_heavy_attacks(self):
        attacks, keys = [], []
        frame = cv2.imread(str(FIXTURES.parents[2] / 'ok_templates/scarletthorn-nodes-close.png'))
        task = SimpleNamespace(frame=frame, next_frame=lambda: None,
            prepare_input=lambda: None, send_key=lambda key, **kwargs: keys.append(key),
            in_team_and_world=lambda: True, sleep=lambda duration: None,
            loot_texts=lambda: [], log_info=lambda message: None,
            mining_attack=lambda duration, **kwargs: attacks.append(duration),
            screenshot=lambda *args, **kwargs: None)
        counter = ScarletthornReceipts()
        with self.assertRaisesRegex(RuntimeError, 'receipt'):
            Task.mine_visible_nodes(task, counter, expected=2)
        self.assertEqual([.08] * 12 + [1.4] * 2, attacks)
        self.assertEqual(0, keys.count('e'))
        self.assertEqual(0, counter.total)
        counter.start_window([])  # The failed attempt closed its window.

    def test_old_receipts_timeout_without_attacking(self):
        attacks, waits = [], []
        frame = cv2.imread(str(FIXTURES.parents[2] / 'ok_templates/scarletthorn-nodes-close.png'))
        task = SimpleNamespace(frame=frame, next_frame=lambda: None,
            loot_texts=lambda: ['红针晶簇'], sleep=lambda duration: waits.append(duration),
            click=lambda **kwargs: attacks.append('attack'),
            screenshot=lambda *args, **kwargs: None)
        with self.assertRaisesRegex(RuntimeError, 'clear'):
            Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=2)
        self.assertEqual([], attacks)
        self.assertEqual([.5] * 8, waits)

    def test_loot_ocr_is_limited_to_the_left_receipt_area(self):
        requested = []
        task = SimpleNamespace(
            box_of_screen=lambda *args: requested.append(args) or 'loot-box',
            ocr=lambda **kwargs: [SimpleNamespace(name='红针晶簇×1')]
                if kwargs == {'box': 'loot-box'} else [])
        self.assertEqual(['红针晶簇×1'], Task.loot_texts(task))
        self.assertEqual([(.02, .53, .35, .80)], requested)

    def test_absent_ore_stops_without_attacking_or_claiming_depletion(self):
        task = SimpleNamespace(frame=cv2.imread(str(FIXTURES / 'scarletthorn-ore-collected.png')),
                               next_frame=lambda: None, screenshot=lambda *args, **kwargs: None)
        with self.assertRaisesRegex(RuntimeError, 'visually confirmed'):
            Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=2)

    def test_receipt_ends_the_attack_window_and_counts_two_items_once(self):
        attacks = []
        frame = cv2.imread(str(FIXTURES.parents[2] / 'ok_templates/scarletthorn-nodes-close.png'))
        readings = iter([[], ['红针晶簇×1', '红针晶簇×1']])
        task = SimpleNamespace(frame=frame, next_frame=lambda: None,
            prepare_input=lambda: None, send_key=lambda *args, **kwargs: None,
            in_team_and_world=lambda: True, sleep=lambda duration: None,
            loot_texts=lambda: next(readings), log_info=lambda message: None,
            mining_attack=lambda *args, **kwargs: attacks.append('attack'),
            screenshot=lambda *args, **kwargs: None)
        counter = ScarletthornReceipts()
        self.assertEqual(2, Task.mine_visible_nodes(task, counter, expected=2))
        self.assertEqual(2, counter.total)
        self.assertEqual(3, len(attacks))

    def test_teleport_rejects_another_beacon_before_travel(self):
        actions = []
        task = SimpleNamespace(frame=None, prepare_input=lambda: None,
            route_anchor=lambda frame: (Box(700, 600, 150, 150), (720, 810)),
            click_relative=lambda *args, **kwargs: actions.append('select'),
            box_of_screen=lambda *args: None,
            ocr=lambda **kwargs: [SimpleNamespace(name='小型信标 瑝珑 荒石高地 望向别处')],
            wait_click_travel=lambda: actions.append('travel'),
            wait_in_team_and_world=lambda **kwargs: None)
        with self.assertRaisesRegex(RuntimeError, '远望营地'):
            Task.select_start_beacon(task)
        self.assertEqual(['select'], actions)

    def test_teleport_selects_the_anchor_relative_beacon_after_identity_check(self):
        selected, actions = [], []
        task = SimpleNamespace(frame=None, prepare_input=lambda: None,
            route_anchor=lambda frame: (Box(700, 600, 150, 150), (720, 810)),
            click_relative=lambda x, y, **kwargs: selected.append((x, y)),
            box_of_screen=lambda *args: None,
            ocr=lambda **kwargs: [SimpleNamespace(name='小型信标'),
                                  SimpleNamespace(name='瑝珑-荒石高地-远望营地')],
            wait_click_travel=lambda: actions.append('travel'),
            wait_in_team_and_world=lambda **kwargs: actions.append('world'))
        Task.select_start_beacon(task)
        self.assertAlmostEqual(940 / 1920, selected[0][0])
        self.assertAlmostEqual(330 / 1080, selected[0][1])
        self.assertEqual(['travel', 'world'], actions)

    def test_walking_resamples_forward_facing_without_target_lock_clicks(self):
        position = [Point(30, 0)]
        pulses = []

        def send_key(key, *, down_time, after_sleep):
            pulses.append((key, down_time))
            if down_time > .1:
                # Camera faces south: D moves west on the north-up map.
                if key == 'd':
                    position[0] = Point(position[0].x - 10, 0)
                else:
                    position[0] = Point(position[0].x, position[0].y + 10)

        task = SimpleNamespace(read_position=lambda: position[0], prepare_input=lambda: None,
                               send_key=send_key, heading=lambda frame: 90, frame=None,
                               log_info=lambda message: None)
        result = Task.walk_to_reference(task, Point(0, 0), tolerance=1)
        self.assertEqual(Point(0, 0), result)
        self.assertEqual(['w', 'd', 'w', 'd', 'w', 'd'], [p[0] for p in pulses])

    def test_heading_uses_visible_notch_without_convex_hull_indices(self):
        for name, expected in [('scarletthorn-world-heading-nw.png', 225),
                               ('scarletthorn-world-heading-sw.png', 135)]:
            with self.subTest(name=name):
                frame = cv2.imread(str(FIXTURES / name))
                angle = Task.heading(frame)
                self.assertLess(abs((angle - expected + 180) % 360 - 180), 15)

    def test_map_arrow_rotation_and_resolution(self):
        task = Task.__new__(Task)
        task.find_one = FeatureTask().find_one
        for name in ('scarletthorn-map-four-corners.png', 'scarletthorn-map-720.png'):
            with self.subTest(name=name):
                frame = cv2.imread(str(FIXTURES / name))
                self.assertIsNotNone(frame)
                position = task.map_position(frame)
                self.assertTrue(880 < position.x < 980)
                self.assertTrue(500 < position.y < 600)

    def test_player_covering_the_road_reference_uses_the_coast(self):
        task = Task.__new__(Task)
        task.find_one = FeatureTask().find_one
        frame = cv2.imread(str(FIXTURES / 'scarletthorn-map-anchor-occluded.png'))
        position = task.map_position(frame)
        self.assertTrue(870 < position.x < 900)
        self.assertTrue(610 < position.y < 640)

    def test_arrow_beside_a_beacon_keeps_its_visible_tail_indentation(self):
        task = Task.__new__(Task)
        task.find_one = FeatureTask().find_one
        frame = cv2.imread(str(FIXTURES / 'scarletthorn-map-arrow-near-beacon.png'))
        position = task.map_position(frame)
        self.assertTrue(1135 < position.x < 1145)
        self.assertTrue(975 < position.y < 995)
