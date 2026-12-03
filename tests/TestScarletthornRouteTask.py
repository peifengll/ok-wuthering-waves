from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import json
import tempfile

import cv2

from tests.TestGatheringMapVision import FeatureTask
from src.task.gathering.route_task import Task
from src.task.gathering.navigation import Point
from ok import Box
from ok import TaskDisabledException
from src.task.gathering.receipts import ScarletthornReceipts


FIXTURES = Path(__file__).resolve().parent / 'images/gathering'


class TestScarletthornRouteTask(unittest.TestCase):
    def test_empty_remaining_area_reports_zero_without_claiming_material_collected(self):
        from src.task.gathering.route_task import MiningResultUnconfirmed
        def no_nodes(*args, **kwargs):
            raise MiningResultUnconfirmed('no visible remaining nodes')
        with tempfile.TemporaryDirectory() as directory:
            task = SimpleNamespace(_start_ready=True, _tracked_target=Point(1208, 966),
                _last_inventory_count=18, config={}, artifact_directory=directory,
                frame=cv2.imread(str(FIXTURES / 'scarletthorn-world-720.png')),
                info_set=lambda *args: None, fly_to_reference=lambda point, **kwargs: point,
                select_mining_character=lambda: None, find_and_approach_ore=no_nodes,
                open_scarletthorn_tracking_from_bag=lambda **kwargs: 18,
                return_to_safe_beacon=lambda: None, log_warning=lambda _: None,
                executor=SimpleNamespace(interaction=SimpleNamespace(
                    send_key_up=lambda key: None, mouse_up=lambda key: None)))
            Task.run(task)
            result = json.loads((Path(directory) / 'result.json').read_text())
            self.assertEqual(0, result['confirmed_scarletthorn'])
            self.assertEqual('no_new_material', result['status'])
            self.assertFalse(result['full_batch'])
            task._start_ready = True
            task.config = {'必须采满目标数量': True}
            task.artifact_directory = str(Path(directory) / 'strict')
            Path(task.artifact_directory).mkdir()
            with self.assertRaisesRegex(RuntimeError, '库存'):
                Task.run(task)
            self.assertFalse((Path(task.artifact_directory) / 'result.json').exists())

    def test_user_stop_only_releases_inputs_without_beacon_return(self):
        events = []
        def stopped(*args, **kwargs):
            raise TaskDisabledException()
        with tempfile.TemporaryDirectory() as directory:
            task = SimpleNamespace(_start_ready=True, _tracked_target=Point(1240, 973), _last_inventory_count=13, open_scarletthorn_tracking_from_bag=lambda **kwargs: 16,
                artifact_directory=directory, info_set=lambda *args: None,
                fly_to_reference=stopped, return_to_safe_beacon=lambda: events.append('return'),
                executor=SimpleNamespace(interaction=SimpleNamespace(
                    send_key_up=lambda key: events.append(key), mouse_up=lambda key: events.append(key))),
                log_warning=lambda _: None)
            with self.assertRaises(TaskDisabledException):
                Task.run(task)
        self.assertNotIn('return', events)
        self.assertEqual(9, len(events))

    def test_disconnected_helper_error_is_presented_in_chinese_without_further_input_checks(self):
        warnings = []
        task = SimpleNamespace(log_warning=warnings.append)
        with patch('src.task.gathering.route_task.ensure_cloud_session_connected',
                   side_effect=RuntimeError('Cloud session disconnected; gathering stopped')):
            with patch('src.task.gathering.route_task.ensure_cloud_frames_advance') as stream:
                with self.assertRaisesRegex(RuntimeError, '云游戏连接已断开'):
                    Task.prepare_input(task)
                stream.assert_not_called()
        self.assertEqual(1, len(warnings))

    def receipt_task(self, readings):
        events, logs = [], []
        sequence = iter(readings)
        def loot():
            texts = next(sequence, [])
            events.append(('ocr', tuple(texts)))
            return texts
        frame = cv2.imread(str(FIXTURES.parents[2] / 'ok_templates/scarletthorn-nodes-close.png'))
        task = SimpleNamespace(frame=frame, next_frame=lambda: None, leave_wall_if_climbing=lambda: False, defend_if_needed=lambda: False,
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

    def test_disappeared_ore_waits_for_late_receipt_without_another_attack_batch(self):
        task, events, _ = self.receipt_task([[], [], [], ['红针晶簇×1']])
        collected = cv2.imread(str(FIXTURES / 'scarletthorn-ore-collected.png'))
        self.assertIsNotNone(collected)
        attack = task.mining_attack
        attacks = []

        def break_ore(duration, **kwargs):
            attack(duration, **kwargs)
            attacks.append(duration)
            if len(attacks) == 3:
                task.frame = collected

        task.mining_attack = break_ore
        counter = ScarletthornReceipts()

        self.assertEqual(1, Task.mine_visible_nodes(task, counter, expected=1))

        self.assertEqual(1, counter.total)
        self.assertEqual([.08] * 3, attacks)
        last_attack = max(i for i, event in enumerate(events) if event[0] == 'attack')
        self.assertEqual([('ocr', ()), ('wait', .5), ('ocr', ()),
                          ('wait', .5), ('ocr', ('红针晶簇×1',))], events[last_attack + 1:])

    def test_battle_during_receipt_wait_reacquires_ore_and_miner_before_next_attack(self):
        receipt = '红针晶簇×1'
        task, events, _ = self.receipt_task([[], [receipt, receipt], [receipt, receipt], [], [], [receipt]])
        fights = iter([False, False, True, False, False, False])
        task.defend_if_needed = lambda: next(fights, False)
        task.find_and_approach_ore = lambda target: events.append(('reacquire',))
        task.select_mining_character = lambda: events.append(('miner',))
        task.reacquire_after_combat = lambda: events.extend([('reacquire',), ('miner',)])
        self.assertEqual(3, Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=3))
        self.assertIn(('reacquire',), events)
        self.assertIn(('miner',), events)
        after_miner = events[events.index(('miner',)) + 1:]
        self.assertTrue(any(event[0] == 'attack' for event in after_miner))

    def test_persistent_receipt_times_out_without_more_attacks_or_double_counting(self):
        receipt = '红针晶簇×1'
        task, events, _ = self.receipt_task([[]] + [[receipt]] * 30)
        counter = ScarletthornReceipts()
        with self.assertRaisesRegex(RuntimeError, '未消失'):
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
            task = SimpleNamespace(_start_ready=True, _tracked_target=Point(1240, 973), _last_inventory_count=13, open_scarletthorn_tracking_from_bag=lambda **kwargs: 16,
                artifact_directory=directory, frame=cv2.imread(str(FIXTURES / 'scarletthorn-world-720.png')),
                info_set=lambda *args: None,
                walk_to_reference=lambda point, **kwargs: visits.append(point) or point,
                fly_to_reference=lambda point, **kwargs: visits.append(point) or point,
                next_frame=lambda: None, leave_wall_if_climbing=lambda: False, defend_if_needed=lambda: False, mine_visible_nodes=mine, gather_visible_region=lambda counter, expected, target: Task.gather_visible_region(task, counter, expected, target), find_and_approach_ore=lambda target, **kwargs: None, select_mining_character=lambda: None, return_to_safe_beacon=lambda: None,
                executor=SimpleNamespace(interaction=SimpleNamespace(
                    send_key_up=lambda key: None, mouse_up=lambda key: None)),
                log_warning=lambda text: None)
            Task.run(task)
            result = json.loads((Path(directory) / 'result.json').read_text())
            self.assertEqual(3, result['confirmed_scarletthorn'])
            self.assertNotIn(Point(1208, 966), visits)
            self.assertEqual([Point(1224, 950)], visits)
            self.assertEqual((13, 16), (result['inventory_before'], result['inventory_after']))
            # A short toast peak is insufficient evidence of failure when the
            # independently read material inventory proves three new items.
            from src.task.gathering.route_task import MiningResultUnconfirmed
            def short_toast(counter, expected):
                counter.start_window([])
                counter.observe(['红针晶簇×1'] * 2)
                counter.finish_window()
                raise MiningResultUnconfirmed('toast missed the third receipt')
            task.mine_visible_nodes = short_toast
            task._start_ready = True
            task.artifact_directory = str(Path(directory) / 'inventory-proof')
            Path(task.artifact_directory).mkdir()
            Task.run(task)
            proof = json.loads((Path(task.artifact_directory) / 'result.json').read_text())
            self.assertEqual((3, 2), (proof['confirmed_scarletthorn'], proof['receipt_confirmed']))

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
                next_frame=lambda: None, leave_wall_if_climbing=lambda: False, defend_if_needed=lambda: False, mine_visible_nodes=mine, gather_visible_region=lambda counter, expected, target: Task.gather_visible_region(task, counter, expected, target), find_and_approach_ore=lambda target, **kwargs: None, select_mining_character=lambda: None, return_to_safe_beacon=lambda: None,
                executor=SimpleNamespace(interaction=SimpleNamespace(
                    send_key_up=lambda key: releases.append(key),
                    mouse_up=lambda key: releases.append(key))), log_warning=lambda text: None)
            Task.run(task)
            result = json.loads((Path(directory) / 'result.json').read_text())
            self.assertEqual(3, result['confirmed_scarletthorn'])
            self.assertEqual('western-camp-three', result['mode'])
            self.assertEqual(2, len(visits))
            self.assertEqual([0, 2, 3], [value for value in infos if type(value) is int])
            self.assertFalse(task._start_ready)
            self.assertEqual({'w', 'a', 's', 'd', 't', 'space', 'left', 'middle', 'right'}, set(releases))

    def test_mining_failure_does_not_write_a_success_result_and_releases_inputs(self):
        releases = []
        def fail(*args, **kwargs):
            raise RuntimeError('No confirmed loot')
        with tempfile.TemporaryDirectory() as directory:
            task = SimpleNamespace(_start_ready=True, _tracked_target=Point(1210, 965), _last_inventory_count=13, open_scarletthorn_tracking_from_bag=lambda **kwargs: 16,
                artifact_directory=directory, frame=cv2.imread(str(FIXTURES / 'scarletthorn-world-720.png')),
                info_set=lambda *args: None, walk_to_reference=lambda point, **kwargs: point,
                fly_to_reference=lambda point, **kwargs: point,
                next_frame=lambda: None, leave_wall_if_climbing=lambda: False, defend_if_needed=lambda: False, mine_visible_nodes=fail, gather_visible_region=lambda counter, expected, target: Task.gather_visible_region(task, counter, expected, target), find_and_approach_ore=lambda target, **kwargs: None, select_mining_character=lambda: None, return_to_safe_beacon=lambda: None,
                executor=SimpleNamespace(interaction=SimpleNamespace(
                    send_key_up=lambda key: releases.append(key),
                    mouse_up=lambda key: releases.append(key))), log_warning=lambda text: None)
            with self.assertRaisesRegex(RuntimeError, 'No confirmed loot'):
                Task.run(task)
            self.assertFalse((Path(directory) / 'result.json').exists())
            self.assertFalse(task._start_ready)
            self.assertEqual(9, len(releases))

    def test_successful_mining_with_failed_beacon_return_does_not_publish_success(self):
        releases, totals, returns = [], [], []
        return_error = RuntimeError('return to beacon failed')

        def mine(counter, expected):
            counter.start_window([])
            counter.observe([f'红针晶簇×{expected}'])
            return counter.finish_window()

        def fail_return():
            returns.append('return')
            raise return_error

        with tempfile.TemporaryDirectory() as directory:
            task = SimpleNamespace(_start_ready=True, _tracked_target=Point(1208, 966), _last_inventory_count=13, open_scarletthorn_tracking_from_bag=lambda **kwargs: 16,
                artifact_directory=directory,
                frame=cv2.imread(str(FIXTURES / 'scarletthorn-world-720.png')),
                info_set=lambda name, value: totals.append(value),
                fly_to_reference=lambda point, **kwargs: point,
                next_frame=lambda: None, leave_wall_if_climbing=lambda: False, find_and_approach_ore=lambda target, **kwargs: None,
                select_mining_character=lambda: None, mine_visible_nodes=mine, gather_visible_region=lambda counter, expected, target: Task.gather_visible_region(task, counter, expected, target),
                return_to_safe_beacon=fail_return,
                in_team_and_world=lambda: False, route_anchor=lambda frame: None,
                executor=SimpleNamespace(interaction=SimpleNamespace(
                    send_key_up=lambda key: releases.append(key),
                    mouse_up=lambda key: releases.append(key))),
                log_warning=lambda message: None)

            with self.assertRaisesRegex(RuntimeError, 'return to beacon failed') as caught:
                Task.run(task)

            self.assertIs(return_error, caught.exception)
            self.assertEqual(3, [value for value in totals if type(value) is int][-1])
            self.assertIn(0, totals)
            self.assertEqual(['return'], returns)
            self.assertFalse((Path(directory) / 'result.json').exists())
            self.assertFalse(task._start_ready)
            self.assertEqual(9, len(releases))

    def test_no_receipt_stops_after_twelve_normal_and_two_heavy_attacks(self):
        attacks, keys = [], []
        frame = cv2.imread(str(FIXTURES.parents[2] / 'ok_templates/scarletthorn-nodes-close.png'))
        task = SimpleNamespace(frame=frame, next_frame=lambda: None, leave_wall_if_climbing=lambda: False, defend_if_needed=lambda: False,
            prepare_input=lambda: None, send_key=lambda key, **kwargs: keys.append(key),
            in_team_and_world=lambda: True, sleep=lambda duration: None,
            loot_texts=lambda: [], log_info=lambda message: None,
            mining_attack=lambda duration, **kwargs: attacks.append(duration),
            screenshot=lambda *args, **kwargs: None)
        counter = ScarletthornReceipts()
        with self.assertRaisesRegex(RuntimeError, '仅确认获得'):
            Task.mine_visible_nodes(task, counter, expected=2)
        self.assertEqual([.08] * 12 + [1.4] * 2, attacks)
        self.assertEqual(0, keys.count('e'))
        self.assertEqual(0, counter.total)
        counter.start_window([])  # The failed attempt closed its window.

    def test_old_receipts_timeout_without_attacking(self):
        attacks, waits = [], []
        frame = cv2.imread(str(FIXTURES.parents[2] / 'ok_templates/scarletthorn-nodes-close.png'))
        task = SimpleNamespace(frame=frame, next_frame=lambda: None, leave_wall_if_climbing=lambda: False, defend_if_needed=lambda: False,
            loot_texts=lambda: ['红针晶簇'], sleep=lambda duration: waits.append(duration),
            click=lambda **kwargs: attacks.append('attack'),
            screenshot=lambda *args, **kwargs: None)
        with self.assertRaisesRegex(RuntimeError, '未消失'):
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
                               next_frame=lambda: None, leave_wall_if_climbing=lambda: False, defend_if_needed=lambda: False, screenshot=lambda *args, **kwargs: None)
        with self.assertRaisesRegex(RuntimeError, '未能确认.*矿点'):
            Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=2)

    def test_distant_crystal_cannot_start_attack_window(self):
        task, events, _ = self.receipt_task([])
        far_ore = Box(650, 260, 18, 27)
        with patch('src.task.gathering.route_task.find_visible_ore', return_value=[far_ore]):
            with self.assertRaisesRegex(RuntimeError, '未能确认.*矿点'):
                Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=1)
        self.assertEqual([], events)

    def test_native_visual_handoff_strikes_in_place_without_an_extra_forward_step(self):
        task, events, _ = self.receipt_task([[], ['红针晶簇×1']])
        task._native_tracking = True
        task._tracking_notice = 'advanced'
        task.send_key = lambda key, **kwargs: events.append(('move', key))
        self.assertEqual(1, Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=1))
        self.assertFalse(any(kind == 'move' for kind, _ in events))
        self.assertTrue(any(kind == 'attack' for kind, _ in events))

    def test_far_crystal_in_background_does_not_extend_attacks_after_near_one_breaks(self):
        task, events, _ = self.receipt_task([[], [], ['红针晶簇×1']])
        nearby = Box(580, 300, 160, 240)
        distant = Box(650, 260, 18, 27)
        with patch('src.task.gathering.route_task.find_visible_ore',
                   side_effect=[[nearby, distant], [nearby, distant], [distant]]):
            self.assertEqual(1, Task.mine_visible_nodes(task, ScarletthornReceipts(), expected=1))
        self.assertEqual(3, sum(event[0] == 'attack' for event in events))

    def test_receipt_ends_the_attack_window_and_counts_two_items_once(self):
        attacks = []
        frame = cv2.imread(str(FIXTURES.parents[2] / 'ok_templates/scarletthorn-nodes-close.png'))
        readings = iter([[], ['红针晶簇×1', '红针晶簇×1']])
        task = SimpleNamespace(frame=frame, next_frame=lambda: None, leave_wall_if_climbing=lambda: False, defend_if_needed=lambda: False,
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
            map_registration=lambda frame: SimpleNamespace(to_screen=lambda point: (point[0] - 20, point[1] - 210)),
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
            map_registration=lambda frame: SimpleNamespace(to_screen=lambda point: (point[0] - 20, point[1] - 210)),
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

        task = SimpleNamespace(defend_if_needed=lambda: False, read_position=lambda: position[0], prepare_input=lambda: None,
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
