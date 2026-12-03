import unittest
import asyncio
from pathlib import Path
import cv2
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from ok import Box

from src.task.gathering.navigation import Point
from src.task.gathering.route_task import Task
from src.task.gathering import route_task
from src.task.gathering.ore_vision import find_visible_ore


class TestGatheringVisualSearch(unittest.TestCase):
    def test_inventory_gain_requires_actual_material_increase(self):
        self.assertEqual(3, route_task.inventory_gain(13, 16, 3))
        for after in (13, 15, 12):
            with self.assertRaisesRegex(RuntimeError, '库存'):
                route_task.inventory_gain(13, after, 3)

    def test_remaining_nodes_are_reacquired_after_each_partial_batch(self):
        from src.task.gathering.receipts import ScarletthornReceipts
        counter, events = ScarletthornReceipts(), []
        def mine(counter, expected):
            events.append(('mine', expected))
            counter.start_window([])
            counter.observe(['红针晶簇×1'])
            return counter.finish_window()
        task = SimpleNamespace(mine_visible_nodes=mine, info_set=lambda *args: None,
            select_mining_character=lambda: None,
            find_and_approach_ore=lambda target, **kwargs: events.append(('search',)))
        Task.gather_visible_region(task, counter, 3, Point(10, 10))
        self.assertEqual(3, counter.total)
        self.assertEqual([('mine', 3), ('search',), ('mine', 2), ('search',), ('mine', 1)], events)

    def test_current_mining_character_does_not_receive_an_extra_switch_key(self):
        task = SimpleNamespace(config={'采矿角色': 1}, in_team=lambda: (True, 0, 3))
        Task.select_mining_character(task)

    def test_successful_mining_near_frames_accept_partial_bright_crystal_boxes(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('scarletthorn-node-visible.png', 'scarletthorn-nodes-close.png',
                     'scarletthorn-third-node.png'):
            frame = cv2.imread(str(root / 'ok_templates' / name))
            boxes = find_visible_ore(frame)
            self.assertTrue(boxes)
            self.assertTrue(all(route_task.ore_is_near(frame, box) for box in boxes), name)
        self.assertFalse(route_task.ore_is_near(frame, Box(100, 200, 25, 40)))

    def test_fractional_camera_correction_uses_mouse_event_integer_units(self):
        deltas = []
        class Video:
            async def evaluate(self, source, delta):
                deltas.append(delta)
                return int(delta) == delta  # MouseEvent movementX is a signed long.
        capture = SimpleNamespace(page=object(), run_in_loop=asyncio.run)
        task = SimpleNamespace(prepare_input=lambda: None, next_frame=lambda: None,
            sleep=lambda _: None, executor=SimpleNamespace(interaction=SimpleNamespace(capture=capture)))
        with patch.object(route_task, 'get_game_surface', return_value=Video()):
            Task.turn_camera(task, 37.6)
        self.assertEqual([38], deltas)

    def task(self):
        events = []
        task = SimpleNamespace(
            frame=np.zeros((720, 1280, 3), np.uint8),
            next_frame=lambda: None, prepare_input=lambda: None,
            leave_wall_if_climbing=lambda: False,
            in_team_and_world=lambda: True,
            sleep=lambda _: None,
            info_set=lambda *args: None, screenshot=lambda *args, **kwargs: None,
            defend_if_needed=lambda: events.append(('combat',)),
            turn_camera=lambda delta: events.append(('turn', delta)),
            send_key=lambda key, **kwargs: events.append((key, kwargs['down_time'])),
        )
        return task, events

    def test_nearby_flight_arrival_returns_without_precise_map_walking(self):
        task = SimpleNamespace(read_position=lambda: Point(1245, 967), log_info=lambda _: None,
                               defend_if_needed=lambda: False)
        self.assertEqual(Point(1245, 967), Task.fly_to_reference(task, Point(1224, 950)))

    def test_coarse_local_step_uses_minimap_facing_without_opening_map(self):
        task, events = self.task()
        task.heading = lambda _: 90
        used = Task.coarse_local_step(task, Point(0, -10), Point(0, 0), .4)
        self.assertAlmostEqual(.48, used)
        self.assertEqual([('w', .08), ('s', .4)], events)

    def test_coarse_area_approach_runs_before_first_visual_observation(self):
        task, events = self.task()
        task.coarse_local_step = lambda *args: events.append(('coarse',)) or .68
        ore = Box(570, 290, 120, 200)
        with patch('src.task.gathering.route_task.find_visible_ore', return_value=[ore]):
            self.assertIs(ore, Task.find_and_approach_ore(task, Point(0, -10), Point(0, 0)))
        self.assertEqual(('coarse',), [event for event in events if event[0] != 'combat'][0])

    def test_visible_ore_is_centered_before_short_approach_without_opening_map(self):
        task, events = self.task()
        # Right edge -> centered but distant -> centered within attack distance.
        views = [[Box(1030, 220, 30, 70)], [Box(1030, 220, 30, 70)], [Box(595, 250, 70, 70)],
                 [Box(595, 250, 70, 70)], [Box(570, 290, 120, 200)],
                 [Box(570, 290, 120, 200)]]
        with patch('src.task.gathering.route_task.find_visible_ore', side_effect=views):
            result = Task.find_and_approach_ore(task)
        self.assertEqual(200, result.height)
        self.assertEqual([('turn', 100), ('w', .25)], [e for e in events if e[0] != 'combat'])
        self.assertEqual(3, len([e for e in events if e[0] == 'combat']))

    def test_empty_local_search_has_bounded_turns_and_movement(self):
        task, events = self.task()
        with patch('src.task.gathering.route_task.find_visible_ore', return_value=[]):
            with self.assertRaisesRegex(RuntimeError, '附近扫视'):
                Task.find_and_approach_ore(task)
        turns = [e for e in events if e[0] == 'turn']
        self.assertLessEqual(len(turns), 40)
        self.assertLessEqual(sum(e[1] for e in events if e[0] in ('w', 'a', 's', 'd')), 2)
        self.assertFalse(any(e[0] == 'm' for e in events))

    def test_confirmed_near_ore_does_not_require_centering_the_whole_view(self):
        task, events = self.task()
        ore = Box(238, 226, 96, 122)
        with patch('src.task.gathering.route_task.find_visible_ore', return_value=[ore]):
            self.assertIs(ore, Task.find_and_approach_ore(task))
        self.assertFalse(any(event[0] in ('turn', 'w', 'a', 's', 'd') for event in events))

    def test_native_visible_far_ore_can_be_followed_for_more_than_two_seconds(self):
        task, events = self.task()
        task._native_tracking = True
        far, near = Box(630, 260, 20, 30), Box(600, 280, 80, 100)
        views = [[far]] * 12 + [[near], [near]]
        with patch.object(route_task, 'find_visible_ore', side_effect=views):
            result = Task.find_and_approach_ore(task, sweep_when_empty=False)
        self.assertIs(near, result)
        moves = [event[1] for event in events if event[0] == 'w']
        self.assertGreater(sum(moves), 2)
        self.assertLessEqual(sum(moves), 8)
        self.assertTrue(all(.25 < duration <= 1 for duration in moves))

    def test_native_visible_follow_has_eight_second_input_limit_without_a_progress_test(self):
        task, events = self.task()
        task._native_tracking = True
        with patch.object(route_task, 'find_visible_ore', return_value=[Box(630, 260, 20, 30)]):
            with self.assertRaises(route_task.MiningResultUnconfirmed):
                Task.find_and_approach_ore(task, sweep_when_empty=False)
        self.assertAlmostEqual(8, sum(event[1] for event in events if event[0] == 'w'))
        self.assertFalse(any(event[0] in ('m', 'a', 's', 'd') for event in events))

    def test_native_follow_stops_when_the_confirmed_ore_is_lost_instead_of_sweeping(self):
        task, events = self.task()
        task._native_tracking = True
        far = Box(630, 260, 20, 30)
        views = iter(([far], [far], []))
        with patch.object(route_task, 'find_visible_ore', side_effect=lambda frame: next(views, [])):
            with self.assertRaises(route_task.MiningResultUnconfirmed):
                Task.find_and_approach_ore(task)
        self.assertEqual([('w', .9)], [e for e in events if e[0] != 'combat'])

    def test_native_near_candidate_is_faced_again_and_reobserved_before_attack_handoff(self):
        task, events = self.task()
        task._native_tracking = True
        side = Box(238, 226, 96, 122)
        far = Box(630, 260, 20, 40)
        near = Box(600, 280, 80, 100)
        views = [[side], [side], [far], [far], [near], [near]]
        with patch.object(route_task, 'find_visible_ore', side_effect=views):
            result = Task.find_and_approach_ore(task, sweep_when_empty=False)
        self.assertIs(near, result)
        self.assertEqual([('turn', -100), ('w', .9)], [e for e in events if e[0] != 'combat'])

    def test_close_crystal_edge_overlapping_the_player_can_be_struck_from_the_side(self):
        task, events = self.task()
        task._native_tracking = True
        beside_player = Box(387, 345, 167, 234)
        with patch.object(route_task, 'find_visible_ore', side_effect=[[beside_player], [beside_player]]):
            self.assertIs(beside_player, Task.find_and_approach_ore(task, sweep_when_empty=False))
        self.assertFalse(any(event[0] in ('turn', 'w', 'a', 's', 'd') for event in events))

    def test_native_follow_shortens_steps_as_visible_ore_grows(self):
        task, events = self.task()
        task._native_tracking = True
        sizes = [(20, 30), (30, 55), (45, 75), (70, 100)]
        views = []
        for width, height in sizes:
            ore = Box(640 - width / 2, 260, width, height)
            views.extend(([ore], [ore]))
        with patch.object(route_task, 'find_visible_ore', side_effect=views):
            Task.find_and_approach_ore(task, sweep_when_empty=False)
        self.assertEqual([.9, .6, .25], [e[1] for e in events if e[0] == 'w'])

    def test_native_follow_propagates_fight_ended_between_steps_without_more_input(self):
        from src.task.gathering.combat_guard import GatheringCombatEnded
        task, events = self.task()
        task._native_tracking = True
        stopped = GatheringCombatEnded('reenter from current HUD')
        checks = [0]
        def defend():
            checks[0] += 1
            if checks[0] == 2:
                raise stopped
        task.defend_if_needed = defend
        with patch.object(route_task, 'find_visible_ore', return_value=[Box(630, 260, 20, 30)]):
            with self.assertRaises(GatheringCombatEnded) as caught:
                Task.find_and_approach_ore(task, sweep_when_empty=False)
        self.assertIs(stopped, caught.exception)
        self.assertEqual([('w', .9)], events)

    def test_legacy_calls_keep_the_original_two_second_short_step_limit(self):
        for native, target in ((False, None), (True, Point(10, 10))):
            with self.subTest(native=native, target=target):
                task, events = self.task()
                task._native_tracking = native
                with patch.object(route_task, 'find_visible_ore', return_value=[Box(630, 260, 20, 30)]):
                    with self.assertRaises(route_task.MiningResultUnconfirmed):
                        Task.find_and_approach_ore(task, target, sweep_when_empty=False)
                moves = [e[1] for e in events if e[0] == 'w']
                self.assertAlmostEqual(2, sum(moves))
                self.assertEqual({.25}, set(moves))

    def test_combat_failure_prevents_further_camera_or_movement(self):
        task, events = self.task()
        def dead():
            raise RuntimeError('队伍已倒下')
        task.defend_if_needed = dead
        with self.assertRaisesRegex(RuntimeError, '倒下'):
            Task.find_and_approach_ore(task)
        self.assertEqual([], events)

    def test_finished_fight_leaves_current_view_before_using_its_ore_or_movement(self):
        from src.task.gathering.combat_guard import GatheringCombatEnded
        task, events = self.task()
        task._native_tracking = True
        task.defend_if_needed = lambda: Task.defend_if_needed(task)
        with patch.object(route_task, 'defend', return_value=True), \
                patch.object(route_task, 'find_visible_ore') as find, self.assertRaises(GatheringCombatEnded):
            Task.find_and_approach_ore(task, sweep_when_empty=False)
        find.assert_not_called()
        self.assertEqual([], events)

    def test_ground_scan_steps_away_from_wall_before_turning(self):
        task, events = self.task()
        states = iter([True, False])
        task.leave_wall_if_climbing = lambda: next(states)
        task.in_team_and_world = lambda: True
        self.assertTrue(Task.clear_wall_for_search(task))
        self.assertEqual([('s', .9), ('combat',)], events)

    def test_mining_battle_recovery_reads_map_once_before_reacquiring(self):
        events = []
        task = SimpleNamespace(_visual_target=Point(10, 10),
            read_position=lambda: events.append('map') or Point(12, 10),
            select_mining_character=lambda: events.append('miner'),
            find_and_approach_ore=lambda target, **kwargs: events.append(kwargs['position']))
        Task.reacquire_after_combat(task)
        self.assertEqual(['map', 'miner', Point(12, 10)], events)
        task.read_position = lambda: Point(100, 100)
        with self.assertRaisesRegex(RuntimeError, '离开当前矿区'):
            Task.reacquire_after_combat(task)

    def test_configured_miner_must_be_visibly_active_before_mining(self):
        events = []
        task = SimpleNamespace(config={'采矿角色': 2}, prepare_input=lambda: None,
            send_key=lambda key, **kwargs: events.append(key), in_team=lambda: (True, 0, 3),
            wait_until=lambda predicate, **kwargs: predicate())
        with self.assertRaisesRegex(RuntimeError, '采矿角色'):
            Task.select_mining_character(task)
        self.assertEqual(['2'], events)
        task.in_team = lambda: (True, 1, 3)
        Task.select_mining_character(task)

    def test_invalid_miner_slot_never_sends_a_key(self):
        task = SimpleNamespace(config={'采矿角色': 4})
        with self.assertRaisesRegex(RuntimeError, '1、2或3'):
            Task.select_mining_character(task)

    def test_climbing_exit_key_requires_exact_character_and_observed_button_position(self):
        task = SimpleNamespace(frame=np.zeros((1080, 1920, 3), np.uint8),
            in_team_and_world=lambda: True,
            ocr=lambda **kwargs: [Box(1610, 1000, 25, 27, confidence=.904, name='X')])
        self.assertTrue(Task.is_climbing(task))
        task.ocr = lambda **kwargs: [Box(1534, 974, 9, 8, confidence=.90, name='X')]
        self.assertFalse(Task.is_climbing(task))
        task.ocr = lambda **kwargs: [Box(1610, 1000, 25, 27, confidence=.90, name='E')]
        self.assertFalse(Task.is_climbing(task))
