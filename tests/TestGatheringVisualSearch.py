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
            async def is_visible(self):
                return True
            async def evaluate(self, source, delta):
                deltas.append(delta)
                return int(delta) == delta  # MouseEvent movementX is a signed long.
        class Page:
            async def query_selector_all(self, selector):
                return [Video()]
        capture = SimpleNamespace(page=Page(), run_in_loop=asyncio.run)
        task = SimpleNamespace(prepare_input=lambda: None, next_frame=lambda: None,
            sleep=lambda _: None, executor=SimpleNamespace(interaction=SimpleNamespace(capture=capture)))
        Task.turn_camera(task, 37.6)
        self.assertEqual([38], deltas)

    def task(self):
        events = []
        task = SimpleNamespace(
            frame=np.zeros((720, 1280, 3), np.uint8),
            next_frame=lambda: None, prepare_input=lambda: None,
            sleep=lambda _: None,
            info_set=lambda *args: None, screenshot=lambda *args, **kwargs: None,
            defend_if_needed=lambda: events.append(('combat',)),
            turn_camera=lambda delta: events.append(('turn', delta)),
            send_key=lambda key, **kwargs: events.append((key, kwargs['down_time'])),
        )
        return task, events

    def test_nearby_flight_arrival_returns_without_precise_map_walking(self):
        task = SimpleNamespace(read_position=lambda: Point(1216, 963), log_info=lambda _: None,
                               defend_if_needed=lambda: False)
        self.assertEqual(Point(1216, 963), Task.fly_to_reference(task, Point(1224, 950)))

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
        views = [[Box(1030, 220, 90, 110)], [Box(595, 250, 70, 70)],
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

    def test_combat_failure_prevents_further_camera_or_movement(self):
        task, events = self.task()
        def dead():
            raise RuntimeError('队伍已倒下')
        task.defend_if_needed = dead
        with self.assertRaisesRegex(RuntimeError, '倒下'):
            Task.find_and_approach_ore(task)
        self.assertEqual([], events)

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
