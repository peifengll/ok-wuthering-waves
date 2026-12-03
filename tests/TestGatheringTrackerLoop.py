"""Exercise the real tracker loop with bounded source, travel and mining fakes."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ok import TaskDisabledException

from src.task.gathering.route_task import Task


def selection(status='travel_available'):
    return SimpleNamespace(status=status)


def relation(before, after):
    if before is None or after is None:
        return 'unknown'
    return 'same' if before == after else 'different'


class TrackerFake:
    def __init__(self, folder, *, areas=('A',), stocks=(10,),
                 next_selections=(), receipts=(), notices=(), initial='travel_available',
                 advanced_targets=()):
        self.artifact_directory = folder
        self._last_inventory_count = stocks[0]
        self._native_selection = selection(initial)
        self._tracking_notice = None
        self.config = {}
        self.events = []
        self.areas = iter(areas)
        self.stocks = iter(stocks[1:])
        self.selections = iter(next_selections)
        self.receipts = iter(receipts)
        self.notices = iter(notices)
        self.advanced_targets = iter(advanced_targets)

    def selected_area_signature(self):
        area = next(self.areas)
        self.events.append(('signature', area))
        return area

    def info_set(self, key, value):
        self.events.append(('info', key, value))

    def leave_overlays(self):
        self.events.append(('leave',))

    def collect_tracked_area(self, counter):
        self.events.append(('collect',))
        quantity = next(self.receipts, 0)
        counter.start_window([])
        counter.observe([f'红针晶簇×{quantity}'] if quantity else [])
        counter.finish_window()
        self._tracking_notice = next(self.notices, None)
        return ''

    def open_scarletthorn_tracking_from_bag(self, *, open_tracking=True):
        self.events.append(('source', open_tracking))
        self._last_inventory_count = next(self.stocks)
        if not open_tracking:
            return self._last_inventory_count
        return selection(next(self.selections))

    def open_advanced_target(self):
        self.events.append(('advanced',))
        status = next(self.advanced_targets, None)
        return selection(status) if status is not None else None


class TestGatheringTrackerLoop(unittest.TestCase):
    def run_tracker(self, task, travel=None):
        def arrive(parent):
            self.assertIs(task, parent)
            task.events.append(('travel',))
            return selection('arrived')
        with patch('src.task.gathering.area_identity.compare_area_signatures', side_effect=relation), \
                patch('src.task.gathering.native_tracking.travel_selected_resource',
                      side_effect=travel or arrive):
            Task.run_resource_tracker(task)

    @staticmethod
    def result(folder, name='result.json'):
        return json.loads((Path(folder) / name).read_text(encoding='utf-8'))

    def test_stopped_ground_approach_allows_inventory_check_without_more_movement(self):
        from src.task.gathering.tracked_flight import GroundApproachBlocked
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, areas=('A', 'A'), stocks=(18, 18),
                               next_selections=('travel_available',))
            task.collect_tracked_area = lambda counter: Task.collect_tracked_area(task, counter)
            task.prepare_input = lambda: None
            task.wait_in_team_and_world = lambda **kwargs: True
            task.sleep = lambda _: None
            task.clear_wall_for_search = lambda: True
            with patch('src.task.gathering.tracked_flight.approach_distant_tracker',
                       side_effect=GroundApproachBlocked('起飞前仍被岩壁阻挡')), \
                    patch('src.task.gathering.minimap_tracking.approach_tracked_area') as walk:
                self.run_tracker(task)
            walk.assert_not_called()
            result = self.result(folder)
            self.assertEqual(('partial', 0), (result['status'], result['confirmed_scarletthorn']))
            self.assertIn(('info', '附近搜索', '起飞前仍被岩壁阻挡'), task.events)

    def test_two_different_areas_then_explicit_refresh_end_uses_inventory_gain(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, areas=('A', 'B'), stocks=(10, 12, 15),
                               next_selections=('travel_available', 'refresh_pending'),
                               receipts=(2, 3))

            self.run_tracker(task)

            result = self.result(folder)
            self.assertEqual('exhausted', result['status'])
            self.assertEqual(2, result['areas_visited'])
            self.assertEqual(5, result['confirmed_scarletthorn'])
            self.assertEqual(5, result['receipt_confirmed'])
            self.assertEqual(2, task.events.count(('travel',)))
            self.assertEqual(2, task.events.count(('collect',)))
            self.assertEqual(dict(before=10, after=15, increase=5, receipt_confirmed=5),
                             self.result(folder, 'inventory-result.json'))

    def test_finished_fight_restarts_current_area_at_new_position_without_travel(self):
        from src.task.gathering.combat_guard import GatheringCombatEnded
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, stocks=(18, 20), areas=('A',))
            positions = iter(['林地', '河岸', '岩壁'])
            entries = []
            def collect(counter):
                entries.append((next(positions), task._nearby_source_bearing, counter))
                if len(entries) < 3:
                    counter.start_window([])
                    counter.observe(['红针晶簇×1'])
                    counter.finish_window()
                    raise GatheringCombatEnded()
                task._tracking_notice = 'refresh_pending'
                return ''
            task.collect_tracked_area = collect
            def nearby(_):
                task.events.append(('travel',))
                return SimpleNamespace(status='already_tracked', nearby_bearing=90.)
            self.run_tracker(task, travel=nearby)
            self.assertEqual([('林地', 90.), ('河岸', None), ('岩壁', None)],
                             [(position, bearing) for position, bearing, _ in entries])
            self.assertEqual(1, len({id(counter) for _, _, counter in entries}))
            self.assertEqual(1, task.events.count(('travel',)))
            self.assertEqual([('source', False)], [e for e in task.events if e[0] == 'source'])
            result = self.result(folder)
            self.assertEqual((1, 2, 2), (result['areas_visited'], result['confirmed_scarletthorn'],
                                        result['receipt_confirmed']))

    def test_landed_circuit_moves_through_all_views_without_cart_updates(self):
        from unittest.mock import Mock
        from src.task.gathering.route_task import MiningResultUnconfirmed
        task = Mock(artifact_directory=None, _tracking_notice=None)
        task.observe_tracking_notice.return_value = None
        task.find_and_approach_ore.side_effect = MiningResultUnconfirmed('空')
        with patch('src.task.gathering.tracked_flight.approach_distant_tracker', return_value=True), \
                patch('src.task.gathering.circuit_movement.sweep_sector') as move:
            note = Task.collect_tracked_area(task, object())
        self.assertEqual(12, move.call_count)
        self.assertEqual(12, task.find_and_approach_ore.call_count)
        self.assertIn('12', note)
        task.mine_visible_nodes.assert_not_called()

    def test_mined_circuit_follows_new_game_target_without_finishing_old_sweep(self):
        from unittest.mock import Mock
        task = Mock(artifact_directory=None, _tracking_notice=None)
        task.observe_tracking_notice.side_effect = lambda: task._tracking_notice
        task.mine_visible_nodes.side_effect = lambda *_a, **_kw: setattr(task, '_tracking_notice', 'advanced')
        counter = object()
        with patch('src.task.gathering.tracked_flight.approach_distant_tracker', return_value=False), \
                patch('src.task.gathering.circuit_movement.sweep_sector') as move:
            Task.collect_tracked_area(task, counter)
        task.mine_visible_nodes.assert_called_once_with(counter, expected=1)
        move.assert_not_called()

    def test_same_area_stops_and_receipts_cannot_inflate_actual_stock(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, areas=('A', 'A'), stocks=(10, 12),
                               next_selections=('travel_available',), receipts=(3,))

            self.run_tracker(task)

            result = self.result(folder)
            self.assertEqual('partial', result['status'])
            self.assertEqual(1, result['areas_visited'])
            self.assertEqual(2, result['confirmed_scarletthorn'])
            self.assertEqual(3, result['receipt_confirmed'])
            self.assertIn('仍指向已查找', result['search_note'])
            self.assertEqual(1, task.events.count(('travel',)))
            self.assertEqual(1, task.events.count(('source', True)))

    def test_unknown_new_signature_without_advance_notice_stops_before_travel(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, areas=('A', None), stocks=(10, 11),
                               next_selections=('travel_available',), receipts=(1,))

            self.run_tracker(task)

            result = self.result(folder)
            self.assertEqual('partial', result['status'])
            self.assertIn('未能确认游戏已切换', result['search_note'])
            self.assertEqual(1, result['areas_visited'])
            self.assertEqual(1, task.events.count(('travel',)))

    def test_initial_explicit_refresh_end_reports_zero_without_travel_or_mining(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, stocks=(18,), initial='refresh_pending')

            self.run_tracker(task)

            result = self.result(folder)
            self.assertEqual('exhausted', result['status'])
            self.assertEqual(0, result['areas_visited'])
            self.assertEqual(0, result['confirmed_scarletthorn'])
            self.assertEqual(18, result['inventory_after'])
            self.assertFalse(any(event[0] in ('travel', 'collect', 'source', 'signature')
                                 for event in task.events))

    def test_world_refresh_notice_forces_fresh_inventory_check(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, stocks=(10, 14), receipts=(3,),
                               notices=('refresh_pending',))

            self.run_tracker(task)

            result = self.result(folder)
            self.assertEqual('exhausted', result['status'])
            self.assertEqual(4, result['confirmed_scarletthorn'])
            self.assertEqual(3, result['receipt_confirmed'])
            self.assertEqual(1, task.events.count(('source', False)))
            self.assertNotIn(('source', True), task.events)

    def test_advanced_notice_uses_new_map_target_without_intermediate_bag(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, areas=('A', 'B'), stocks=(10, 16),
                               advanced_targets=('travel_available',), receipts=(2, 3),
                               notices=('advanced', 'refresh_pending'))

            self.run_tracker(task)

            result = self.result(folder)
            self.assertEqual('exhausted', result['status'])
            self.assertEqual(2, result['areas_visited'])
            self.assertEqual(6, result['confirmed_scarletthorn'])
            self.assertEqual(5, result['receipt_confirmed'])
            actions = [event for event in task.events
                       if event[0] in ('travel', 'collect', 'advanced', 'source')]
            self.assertEqual([('travel',), ('collect',), ('advanced',),
                              ('travel',), ('collect',), ('source', False)], actions)
            self.assertEqual(16, self.result(folder, 'inventory-result.json')['after'])

    def test_same_map_target_after_advance_still_rechecks_fresh_stock_at_end(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, areas=('A', 'A'), stocks=(10, 13),
                               advanced_targets=('travel_available',), receipts=(1,),
                               notices=('advanced',))

            self.run_tracker(task)

            result = self.result(folder)
            self.assertEqual('partial', result['status'])
            self.assertEqual(1, result['areas_visited'])
            self.assertEqual(3, result['confirmed_scarletthorn'])
            self.assertEqual(13, result['inventory_after'])
            self.assertIn('仍指向已查找', result['search_note'])
            self.assertEqual(1, task.events.count(('source', False)))
            self.assertNotIn(('source', True), task.events)
            self.assertEqual(1, task.events.count(('travel',)))

    def test_advanced_target_outside_visible_map_falls_back_to_bag(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, areas=('A', 'B'), stocks=(10, 12, 15),
                               advanced_targets=(None,), next_selections=('travel_available',),
                               receipts=(2, 3), notices=('advanced', 'refresh_pending'))

            self.run_tracker(task)

            result = self.result(folder)
            self.assertEqual('exhausted', result['status'])
            self.assertEqual(2, result['areas_visited'])
            self.assertEqual(5, result['confirmed_scarletthorn'])
            actions = [event for event in task.events
                       if event[0] in ('travel', 'collect', 'advanced', 'source')]
            self.assertEqual([('travel',), ('collect',), ('advanced',), ('source', True),
                              ('travel',), ('collect',), ('source', False)], actions)

    def test_cancellation_propagates_without_completion_result_or_fallback(self):
        for phase in ('travel', 'mining', 'advanced', 'closing_inventory'):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as folder:
                notices = ('advanced',) if phase == 'advanced' else ('refresh_pending',)
                task = TrackerFake(folder, notices=notices)
                stopped = TaskDisabledException()
                def cancel(*args, **kwargs):
                    task.events.append(('cancel', phase))
                    raise stopped
                if phase == 'mining':
                    task.collect_tracked_area = cancel
                elif phase == 'advanced':
                    task.open_advanced_target = cancel
                elif phase == 'closing_inventory':
                    task.open_scarletthorn_tracking_from_bag = cancel

                with self.assertRaises(TaskDisabledException) as caught:
                    self.run_tracker(task, travel=cancel if phase == 'travel' else None)

                self.assertIs(stopped, caught.exception)
                self.assertEqual(1, task.events.count(('cancel', phase)))
                self.assertFalse((Path(folder) / 'result.json').exists())
                self.assertFalse((Path(folder) / 'inventory-result.json').exists())
                self.assertFalse(any(event[0] == 'source' for event in task.events))

    def test_advance_notice_permits_unknown_signature_but_never_revisits_known_area(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, areas=('A', None, 'A'), stocks=(10, 12, 15),
                               next_selections=('travel_available', 'travel_available'),
                               receipts=(2, 3), notices=('advanced', 'advanced'))

            self.run_tracker(task)

            result = self.result(folder)
            self.assertEqual('partial', result['status'])
            self.assertEqual(2, result['areas_visited'])
            self.assertEqual(5, result['confirmed_scarletthorn'])
            self.assertIn('仍指向已查找', result['search_note'])
            self.assertEqual(2, task.events.count(('travel',)))
            self.assertEqual(2, task.events.count(('collect',)))

    def test_inventory_decrease_is_an_error_not_zero_gain_success(self):
        with tempfile.TemporaryDirectory() as folder:
            task = TrackerFake(folder, areas=('A',), stocks=(10, 9),
                               next_selections=('refresh_pending',), receipts=(3,))

            with self.assertRaisesRegex(RuntimeError, '库存'):
                self.run_tracker(task)

            self.assertFalse((Path(folder) / 'result.json').exists())


if __name__ == '__main__':
    unittest.main()
