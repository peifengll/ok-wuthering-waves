import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ok import TaskDisabledException
from src.task.BaseCombatTask import CharDeadException, NotInCombatException
from src.task.gathering import combat_guard


class RecordingConfig(dict):
    writes = 0

    def __setitem__(self, key, value):
        self.writes += 1
        super().__setitem__(key, value)


class Combat:
    # Keep the real exception-swallowing wrapper available: a regression back
    # to in_combat() must fail the detection-error test, not just lack a method.
    in_combat = combat_guard.AutoCombatTask.in_combat

    def __init__(self, states=(True, False), error=None, duration=1):
        self.config = RecordingConfig({'Auto Target': False, 'Use Liberation': False, '_enabled': False})
        self.use_liberation = True
        self.enabled = False
        self.in_sleep_check = False
        self.states = iter(states)
        self.error = error
        self.duration = duration
        self.now = 0
        self.attacks = 0
        self.dead = False
        self.health = False
        self.resets = []
        self.ends = 0

    def reset_auto_combat(self, reason):
        self.resets.append(reason)

    def find_one(self, name, **kwargs):
        return self.dead

    def do_check_in_combat(self, target):
        if target or not self.in_sleep_check:
            raise AssertionError('Defense must preserve the non-forced combat-check scope')
        if self.config.get('Auto Target') is not True:
            raise AssertionError('Defense must not inherit disabled automatic targeting')
        return next(self.states, False)

    def check_health_bar(self):
        return self.health

    def get_current_char(self):
        return SimpleNamespace(perform=self.perform)

    def perform(self):
        self.attacks += 1
        self.now += self.duration
        if self.error:
            raise self.error

    def combat_end(self):
        self.ends += 1


class TestGatheringCombatGuard(unittest.TestCase):
    def task(self, combat):
        releases = []
        task = SimpleNamespace(
            get_task_by_class=lambda cls: combat,
            prepare_input=lambda: None, next_frame=lambda: None,
            in_team_and_world=lambda: True, info_set=lambda *args: None,
            executor=SimpleNamespace(interaction=SimpleNamespace(
                send_key_up=lambda key: releases.append(key),
                mouse_up=lambda key: releases.append(key))))
        return task, releases

    def test_no_enemy_sends_no_attack_and_preserves_disabled_trigger_settings(self):
        combat = Combat(states=(False,));original = combat.config
        task, released = self.task(combat)
        self.assertFalse(combat_guard.defend(task))
        self.assertEqual(0, combat.attacks)
        self.assertIs(original, combat.config)
        self.assertEqual(0, original.writes)
        self.assertFalse(combat.enabled)
        self.assertTrue(combat.use_liberation)
        self.assertEqual(2, len(combat.resets))
        self.assertTrue({'w', 'a', 's', 'd', 'left', 'right', 'middle'} <= set(released))

    def test_two_actions_reuse_character_combat_and_return_for_relocalization(self):
        combat = Combat(states=(True, True, False));task, _ = self.task(combat)
        self.assertTrue(combat_guard.defend(task))
        self.assertEqual(2, combat.attacks)
        self.assertEqual(1, combat.ends)
        self.assertTrue(combat.use_liberation)

    def test_action_boundary_timeout_stops_before_a_second_long_action(self):
        combat = Combat(states=(True,) * 30, duration=61);task, _ = self.task(combat)
        with patch.object(combat_guard, 'monotonic', side_effect=lambda: combat.now):
            with self.assertRaisesRegex(RuntimeError, '超时'):
                combat_guard.defend(task)
        self.assertEqual(1, combat.attacks)

    def test_last_action_can_cross_deadline_if_fresh_observation_confirms_combat_ended(self):
        for action_error in (None, NotInCombatException('enemy died during action')):
            with self.subTest(action_error=action_error):
                combat = Combat(states=(True, False), duration=61, error=action_error)
                original = combat.config
                task, released = self.task(combat)

                with patch.object(combat_guard, 'monotonic', side_effect=lambda: combat.now):
                    self.assertTrue(combat_guard.defend(task))

                self.assertEqual(1, combat.attacks)
                self.assertEqual(1, combat.ends)
                self.assertIs(original, combat.config)
                self.assertEqual(0, original.writes)
                self.assertEqual(2, len(combat.resets))
                self.assertTrue({'w', 'a', 's', 'd', 'left', 'middle', 'right'} <= set(released))

    def test_late_no_target_with_visible_enemy_health_is_not_confirmed_victory(self):
        combat = Combat(states=(True, False), duration=61)
        combat.health = True
        task, _ = self.task(combat)

        with patch.object(combat_guard, 'monotonic', side_effect=lambda: combat.now):
            with self.assertRaisesRegex(RuntimeError, '敌人.*无法确认'):
                combat_guard.defend(task)

        self.assertEqual(1, combat.attacks)
        self.assertEqual(0, combat.ends)

    def test_twenty_action_limit_is_independent_of_clock_progress(self):
        combat = Combat(states=(True,) * 30);task, _ = self.task(combat)
        with patch.object(combat_guard, 'monotonic', return_value=0):
            with self.assertRaisesRegex(RuntimeError, '次数上限'):
                combat_guard.defend(task)
        self.assertEqual(20, combat.attacks)

    def test_death_does_not_revive_or_resume_gathering(self):
        for from_popup in (False, True):
            combat = Combat(error=CharDeadException('dead'))
            combat.dead = from_popup
            task, _ = self.task(combat)
            with self.subTest(popup=from_popup), self.assertRaisesRegex(RuntimeError, '倒下'):
                combat_guard.defend(task)
            self.assertEqual(0 if from_popup else 1, combat.attacks)
            self.assertEqual(2, len(combat.resets))

    def test_visible_health_without_target_confirmation_is_not_safe_to_mine(self):
        combat = Combat(states=(False,));combat.health = True
        task, _ = self.task(combat)
        with self.assertRaisesRegex(RuntimeError, '敌人.*无法确认'):
            combat_guard.defend(task)
        self.assertEqual(0, combat.attacks)

    def test_normal_none_without_health_is_safe_after_a_successful_check(self):
        combat = Combat(states=(None,));task, _ = self.task(combat)
        self.assertFalse(combat_guard.defend(task))
        self.assertFalse(combat.in_sleep_check)
        self.assertEqual(0, combat.attacks)

    def test_combat_detection_error_stops_instead_of_becoming_no_enemy(self):
        combat = Combat();task, _ = self.task(combat)
        error = ValueError('recognition failed')
        combat.do_check_in_combat = lambda target: (_ for _ in ()).throw(error)
        with self.assertRaisesRegex(RuntimeError, '战斗状态识别失败') as caught:
            combat_guard.defend(task)
        self.assertIs(error, caught.exception.__cause__)
        self.assertFalse(combat.in_sleep_check)
        self.assertEqual(0, combat.attacks)

    def test_unrecognized_current_character_stops_with_a_chinese_error(self):
        combat = Combat();task, _ = self.task(combat)
        combat.get_current_char = lambda: None
        with self.assertRaisesRegex(RuntimeError, '识别当前战斗角色'):
            combat_guard.defend(task)
        self.assertEqual(0, combat.attacks)

    def test_death_from_combat_finalization_is_also_reported_in_chinese(self):
        combat = Combat();task, _ = self.task(combat)
        combat.combat_end = lambda: (_ for _ in ()).throw(CharDeadException('dead at end'))
        with self.assertRaisesRegex(RuntimeError, '倒下'):
            combat_guard.defend(task)

    def test_normal_combat_end_exception_is_rechecked_without_more_attack(self):
        combat = Combat(states=(True, False), error=NotInCombatException('ended'))
        task, _ = self.task(combat)
        self.assertTrue(combat_guard.defend(task))
        self.assertEqual(1, combat.attacks)

    def test_cancellation_keeps_its_identity_even_when_input_cleanup_fails(self):
        cancelled = TaskDisabledException('stopped')
        combat = Combat(error=cancelled);original = combat.config
        task, _ = self.task(combat)
        task.executor.interaction.mouse_up = lambda **kwargs: (_ for _ in ()).throw(RuntimeError('cleanup'))
        with self.assertRaises(TaskDisabledException) as caught:
            combat_guard.defend(task)
        self.assertIs(cancelled, caught.exception)
        self.assertIs(original, combat.config)
        self.assertEqual(0, original.writes)


if __name__ == '__main__':
    unittest.main()
