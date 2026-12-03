"""Synchronous gathering defense using the registered combat task's character AI.

The 60-second deadline refuses another action after a fresh combat check; an
already finished fight can return normally even when its last skill ran longer.
Trigger enablement and persistent combat settings are left unchanged.
"""

from time import monotonic

from ok import TaskDisabledException
from src.task.AutoCombatTask import AutoCombatTask
from src.task.BaseCombatTask import CharDeadException, NotInCombatException


class GatheringCombatEnded(Exception):
    """The world is safe again. The gathering task may start a new approach."""


def defend(task) -> bool:
    """Return whether combat ran; stop on death, uncertain targeting or limits.

    Call only at a ground/world action boundary with no movement key held.
    A True result requires the caller to reobserve the world/map before mining.
    No resurrection, teleport, healer switch or scheduler task is started here.
    """
    combat = task.get_task_by_class(AutoCombatTask)
    if combat is None:
        raise RuntimeError('未找到自动战斗组件，无法安全执行采集防御。')
    original_config = combat.config
    original_liberation = combat.use_liberation
    # Config writes save JSON. Use a temporary plain dict instead of mutating it.
    combat.config = dict(original_config)
    combat.config['Auto Target'] = True
    combat.use_liberation = bool(combat.config.get('Use Liberation', True))
    fought = False
    primary_error = None
    try:
        combat.reset_auto_combat('gathering defense start')
        deadline = monotonic() + 60
        for index in range(21):
            task.prepare_input()
            task.next_frame()
            if combat.find_one('revive_confirm_hcenter_vcenter', threshold=.8):
                raise RuntimeError('角色已倒下，已停止采集；请先复活并确认角色存活。')
            if not task.in_team_and_world():
                raise RuntimeError('战斗保护未能确认大世界界面，已停止采集。')
            previous_sleep_check = combat.in_sleep_check
            combat.in_sleep_check = True
            try:
                state = combat.do_check_in_combat(False)
            except (TaskDisabledException, CharDeadException):
                raise
            except Exception as error:
                raise RuntimeError('战斗状态识别失败，已停止采集防御。') from error
            finally:
                combat.in_sleep_check = previous_sleep_check
            if not state:
                # A normal no-enemy path can return None. Unlike in_combat(),
                # the direct check above cannot silently turn errors into None.
                if combat.find_one('revive_confirm_hcenter_vcenter', threshold=.8):
                    raise RuntimeError('角色已倒下，已停止采集；请先复活并确认角色存活。')
                if combat.check_health_bar():
                    raise RuntimeError('画面仍有敌人血条，但无法确认战斗目标，已停止采集。')
                if fought:
                    combat.combat_end()
                task.info_set('战斗保护', '战斗已结束' if fought else '当前未发现敌人')
                return fought
            if index == 20:
                raise RuntimeError('采集防御战斗已达20轮动作次数上限，已停止采集。')
            if monotonic() >= deadline:
                raise RuntimeError('采集防御战斗超时，已在动作边界停止。')
            fought = True
            task.info_set('战斗保护', f'正在清理附近敌人（第{index + 1}/20轮）')
            try:
                character = combat.get_current_char()
                if character is None:
                    raise RuntimeError('未能识别当前战斗角色，已停止采集防御。')
                character.perform()
            except CharDeadException as error:
                raise RuntimeError('角色已倒下，已停止采集；请先复活并确认角色存活。') from error
            except NotInCombatException:
                # Recheck a fresh world frame instead of assuming victory.
                continue
    except CharDeadException as error:
        primary_error = RuntimeError('角色已倒下，已停止采集；请先复活并确认角色存活。')
        raise primary_error from error
    except BaseException as error:
        primary_error = error
        raise
    finally:
        failures = []
        interaction = task.executor.interaction
        keys = dict.fromkeys(('w', 'a', 's', 'd', 'e', 'q', 'r', 'shift', 'space'))
        for key in getattr(combat, 'key_config', {}).values():
            if isinstance(key, str) and key and not key.lower().startswith(('mouse', 'xbutton')):
                keys[key] = None
        for key in keys:
            try:
                interaction.send_key_up(key)
            except Exception as error:
                failures.append(error)
        for button in ('left', 'middle', 'right'):
            try:
                interaction.mouse_up(key=button)
            except Exception as error:
                failures.append(error)
        try:
            combat.reset_auto_combat('gathering defense finished')
        except Exception as error:
            failures.append(error)
        finally:
            combat.config = original_config
            combat.use_liberation = original_liberation
        if failures:
            if primary_error is None:
                raise RuntimeError('战斗保护未能完整释放输入或重置状态，已停止采集。') from failures[0]
            primary_error.add_note('战斗保护清理时另有输入释放或状态重置失败。')
