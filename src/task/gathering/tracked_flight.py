"""One optional short flight in the HUD's coarse resource direction.

Flight is only an approach aid. Once landing controls are confirmed, immediately
hand back to ground search; cart visibility and navigation progress are irrelevant
to landing. This helper never opens a large map.
"""

from math import atan2, degrees, hypot, isfinite
from time import monotonic


class GroundApproachBlocked(RuntimeError):
    """Compatibility signal for callers handling an unsafe ground manoeuvre."""


def _ground_controls_ready(task):
    task.next_frame()
    return (task.in_team_and_world() and not task.is_climbing()
            and not task.find_one('scarletthorn_in_flight', threshold=.85))


def _require_ground(task):
    if not _ground_controls_ready(task):
        raise RuntimeError('未能确认可安全进行地面搜索的大世界状态，已停止。')


def _rough_target(task, stage='初始确认'):
    from .minimap_tracking import read_minimap_tracking, MinimapTrackingError

    deadline = monotonic() + 2.5
    previous = None
    for index in range(12):
        if monotonic() >= deadline:
            break
        _require_ground(task)
        if monotonic() >= deadline:
            break
        try:
            seen = read_minimap_tracking(task, task.frame)
        except MinimapTrackingError as error:
            if error.__cause__ is not None:
                raise  # A capture/template error is not a safe optional skip.
            previous = None
        else:
            if monotonic() >= deadline:
                break
            dx, dy = seen.cart[0] - seen.player[0], seen.cart[1] - seen.player[1]
            if isfinite(dx) and isfinite(dy):
                bearing, distance = degrees(atan2(dy, dx)) % 360, hypot(dx, dy)
                if previous is not None and abs((bearing - previous + 180) % 360 - 180) <= 20:
                    task.log_info(f'{stage}：两帧粗方位已确认{bearing:.1f}度，HUD偏移{distance:.1f}像素。')
                    return bearing, distance
                previous = bearing
            else:
                previous = None
        remaining = deadline - monotonic()
        if index < 11 and remaining > 0:
            task.sleep(min(.2, remaining))
    task.log_info(f'{stage}：稳定采样窗口内未确认两帧粗方位，交给地面环搜。')
    return None


def _align(task, bearing, deadline):
    escaped_wall = False
    reversed_time = 0.

    def probe(key, duration):
        nonlocal reversed_time
        if key == 's' and reversed_time + duration > .5 + 1e-9:
            raise GroundApproachBlocked('下墙后仍无法对准粗方向，已停止后退和起飞。')
        if task.wait_in_team_and_world(time_out=3) is not True:
            raise RuntimeError('飞行转向前未能确认大世界，已停止。')
        task.prepare_input()
        if monotonic() >= deadline:
            return False
        task.send_key(key, down_time=duration, after_sleep=.35)
        if key == 's':
            reversed_time += duration
        return True

    for _ in range(12):
        if monotonic() >= deadline:
            return False
        task.defend_if_needed()
        if monotonic() >= deadline:
            return False
        if not probe('s' if escaped_wall else 'w', .05 if escaped_wall else .08):
            return False
        if task.leave_wall_if_climbing():
            if escaped_wall:
                raise GroundApproachBlocked('下墙后再次攀爬，已停止重复贴墙或起飞。')
            escaped_wall = True
            task.next_frame()
            if not probe('s', .25):
                return False
        _require_ground(task)
        try:
            forward = (task.heading(task.frame) + (180 if escaped_wall else 0)) % 360
        except RuntimeError:
            return False
        if not isfinite(forward):
            return False
        difference = (bearing - forward + 180) % 360 - 180
        if abs(difference) <= 12:
            return True
        task.turn_camera(max(-100, min(100, difference / .1)))
    return False


def _hop(task, duration):
    _require_ground(task)
    if not task.find_one('scarletthorn_flight_equipped', threshold=.85):
        return False
    task.prepare_input()
    task.send_key('t', down_time=.12, after_sleep=.1)
    task._flight_in_progress = True
    if not task.wait_until(lambda: bool(task.find_one('scarletthorn_in_flight', threshold=.85)),
                           time_out=3, raise_if_not_found=False):
        raise RuntimeError('未能确认翱翔起飞，已停止。')
    task.sleep(duration)
    task.prepare_input()
    task.send_key('space', down_time=.12, after_sleep=.3)
    if not task.wait_until(lambda: not task.find_one('scarletthorn_in_flight', threshold=.85),
                           time_out=2, raise_if_not_found=False):
        raise RuntimeError('未能确认翱翔已转为普通滑翔，已停止。')
    task.prepare_input()
    task.mining_attack(.05, after_sleep=1.2)

    clear_frames = 0
    def landed():
        nonlocal clear_frames
        ready = (_ground_controls_ready(task)
                 and bool(task.find_one('scarletthorn_flight_equipped', threshold=.85)))
        clear_frames = clear_frames + 1 if ready else 0
        return clear_frames >= 2

    if not task.wait_until(landed, time_out=10, raise_if_not_found=False):
        raise RuntimeError('下落后未能确认大世界、恢复控制及脱离攀爬，已停止。')
    task.prepare_input()  # Verify the video still advances before handing back.
    task._flight_in_progress = False
    return True


def _coarse_action_ready(task, deadline):
    """Check an ordinary ground action boundary; control-flow signals escape."""
    from .ore_vision import find_visible_ore

    _require_ground(task)
    task.defend_if_needed()
    _require_ground(task)
    if monotonic() >= deadline:
        task.log_info('粗接近达到时间上限，交给地面环搜。')
        return False
    if find_visible_ore(task.frame):
        task.log_info('粗接近已看到矿簇，交给近距识别。')
        return False
    task.prepare_input()
    _require_ground(task)
    return monotonic() < deadline


def _coarse_ground_approach(task, target, max_seconds=None):
    """Use this call's HUD bearing for a bounded ordinary ground approach.

    A near target gets <=3s of input, a middle-distance target <=10s, and an
    edge-clamped target <=24s. Refresh the coarse bearing between batches;
    distance need not decrease. A transient marker miss
    allows one additional short segment. Combat signals leave this invocation;
    a new call reads the current HUD instead of resuming navigation state.
    """
    bearing, distance = target
    if distance is not None and distance <= 6:
        return None
    edge = distance is None or distance >= 55
    middle = distance is not None and 20 < distance < 55
    if distance is None:
        # The already-open source panel showed a nearby player and target.
        # Its bearing remains valid only when the game stayed at this position.
        budget = 8.
    else:
        budget = 24. if edge else 10. if middle else min(3., max(1., (distance - 6) / 20))
    input_limit = min(budget, max_seconds) if max_seconds is not None else budget
    held_seconds = 0.
    deadline = monotonic() + 90
    uncertain = False
    for _ in range(6 if edge else 4 if middle else 1):
        if input_limit - held_seconds <= .08:
            return None
        if not _coarse_action_ready(task, deadline):
            return None
        task.send_key('w', down_time=.08, after_sleep=.2)
        held_seconds += .08
        climbed = task.leave_wall_if_climbing()
        _require_ground(task)
        if climbed:
            task.log_info('粗接近遇到攀爬并已下墙，交给地面环搜。')
            return None
        try:
            forward = task.heading(task.frame)
        except RuntimeError:
            task.log_info('粗接近无法确认当前W面向，交给地面环搜。')
            return None
        if not isfinite(forward):
            return None
        difference = (bearing - forward + 180) % 360 - 180
        key = ('w' if -45 <= difference <= 45 else 'd' if 45 < difference <= 135
               else 'a' if -135 <= difference < -45 else 's')
        task.log_info(f'沿小地图粗方向分段接近（{key}）：目标方位{bearing:.1f}度，'
                      f'W前向{forward:.1f}度，角差{difference:.1f}度，本次已按键{held_seconds:.1f}秒。')
        for _ in range(1 if uncertain else 2):
            step = min(2. if edge else 1.46, input_limit - held_seconds)
            if step <= 1e-9:
                break
            if not _coarse_action_ready(task, deadline):
                return None
            task.send_key(key, down_time=step, after_sleep=.2)
            held_seconds += step
            climbed = task.leave_wall_if_climbing()
            _require_ground(task)
            if climbed:
                task.log_info('粗接近遇到攀爬并已下墙，交给地面环搜。')
                return None
        if not edge and not middle:
            return None
        fresh_target = _rough_target(task, '途中更新')  # Never a progress check.
        if fresh_target is None:
            if uncertain or input_limit - held_seconds <= .08:
                task.log_info('补走一个短段后矿车方位仍未知，交给地面环搜。')
                return None
            uncertain = True
            task.log_info('途中暂时失跟，沿最后可靠方位仅补走一个至多2秒短段后重新采样。')
            continue
        if fresh_target[1] <= 20:
            task.log_info('小地图目标已在近区，交给地面环搜。')
            return None
        target = fresh_target
        bearing, _ = target
        uncertain = False
        if input_limit - held_seconds <= .08:
            return target
    return target


def approach_distant_tracker(task) -> bool:
    """Fly once or briefly walk along a coarse bearing, then start ground search.

    Missing/unstable HUD or unavailable equipment is an optional skip. After
    takeoff, failure to confirm flight exit/landing is an error. Neither outcome
    claims that ore was reached. Combat/input/cancellation failures propagate.
    """
    primary_error = None
    try:
        task.prepare_input()
        _require_ground(task)
        task.defend_if_needed()
        _require_ground(task)
        from .ore_vision import find_visible_ore
        if find_visible_ore(task.frame):
            return False
        target = _rough_target(task)
        if target is None:
            bearing = getattr(task, '_nearby_source_bearing', None)
            if isinstance(bearing, (float, int)) and isfinite(bearing):
                task.log_info('小地图图标重叠，按刚才选区画面确认的粗方向步行。')
                _coarse_ground_approach(task, (bearing, None))
            return False
        if target[1] <= 6:
            _require_ground(task)
            return False
        if target[1] <= 20 or not task.find_one('scarletthorn_flight_equipped', threshold=.85):
            _coarse_ground_approach(task, target)
            return False
        prewalked = target[1] >= 55
        if prewalked:
            target = _coarse_ground_approach(task, target, max_seconds=12.)
            if target is None:
                return False
        deadline = monotonic() + 30
        try:
            aligned = _align(task, target[0], deadline)
        except GroundApproachBlocked as error:
            _require_ground(task)
            task.log_info(f'跳过可选短飞：{error}')
            if not prewalked:
                _coarse_ground_approach(task, target)
            return False
        if not aligned:
            _require_ground(task)
            if not prewalked:
                _coarse_ground_approach(task, target)
            return False
        duration = min(3. if prewalked else .8, max(.2, (target[1] - 20) / 25))
        if _hop(task, duration):
            return True
        if not prewalked:
            _coarse_ground_approach(task, target)
        return False
    except BaseException as error:
        primary_error = error
        raise
    finally:
        failures = []
        for key in ('w', 'a', 's', 'd', 't', 'space'):
            try:
                task.executor.interaction.send_key_up(key)
            except Exception as error:
                failures.append(error)
        try:
            task.executor.interaction.mouse_up(key='left')
        except Exception as error:
            failures.append(error)
        if failures:
            if primary_error is None:
                raise RuntimeError('短飞未能完整释放输入，已停止。') from failures[0]
            primary_error.add_note('短飞清理时另有输入释放失败。')
