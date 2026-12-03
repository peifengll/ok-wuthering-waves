"""One bounded ground-search sector: move left and turn inward to the right."""

import asyncio
from math import isfinite

from ok import TaskDisabledException
from .cloud_surface import get_game_surface


_TURN = '''(surface, dx) => {
    const bounds = surface.getBoundingClientRect();
    const x = bounds.x + bounds.width / 2;
    const y = bounds.y + bounds.height / 2;
    if (document.elementFromPoint(x, y) !== surface) return false;
    const event = new MouseEvent('mousemove', {
        bubbles: true, clientX: x, clientY: y,
        movementX: dx, movementY: 0
    });
    surface.dispatchEvent(event);
    return event.movementX === dx && event.movementY === 0;
}'''


def _batch(task, units):
    """Dispatch at most three positive events under one validated surface."""
    task.sleep(.001)  # Check task cancellation without repeating cloud gates.
    if not task.in_team_and_world():
        raise RuntimeError('环搜转向前未能确认大世界界面，已停止。')
    capture = task.executor.interaction.capture
    deltas = [100] * (units // 100)
    if units % 100:
        deltas.append(units % 100)

    async def dispatch():
        surface = await get_game_surface(capture.page)
        for index, delta in enumerate(deltas):
            if await surface.evaluate(_TURN, delta) is not True:
                raise RuntimeError('云游戏环搜转镜未获得明确确认，已停止。')
            if index + 1 < len(deltas):
                await asyncio.sleep(.08)
        return len(deltas)

    async def bounded():
        try:
            return await asyncio.wait_for(dispatch(), timeout=2)
        except Exception as error:
            return error

    operation = bounded()
    try:
        result = capture.run_in_loop(operation)
    except TaskDisabledException:
        raise
    except Exception as error:
        raise RuntimeError('无法执行云游戏环搜转向，已停止。') from error
    finally:
        operation.close()
    if isinstance(result, TaskDisabledException):
        raise result
    if isinstance(result, Exception):
        raise RuntimeError('无法执行云游戏环搜转向，已停止。') from result
    if type(result) is not int or result != len(deltas):
        raise RuntimeError('环搜转镜结果未能确认，已停止。')
    return result


def _read_heading(task):
    task.next_frame()
    if not task.in_team_and_world() or task.frame is None:
        raise RuntimeError('环搜探向后未能确认大世界画面，已停止。')
    try:
        heading = task.heading(task.frame)
        return float(heading) % 360 if isfinite(heading) else None
    except (RuntimeError, ValueError, TypeError):
        # An obscured or stale arrow cannot establish angular completion.
        return None


def _angle(before, after):
    if before is None or after is None:
        return None
    delta = (after - before) % 360
    # Preserve large raw turns as evidence to stop further input, rather than
    # treating a 105-degree overshoot as an unchanged/unreadable arrow.
    return delta if delta <= 180 else None


def _settled_heading(task, previous=None, origin=None):
    # W exposes camera forward; subsequent retries only wait/read fresh frames.
    task.send_key('w', down_time=.08, after_sleep=.2)
    current = _read_heading(task)
    maximum = _angle(origin, current)
    for reads in range(1, 4):
        task.sleep(.15)
        after = _read_heading(task)
        raw = _angle(origin, after)
        if raw is not None:
            maximum = raw if maximum is None else max(maximum, raw)
        difference = abs((after - current + 180) % 360 - 180) if after is not None and current is not None else None
        change = _angle(previous, after)
        changed = previous is None or (change is not None and change >= 3)
        if difference is not None and difference <= 3 and changed:
            return after, True, reads, maximum
        current = after
    return current, False, 3, maximum


def sweep_sector(task):
    """Move A for 0.8s, then coarse-calibrate a clockwise sector near 30 degrees.

    The caller supplies a safe ground search state and checks combat between
    sectors. This helper verifies the world HUD and refuses known active flight.
    It never opens a map or reads target distances. After an initial 200 units,
    fresh settled angles may authorize corrections of at most 100 units, with a
    400-unit total cap. Uncertain arrows are reobserved before a nominal fallback
    of at most 350 total units. Input/capture and
    cancellation failures still propagate. No completed 360-degree circuit is
    inferred from a count of calls.
    """
    if not task.in_team_and_world() or getattr(task, '_flight_in_progress', False):
        raise RuntimeError('环搜需要已确认的大世界地面状态，已停止移动。')
    result = {'heading_before': None, 'heading_after': None, 'turned_degrees': None,
              'calibrated': False, 'events': 0, 'mouse_dx_total': 0,
              'lateral_key': 'a', 'lateral_seconds': .8, 'mouse_direction': 'right',
              'heading_refresh_reads': 0, 'heading_stable': False,
              'heading_delta_raw': None, 'max_observed_degrees': None}
    primary_error = None
    try:
        task.prepare_input()
        task.send_key('a', down_time=.8, after_sleep=.2)
        before, baseline_stable, reads, _ = _settled_heading(task)
        result['heading_before'] = before
        result['heading_refresh_reads'] += reads
        origin = before if baseline_stable else None
        previous = origin
        units, fallback = 200, False
        for _ in range(3):
            result['events'] += _batch(task, units)
            result['mouse_dx_total'] += units
            after, stable, reads, maximum = _settled_heading(task, previous, origin)
            result['heading_after'] = after
            result['heading_refresh_reads'] += reads
            result['heading_stable'] = stable
            delta = _angle(origin, after)
            result['heading_delta_raw'] = (after - origin) % 360 if origin is not None and after is not None else None
            if maximum is not None:
                old_maximum = result['max_observed_degrees']
                result['max_observed_degrees'] = maximum if old_maximum is None else max(old_maximum, maximum)
            maximum = result['max_observed_degrees']
            result['turned_degrees'] = delta if stable and delta is not None and delta >= 3 else (
                maximum if maximum is not None and maximum >= 24 else None)
            # Any raw observation that has reached the sector forbids more turn
            # input, even if later frames are inconsistent or have not settled.
            if maximum is not None and maximum >= 24:
                break
            if origin is not None and after is not None and delta is None:
                # A contradictory direction is not permission to add input.
                break
            if fallback:
                break
            increment = _angle(previous, after)
            if origin is None or not stable or increment is None or increment < 3:
                units = 350 - result['mouse_dx_total']
                if units <= 0:
                    break
                fallback = True
                continue
            remaining = 400 - result['mouse_dx_total']
            if remaining <= 0:
                break
            # Use the last settled batch's gain, not a stale cumulative ratio.
            needed = round((30 - delta) * units / increment)
            units = min(100, remaining, max(1, needed))
            previous = after
        measured = result['turned_degrees']
        maximum = result['max_observed_degrees']
        result['calibrated'] = (result['heading_stable'] and measured is not None
                                and 24 <= measured <= 40 and maximum <= 40)
        return result
    except BaseException as error:
        primary_error = error
        raise
    finally:
        failures = []
        for key in 'wasd':
            try:
                task.executor.interaction.send_key_up(key)
            except Exception as error:
                failures.append(error)
        if failures:
            if primary_error is None:
                raise RuntimeError('环搜未能完整释放方向键，已停止。') from failures[0]
            primary_error.add_note('环搜清理时另有方向键释放失败。')
