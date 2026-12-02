"""Bounded short flights along the current game's relative resource direction.

The caller must first select Scarletthorn tracking. No recorded terrain, world
coordinates, route registration, or coast-bound flight helper is used. Map
pixels bound a conservative step; they are not treated as a world-distance unit.
"""

from dataclasses import dataclass
from math import atan2, degrees, hypot
from time import monotonic

import cv2
import numpy as np
from ok import Box, TaskDisabledException

from .map_vision import _reference_frame


@dataclass(frozen=True)
class MapVector:
    player: tuple[float, float]
    cart: tuple[float, float]

    @property
    def delta(self):
        return self.cart[0] - self.player[0], self.cart[1] - self.player[1]

    @property
    def distance(self):
        return hypot(*self.delta)

    @property
    def bearing(self):
        return degrees(atan2(self.delta[1], self.delta[0])) % 360


def read_map_relative(task, frame) -> MapVector | None:
    """Read a unique arrow and cart from one native capture; reject ambiguity."""
    from .route_task import find_tracking_marker

    try:
        reference = _reference_frame(frame)
        cart = find_tracking_marker(task, frame=frame)
    except RuntimeError:
        return None
    if cart is None:
        return None
    hsv = cv2.cvtColor(reference[108:1026, 96:1824], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (22, 100, 170), (34, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    players = []
    for contour in contours:
        left, top, width, height = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if not (25 <= width <= 75 and 25 <= height <= 75 and 200 <= area <= 1800):
            continue
        hull = cv2.convexHull(contour)
        if not .55 <= area / cv2.contourArea(hull) <= .88:
            continue
        polygon = cv2.approxPolyDP(hull, .06 * cv2.arcLength(hull, True), True)
        depth = max(cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True)
                    for p in contour.reshape(-1, 2))
        if len(polygon) not in (3, 4) or depth < 4:
            continue
        # Yellow terrain can share the old arrow's hull/notch geometry. Keep
        # that geometry, but require the actual UI arrow's pale center and
        # bright yellow edge inside its silhouette. Recorded true arrows have
        # >=11% pale and >=23% bright-yellow pixels; the five terrain lookalikes
        # in the yellow-terrain regression map have zero of both. Do not pick the closest
        # contour to the basket: two genuine arrows must remain ambiguous.
        silhouette = np.zeros((height, width), np.uint8)
        shifted = contour - np.array((left, top), dtype=contour.dtype)
        cv2.drawContours(silhouette, [shifted], -1, 255, -1)
        pixels = hsv[top:top + height, left:left + width][silhouette > 0]
        pale = (pixels[:, 1] <= 100) & (pixels[:, 2] >= 235)
        bright = ((20 <= pixels[:, 0]) & (pixels[:, 0] <= 38)
                  & (pixels[:, 1] >= 100) & (pixels[:, 2] >= 235))
        if pale.mean() < .06 or bright.mean() < .12:
            continue
        (x, y), _ = cv2.minEnclosingCircle(contour)
        players.append((float(x + 96), float(y + 108)))
    if len(players) != 1:
        return None
    return MapVector(players[0], (cart.x + cart.width / 2, cart.y + cart.height / 2))


def _map_is_open(task):
    frame = _reference_frame(task.frame)
    controls = task.ocr(frame=frame, box=Box(1410, 925, 390, 145))
    if any(''.join(box.name.split()) == '切换地图' for box in controls):
        return True
    titles = task.ocr(frame=frame, box=Box(1280, 0, 640, 160))
    return any(''.join(box.name.split()) == '红针晶簇富集区域' for box in titles)


def _wait_map_or_world(task, *, world_confirmations=1):
    """Unknown transition frames authorize no key; observe for at most 3s."""
    worlds = 0

    def observe():
        nonlocal worlds
        task.next_frame()
        if task.in_team_and_world():
            worlds += 1
            return 'world' if worlds >= world_confirmations else None
        worlds = 0
        return 'map' if _map_is_open(task) else None

    return task.wait_until(observe, time_out=3, raise_if_not_found=False)


def _close_map(task):
    for attempt in range(4):
        state = _wait_map_or_world(task)
        if state == 'world':
            if task.wait_in_team_and_world(time_out=3) is not True:
                raise RuntimeError('关闭追踪地图后未确认大世界，已停止。')
            return
        if attempt == 3:
            break
        if state != 'map':
            raise RuntimeError('追踪地图关闭期间画面未知，未盲按退出。')
        task.prepare_input()
        # A subsequent landing attack must not inherit a map-button pointer.
        height, width = task.frame.shape[:2]
        task.executor.interaction.move(width / 2, height / 2)
        task.send_key('esc', down_time=.12, after_sleep=.6)
    raise RuntimeError('追踪地图未能在三层退出内返回大世界，已停止。')


def _world_vector(task):
    if not task.in_team_and_world():
        raise RuntimeError('读取远距追踪前必须确认大世界。')
    task.prepare_input()
    task.send_key('m', down_time=.2, after_sleep=.7)
    state = _wait_map_or_world(task, world_confirmations=2)
    if state == 'world':
        return None
    if state != 'map':
        raise RuntimeError('未能确认普通追踪地图，未盲按退出或起飞。')
    try:
        vector = read_map_relative(task, task.frame)
    except (TaskDisabledException, KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:
        try:
            _close_map(task)
        except (TaskDisabledException, KeyboardInterrupt, SystemExit):
            raise
        except Exception as recovery:
            error.add_note(f'追踪地图恢复另行失败：{recovery}')
        raise
    _close_map(task)
    return vector


def _align(task, bearing, deadline):
    for _ in range(12):
        if monotonic() >= deadline:
            raise RuntimeError('远距追踪转向达到时限，已停止。')
        if task.defend_if_needed():
            return False  # Combat changes the relative target; let minimap resample.
        task.prepare_input()
        task.send_key('w', down_time=.08, after_sleep=.35)
        if task.leave_wall_if_climbing():
            return False
        task.next_frame()
        difference = (bearing - task.heading(task.frame) + 180) % 360 - 180
        if abs(difference) <= 12:
            return True
        task.turn_camera(max(-100, min(100, difference / .1)))
    return False


def _hop(task, duration):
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
    if not task.wait_until(lambda: bool(task.find_one('scarletthorn_flight_equipped', threshold=.85)),
                           time_out=10, raise_if_not_found=False):
        raise RuntimeError('下落后未能确认翱翔工具恢复，已停止。')
    if not task.in_team_and_world() or task.leave_wall_if_climbing():
        raise RuntimeError('下落后未能确认可继续导航的大世界状态，已停止。')


def _settled_vector(task):
    first = _world_vector(task)
    if first is None:
        raise RuntimeError('落地后无法复核玩家与追踪目标的相对位置，已停止。')
    for _ in range(3):
        task.sleep(1)
        second = _world_vector(task)
        if second is None:
            raise RuntimeError('落地复核缺少唯一玩家或矿车，已停止。')
        if hypot(second.delta[0] - first.delta[0], second.delta[1] - first.delta[1]) <= 2:
            return second
        first = second
    raise RuntimeError('下落后的相对位置持续漂移，未确认停稳，已停止。')


def approach_distant_tracker(task) -> bool:
    """Return in world; False means no flight and caller may use minimap.

    True means one or two short flights passed target-progress and XY-settling
    checks, not that ore was reached. Once takeoff occurs, missing landing or
    progress evidence raises instead of pretending a safe fallback. Every input
    is bounded and released; cancellation propagates unchanged.
    """
    deadline = monotonic() + 90
    primary_error = None
    try:
        from .minimap_tracking import read_minimap_tracking, MinimapTrackingError
        if not task.in_team_and_world():
            raise RuntimeError('远距追踪起点未确认大世界，已停止。')
        # A close complete HUD marker is stronger range evidence than large-map
        # pixels at an unknown zoom. Confirm it twice before skipping all flight.
        try:
            task.next_frame()
            close = read_minimap_tracking(task, task.frame)
            if close.distance <= 20:
                task.sleep(.2)
                task.next_frame()
                if not task.in_team_and_world():
                    raise RuntimeError('近距追踪复核时已离开大世界，已停止。')
                confirmed = read_minimap_tracking(task, task.frame)
                if (confirmed.distance <= 20 and
                        hypot(confirmed.cart[0] - close.cart[0],
                              confirmed.cart[1] - close.cart[1]) <= 8):
                    return False
        except MinimapTrackingError:
            pass  # Missing/far HUD evidence permits the ordinary-map check.
        vector = _world_vector(task)
        if vector is None or vector.distance <= 30:
            return False
        if not task.find_one('scarletthorn_flight_equipped', threshold=.85):
            return False
        flew = False
        for _ in range(2):
            if vector.distance <= 30:
                return flew
            if monotonic() >= deadline or not _align(task, vector.bearing, deadline):
                return flew
            before = vector
            # Zoom is unknown: keep each hop short and inspect actual progress.
            duration = min(1., max(.2, (vector.distance - 30) / 100))
            _hop(task, duration)
            flew = True
            vector = _settled_vector(task)
            task._flight_in_progress = False
            if vector.distance >= before.distance - 2:
                raise RuntimeError('短飞后未确认接近追踪目标，已停止重复起飞。')
            difference = (vector.bearing - before.bearing + 180) % 360 - 180
            if abs(difference) > 60 and vector.distance > 30:
                raise RuntimeError('短飞后追踪方位异常变化，已停止。')
        return flew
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
                raise RuntimeError('远距追踪未能完整释放输入，已停止。') from failures[0]
            primary_error.add_note('远距追踪清理时另有输入释放失败。')
