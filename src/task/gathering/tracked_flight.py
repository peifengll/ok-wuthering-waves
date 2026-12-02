"""Bounded short flights along the current game's relative resource direction.

The caller must first select Scarletthorn tracking. No recorded terrain, world
coordinates, route registration, or coast-bound flight helper is used. HUD
pixels bound each step; large-map and HUD distances are never mixed.
"""

from dataclasses import dataclass
from math import atan2, degrees, hypot
from time import monotonic

import cv2
import numpy as np
from ok import Box, TaskDisabledException

from .map_vision import _reference_frame


class GroundApproachBlocked(RuntimeError):
    """A bounded ground manoeuvre ended before takeoff. Recheck the source."""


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
    def opened():
        task.next_frame()
        return _map_is_open(task)
    # A delayed M may leave several valid world frames before the map arrives.
    # Observe the entire opening window; never treat those first frames as a
    # rejected key or send another toggle while it is still in flight.
    if not task.wait_until(opened, time_out=3, raise_if_not_found=False):
        task.next_frame()
        if not _map_is_open(task):
            if task.in_team_and_world():
                task.next_frame()
                if task.in_team_and_world():
                    return None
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
    escaped_wall = False
    reversed_time = 0.

    def probe(key, duration):
        nonlocal reversed_time
        if key == 's' and reversed_time + duration > .5 + 1e-9:
            raise GroundApproachBlocked('下墙后仍无法对准矿车，已停止后退和起飞。')
        if task.wait_in_team_and_world(time_out=3) is not True:
            raise RuntimeError('飞行转向前未能确认大世界，已停止。')
        task.prepare_input()
        if monotonic() >= deadline:
            raise RuntimeError('远距追踪转向达到时限，已停止。')
        task.send_key(key, down_time=duration, after_sleep=.35)
        if key == 's':
            reversed_time += duration

    for _ in range(12):
        if monotonic() >= deadline:
            raise RuntimeError('远距追踪转向达到时限，已停止。')
        if task.defend_if_needed():
            return False  # Combat changes the relative target; let minimap resample.
        # Once W has touched a wall, never prime W against that wall again.
        # Short reverse samples measure camera forward as character heading+180.
        probe('s' if escaped_wall else 'w', .05 if escaped_wall else .08)
        if task.leave_wall_if_climbing():
            if escaped_wall:
                raise GroundApproachBlocked('下墙后再次进入攀爬，已停止重复贴墙或起飞。')
            escaped_wall = True
            task.next_frame()
            probe('s', .25)
        task.next_frame()
        if not task.in_team_and_world() or task.is_climbing():
            raise RuntimeError('后退或转向后仍未确认脱离攀爬，已停止起飞。')
        forward = (task.heading(task.frame) + (180 if escaped_wall else 0)) % 360
        difference = (bearing - forward + 180) % 360 - 180
        if abs(difference) <= 12:
            return True
        task.turn_camera(max(-100, min(100, difference / .1)))
    return False


def _hop(task, duration):
    task.next_frame()
    if not task.in_team_and_world() or task.is_climbing():
        raise RuntimeError('起飞前未确认大世界或仍在攀爬，已停止。')
    if not task.find_one('scarletthorn_flight_equipped', threshold=.85):
        raise RuntimeError('起飞前翱翔工具未能确认已装备，已停止。')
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


@dataclass(frozen=True)
class _HudSample:
    vector: MapVector
    frame: np.ndarray


def _hud_pair(task, deadline, *, delay=.2, drift=3):
    from .minimap_tracking import read_minimap_tracking, MinimapTrackingError
    samples = []
    for index in range(2):
        if monotonic() >= deadline:
            raise RuntimeError('小地图飞行复核达到时限，已停止。')
        task.next_frame()
        if not task.in_team_and_world():
            raise RuntimeError('小地图飞行复核未确认大世界，已停止。')
        frame = task.frame
        seen = read_minimap_tracking(task, frame)
        samples.append(_HudSample(MapVector(seen.player, seen.cart), frame.copy()))
        if index == 0:
            task.sleep(delay)
    before, after = samples
    if (hypot(after.vector.cart[0] - before.vector.cart[0],
              after.vector.cart[1] - before.vector.cart[1]) > 8
            or hypot(after.vector.delta[0] - before.vector.delta[0],
                     after.vector.delta[1] - before.vector.delta[1]) > drift):
        raise MinimapTrackingError('两帧小地图矿车相对位置不稳定，已停止起飞。')
    return before, after


def _settled_hud(task, deadline):
    from .minimap_tracking import minimap_terrain_motion, MinimapTrackingError
    for _ in range(3):
        try:
            first, second = _hud_pair(task, deadline, delay=1, drift=2)
        except MinimapTrackingError:
            continue
        if max(first.vector.distance, second.vector.distance) >= 55:
            # A clamped marker can be stationary while the player still moves.
            motion = minimap_terrain_motion(first.frame, second.frame, first.vector.cart)
            if motion is None or hypot(*motion) > .75:
                continue
        return second
    raise RuntimeError('下落后小地图位置或地形仍不稳定，未确认停稳，已停止。')


def _hud_progress(before, after):
    from .minimap_tracking import minimap_terrain_motion
    if max(before.vector.distance, after.vector.distance) < 55:
        return after.vector.distance <= before.vector.distance - 2
    if after.vector.distance < 55 and after.vector.distance <= before.vector.distance - 2:
        return True  # The target has visibly left the edge clamp.
    motion = minimap_terrain_motion(before.frame, after.frame, before.vector.cart)
    if motion is None:
        return False
    dx, dy = before.vector.delta
    projected = -(motion[0] * dx + motion[1] * dy) / before.vector.distance
    return projected >= .5 and hypot(*motion) >= .6


def approach_distant_tracker(task) -> bool:
    """Return in world; False means no flight and caller may use minimap.

    Normal flight uses only stable HUD observations. At most one initial large
    map inspection can supplement missing HUD evidence; it never supplies a
    different distance unit for landing/progress. True means one or two checked
    hops, not arrival at ore. Missing post-flight evidence stops the task.
    """
    deadline = monotonic() + 90
    primary_error = None
    try:
        from .minimap_tracking import MinimapTrackingError
        if not task.in_team_and_world():
            raise RuntimeError('远距追踪起点未确认大世界，已停止。')
        try:
            _, sample = _hud_pair(task, deadline)
        except MinimapTrackingError:
            correction = _world_vector(task)  # A single initial correction.
            if correction is None:
                return False
            try:
                _, sample = _hud_pair(task, deadline)
            except MinimapTrackingError:
                return False
            # Both maps are north-up. Only bearing is comparable across their
            # different/unknown zooms; never transfer a distance or arrival gate.
            difference = (correction.bearing - sample.vector.bearing + 180) % 360 - 180
            if abs(difference) > 30:
                raise GroundApproachBlocked('大图与HUD矿车方位不一致，已停止起飞。')
        if sample.vector.distance <= 20:
            return False
        if not task.find_one('scarletthorn_flight_equipped', threshold=.85):
            return False
        flew = False
        for _ in range(2):
            if sample.vector.distance <= 20:
                return flew
            if monotonic() >= deadline or not _align(task, sample.vector.bearing, deadline):
                return flew
            # Probe movements used for alignment cannot count as flight progress.
            try:
                _, before = _hud_pair(task, deadline)
            except MinimapTrackingError as error:
                if error.__cause__ is not None:
                    raise  # A capture or template failure also affects ground navigation.
                # No takeoff is pending here. The ground search can reacquire the
                # marker or inspect the visible terrain when the cart is covered.
                return flew
            if before.vector.distance <= 20:
                return flew
            bearing_change = (before.vector.bearing - sample.vector.bearing + 180) % 360 - 180
            if abs(bearing_change) > 12:
                raise GroundApproachBlocked('对准后矿车方向发生变化，已停止起飞并等待重新识别。')
            duration = min(.8, max(.2, (before.vector.distance - 20) / 60))
            _hop(task, duration)
            flew = True
            sample = _settled_hud(task, deadline)
            task._flight_in_progress = False
            if not _hud_progress(before, sample):
                raise RuntimeError('短飞后未确认接近追踪目标，已停止重复起飞。')
            difference = (sample.vector.bearing - before.vector.bearing + 180) % 360 - 180
            if abs(difference) > 60 and sample.vector.distance > 20:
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
