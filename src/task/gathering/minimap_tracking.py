"""Short ground navigation toward a visible minimap enrichment marker.

Coordinates are normalized 1920x1080 pixels. The recorded HUD has a north-up
minimap; the yellow arrow follows the character. A short W pulse samples the
camera-relative forward direction before choosing each ground movement key.
No world coordinates, recorded route or large-map input is used here.
"""

from dataclasses import dataclass, replace
from math import atan2, degrees, hypot, isfinite
from time import monotonic

import cv2
import numpy as np

from ok import Box
from .map_vision import _reference_frame


class MinimapTrackingError(RuntimeError):
    """The local target or arrival could not be confirmed; no further movement."""


@dataclass(frozen=True)
class TrackingObservation:
    player: tuple[float, float]
    cart: tuple[float, float]
    heading: float
    confidence: float
    offset: tuple[float, float] = (0., 0.)

    @property
    def target(self):
        return self.cart[0] + self.offset[0], self.cart[1] + self.offset[1]

    @property
    def distance(self):
        return hypot(self.target[0] - self.player[0], self.target[1] - self.player[1])


def _player_arrow(frame):
    hsv = cv2.cvtColor(frame[88:164, 95:171], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (20, 90, 160), (38, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arrows = []
    for contour in contours:
        _, _, width, height = cv2.boundingRect(contour)
        if not (25 <= width <= 65 and 25 <= height <= 65
                and 250 <= cv2.contourArea(contour) <= 1600):
            continue
        hull = cv2.convexHull(contour)
        depth, tail = max((cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True),
                           (float(p[0]), float(p[1]))) for p in contour.reshape(-1, 2))
        tip = max(hull.reshape(-1, 2), key=lambda p: hypot(p[0] - tail[0], p[1] - tail[1]))
        if not 4 <= depth <= 20 or hypot(tip[0] - tail[0], tip[1] - tail[1]) < 16:
            continue
        (x, y), _ = cv2.minEnclosingCircle(contour)
        player = float(x + 95), float(y + 88)
        if hypot(player[0] - 128, player[1] - 124) > 16:
            continue
        heading = degrees(atan2(tip[1] - tail[1], tip[0] - tail[0])) % 360
        arrows.append((player, heading))
    if len(arrows) != 1:
        raise MinimapTrackingError('无法唯一确认小地图中心的角色箭头，已停止移动。')
    return arrows[0]


def _clipped_edge_carts(task, frame):
    """Verify the existing basket core's visible inward half at a circular edge.

    Inward half masks propose positions without requiring the hidden pixels.
    Acceptance requires .85 over >=40% of the same exported template, with
    substantial contrast and edges. No lower threshold or new sprite is used.
    The fixed inner HUD disk excludes the rim/overlaid world for every bearing.
    """
    name = 'scarletthorn_minimap_tracking_edge'
    source = task.executor.feature_set.get_feature_by_name(frame, name).mat
    template = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = template.shape
    yy, xx = np.indices(template.shape)
    edges = cv2.Canny(template, 40, 100) > 0
    result = []
    proposals = {}
    for angle in np.arange(0, 2 * np.pi, np.pi / 8):
        inward = ((xx - width / 2) * np.cos(angle)
                  + (yy - height / 2) * np.sin(angle) <= -2).astype(np.uint8) * 255
        for box in task.find_feature(name, frame=frame, threshold=.85, template=source,
                                     mask_function=lambda _, mask=inward: mask,
                                     box=Box(24, 20, 210, 205), use_gray_scale=True):
            proposals[(box.x, box.y)] = box
    for box in proposals.values():
        center = box.x + width / 2, box.y + height / 2
        if not 74 <= hypot(center[0] - 128, center[1] - 124) <= 96:
            continue
        visible = (xx + box.x - 128) ** 2 + (yy + box.y - 124) ** 2 <= 84 ** 2
        if (np.count_nonzero(visible) < .4 * template.size
                or np.std(template[visible]) < 25
                or np.count_nonzero(visible & edges) < 20):
            continue
        patch = gray[box.y:box.y + height, box.x:box.x + width]
        score = float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED,
                                       mask=visible.astype(np.uint8) * 255)[0, 0])
        if isfinite(score) and .85 <= score <= 1.000001:
            result.append((center, min(score, 1.)))
    return result


def _basket_rail_carts(task, frame):
    """Match the same basket's twin uprights/crossbar despite other HUD icons.

    The exported core includes lower background that changes when a pickaxe or
    down-arrow overlaps. Its interior rail mask retains both uprights and the
    crossbar. A 3px blur reduces video antialiasing; .85 acceptance is unchanged,
    with an additional .70 agreement check over the complete unblurred core.
    """
    name = 'scarletthorn_minimap_tracking_edge'
    source = task.executor.feature_set.get_feature_by_name(frame, name).mat
    template = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = template.shape
    yy, xx = np.indices(template.shape)
    rails = ((xx >= 1) & (xx < width - 1) & (yy >= 1) & (yy < height * 5 / 9))
    mask = rails.astype(np.uint8) * 255
    result = []
    for box in task.find_feature(name, frame=frame, threshold=.85,
                                 template=cv2.GaussianBlur(template, (3, 3), 0),
                                 mask_function=lambda _: mask, use_gray_scale=True,
                                 frame_processor=lambda image: cv2.GaussianBlur(image, (3, 3), 0),
                                 box=Box(24, 20, 210, 205)):
        center = box.x + width / 2, box.y + height / 2
        if hypot(center[0] - 128, center[1] - 124) + hypot(width, height) / 2 > 106:
            continue
        patch = gray[box.y:box.y + height, box.x:box.x + width]
        agreement = float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)[0, 0])
        if (isfinite(agreement) and agreement >= .7
                and isfinite(box.confidence) and .85 <= box.confidence <= 1):
            result.append((center, box.confidence))
    return result


def read_minimap_tracking(task, frame) -> TrackingObservation:
    """Read one complete or circle-clipped cart and arrow from the same frame."""
    try:
        frame = _reference_frame(frame)
    except RuntimeError as error:
        raise MinimapTrackingError('小地图画面尺寸不受支持，已停止移动。') from error
    player, heading = _player_arrow(frame)
    carts = []
    try:
        for name in ('scarletthorn_minimap_tracking', 'scarletthorn_minimap_tracking_small',
                     'scarletthorn_minimap_tracking_edge'):
            for box in task.find_feature(name, frame=frame, threshold=.85,
                                         box=Box(24, 20, 210, 205),
                                         use_gray_scale=name == 'scarletthorn_minimap_tracking_edge'):
                center = box.x + box.width / 2, box.y + box.height / 2
                if (not isfinite(box.confidence) or not .85 <= box.confidence <= 1
                        or hypot(center[0] - 128, center[1] - 124)
                        + hypot(box.width, box.height) / 2 > 106):
                    continue
                if not any(hypot(center[0] - seen[0][0], center[1] - seen[0][1]) < 12
                           for seen in carts):
                    carts.append((center, box.confidence))
        for center, confidence in (_clipped_edge_carts(task, frame)
                                   + _basket_rail_carts(task, frame)):
            if not any(hypot(center[0] - seen[0][0], center[1] - seen[0][1]) < 12
                       for seen in carts):
                carts.append((center, confidence))
    except ValueError as error:
        raise MinimapTrackingError('小地图追踪模板不可用，已停止移动。') from error
    if len(carts) != 1:
        raise MinimapTrackingError('未能唯一确认小地图富集区矿车标记，已停止移动。')
    return TrackingObservation(player, carts[0][0], heading, carts[0][1])


def minimap_terrain_motion(before, after, cart):
    """Return consistent terrain translation, or None when flow is uncertain.

    The player, tracking marker, fixed left control and outer HUD are excluded.
    A clamped edge marker can remain stationary while the terrain scrolls.
    """
    before, after = _reference_frame(before), _reference_frame(after)
    a = cv2.cvtColor(before[20:225, 20:235], cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(after[20:225, 20:235], cv2.COLOR_BGR2GRAY)
    mask = np.zeros(a.shape, np.uint8)
    cv2.circle(mask, (109, 103), 84, 255, -1)
    cv2.circle(mask, (109, 103), 30, 0, -1)
    cv2.circle(mask, (34, 105), 32, 0, -1)
    cv2.circle(mask, (round(cart[0] - 20), round(cart[1] - 20)), 30, 0, -1)
    try:
        points = cv2.goodFeaturesToTrack(a, maxCorners=80, qualityLevel=.01,
                                        minDistance=5, mask=mask)
        if points is None or len(points) < 8:
            return None
        forward, good_forward, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
        if forward is None:
            return None
        backward, good_backward, _ = cv2.calcOpticalFlowPyrLK(b, a, forward, None)
        if backward is None:
            return None
        valid = (good_forward.ravel().astype(bool) & good_backward.ravel().astype(bool)
                 & (np.linalg.norm(points - backward, axis=2).ravel() <= 1)
                 & np.isfinite(forward).all(axis=(1, 2)))
        endpoints = np.rint(forward[:, 0]).astype(int)
        valid &= ((endpoints[:, 0] >= 0) & (endpoints[:, 0] < a.shape[1])
                  & (endpoints[:, 1] >= 0) & (endpoints[:, 1] < a.shape[0]))
        selected = np.flatnonzero(valid)
        if len(selected) < 8:
            return None
        selected = selected[mask[endpoints[selected, 1], endpoints[selected, 0]] > 0]
        if len(selected) < 8:
            return None
        vectors = (forward - points)[selected, 0]
        median = np.median(vectors, axis=0)
        coherent = np.linalg.norm(vectors - median, axis=1) <= 1.5
        if coherent.mean() < .7 or coherent.sum() < 8 or np.linalg.norm(median) > 12:
            return None
        median = np.median(vectors[coherent], axis=0)
        return float(median[0]), float(median[1])
    except cv2.error:
        return None


def approach_tracked_area(task, offset=(0, 0)) -> TrackingObservation:
    """Return only after two confirmed observations within 20 minimap pixels.

    ``offset`` is a local north-up minimap displacement from the cart, bounded
    to 30 reference pixels. Unknown targets/stalls/budgets raise
    MinimapTrackingError; combat, connection and cancellation errors propagate.
    The caller should then search for ore visually, rather than assume a node
    exists at the cart center. No key is held across a checkpoint or observation.
    """
    try:
        offset = tuple(float(value) for value in offset)
        valid = len(offset) == 2 and all(isfinite(value) for value in offset) and hypot(*offset) <= 30
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError('小地图搜索偏移必须是半径30像素以内的两个有限数值。')
    deadline, walked = monotonic() + 90, 0.
    best, previous, stalls = None, None, 0
    stall_origin, stall_stable, detour_used = None, True, False
    previous_frame, observed_frame = None, None
    primary_error = None

    def observe():
        nonlocal observed_frame
        for attempt in range(6):
            if monotonic() >= deadline:
                raise MinimapTrackingError('小地图导航已达到时间上限，已停止。')
            task.next_frame()
            if not task.in_team_and_world():
                raise MinimapTrackingError('小地图导航未能确认大世界界面，已停止移动。')
            frame = task.frame
            try:
                result = replace(read_minimap_tracking(task, frame), offset=offset)
                observed_frame = frame
                return result
            except MinimapTrackingError:
                if attempt == 5:
                    raise
                # Marker bounce/occlusion grants no permission to move blindly.
                task.sleep(min(.2, max(0, deadline - monotonic())))

    def pulse(key, duration):
        nonlocal walked
        if walked + duration > 20 or monotonic() >= deadline:
            raise MinimapTrackingError('小地图导航已达到移动或时间上限，已停止。')
        task.prepare_input()
        if monotonic() >= deadline:
            raise MinimapTrackingError('小地图导航已达到时间上限，已停止。')
        walked += duration
        task.send_key(key, down_time=duration, after_sleep=.3)

    def direction_for(seen):
        desired = degrees(atan2(seen.target[1] - seen.player[1],
                                seen.target[0] - seen.player[0])) % 360
        difference = (desired - seen.heading + 180) % 360 - 180
        direction = ('w' if -45 <= difference <= 45 else 'd' if 45 < difference <= 135
                     else 'a' if -135 <= difference < -45 else 's')
        return direction, difference

    def terrain_advanced(before, before_frame, after, after_frame):
        if (before is None or before_frame is None
                or hypot(before.cart[0] - before.player[0], before.cart[1] - before.player[1]) < 55
                or hypot(after.cart[0] - after.player[0], after.cart[1] - after.player[1]) < 55):
            return False
        motion = minimap_terrain_motion(before_frame, after_frame, before.cart)
        if motion is None:
            return False
        dx, dy = before.target[0] - before.player[0], before.target[1] - before.player[1]
        projected = -(motion[0] * dx + motion[1] * dy) / before.distance
        return projected >= .5 and hypot(*motion) >= .6

    def detour(stalled):
        """Try one perpendicular sidestep and one fresh camera-relative retry."""
        start_frame = observed_frame.copy()

        def step(key, duration, before):
            if task.defend_if_needed():
                raise MinimapTrackingError('绕障期间发生战斗，已停止当前移动并等待重新定位。')
            pulse(key, duration)  # Shares the original elapsed/held-key budget.
            after = observe()  # Requires world and a recognized marker.
            if hypot(after.cart[0] - before.cart[0], after.cart[1] - before.cart[1]) > 8:
                raise MinimapTrackingError('绕障时矿车标记不稳定，已停止移动。')
            return after

        primed = step('w', .08, stalled)
        primary, difference = direction_for(primed)
        keys = ('w', 'd', 's', 'a')
        index = keys.index(primary)
        residual = (difference - index * 90 + 180) % 360 - 180
        # Pick the perpendicular side nearest the live target bearing; ties
        # use the left side. No world coordinate or obstacle map is assumed.
        side = keys[(index + (1 if residual > 0 else -1)) % 4]
        lateral = step(side, .35, primed)
        primed = step('w', .08, lateral)
        retry = step(direction_for(primed)[0], min(.35, max(.12, (primed.distance - 20) / 50)), primed)
        if (retry.distance > stalled.distance - 2
                and not terrain_advanced(stalled, start_frame, retry, observed_frame)):
            raise MinimapTrackingError('单次绕障后仍未能接近矿车目标，已停止移动。')
        return retry

    try:
        for _ in range(40):
            if monotonic() >= deadline:
                break
            if task.defend_if_needed():
                best, previous, stalls = None, None, 0
                stall_origin, stall_stable = None, True
                previous_frame = None
            seen = observe()
            if seen.distance <= 20:
                task.sleep(.2)
                confirmed = observe()
                if (confirmed.distance <= 20 and
                        hypot(confirmed.cart[0] - seen.cart[0], confirmed.cart[1] - seen.cart[1]) <= 8):
                    return confirmed
                continue
            if previous is not None and hypot(seen.cart[0] - previous.cart[0],
                                              seen.cart[1] - previous.cart[1]) > 35:
                raise MinimapTrackingError('小地图追踪目标发生异常跳变，已停止移动。')
            terrain_progress = terrain_advanced(previous, previous_frame, seen, observed_frame)
            if best is None or seen.distance <= best - 2 or terrain_progress:
                best, stalls = seen.distance, 0
                stall_origin, stall_stable = None, True
            else:
                if stalls == 0:
                    stall_origin = previous.cart if previous is not None else seen.cart
                stall_stable &= hypot(seen.cart[0] - stall_origin[0], seen.cart[1] - stall_origin[1]) <= 8
                stalls += 1
                if stalls >= 3:
                    if not stall_stable:
                        raise MinimapTrackingError('连续无进展且矿车标记不稳定，未尝试绕障，已停止。')
                    if detour_used:
                        raise MinimapTrackingError('单次绕障后再次连续三次未能接近目标，已停止。')
                    detour_used = True
                    recovered = detour(seen)
                    best, previous, stalls = recovered.distance, recovered, 0
                    previous_frame = observed_frame.copy()
                    stall_origin, stall_stable = None, True
                    continue
            before_probe = seen
            pulse('w', .08)
            if task.defend_if_needed():
                best, previous, stalls = None, None, 0
                stall_origin, stall_stable = None, True
                previous_frame = None
                continue
            seen = observe()
            if hypot(seen.cart[0] - before_probe.cart[0], seen.cart[1] - before_probe.cart[1]) > 35:
                raise MinimapTrackingError('小地图追踪目标在探向时发生异常跳变，已停止移动。')
            if seen.distance <= 20:
                continue
            direction = direction_for(seen)[0]
            previous, previous_frame = seen, observed_frame.copy()
            pulse(direction, min(.6, max(.12, (seen.distance - 20) / 50)))
        raise MinimapTrackingError('小地图导航达到次数或时间上限，尚未确认到达，已停止。')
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
                raise RuntimeError('小地图导航未能完整释放方向键，已停止。') from failures[0]
            primary_error.add_note('小地图导航清理时另有方向键释放失败。')
