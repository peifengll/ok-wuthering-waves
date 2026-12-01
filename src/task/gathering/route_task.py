"""Bounded visual Scarletthorn gathering on the recorded coast map."""

import json
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from uuid import uuid4

import cv2
from ok import Box

from src.task.BaseWWTask import BaseWWTask
from src.task.gathering.browser_focus import focus_cloud_game_video
from src.task.gathering.cloud_session import ensure_cloud_session_connected
from src.task.gathering.map_vision import _reference_frame, find_route_anchor
from src.task.gathering.navigation import Point, ProgressGuard
from src.task.gathering.ore_vision import find_visible_ore
from src.task.gathering.receipts import ScarletthornReceipts
from src.task.gathering.stream_health import ensure_cloud_frames_advance


def arrow_geometry(contour):
    """Read a tail indentation without fragile convex-hull index ordering."""
    hull = cv2.convexHull(contour)
    points = contour.reshape(-1, 2)
    depth, tail = max((cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True),
                       (float(p[0]), float(p[1]))) for p in points)
    tip = max(hull.reshape(-1, 2),
              key=lambda p: hypot(float(p[0]) - tail[0], float(p[1]) - tail[1]))
    return depth, tail, (float(tip[0]), float(tip[1]))


_MAP = Box(96, 108, 1728, 918)
_PANEL = Box(1280, 0, 640, 1080)
_DIALOG = Box(250, 230, 1420, 680)
_TITLE = '红针晶簇富集区域'
_PROMPT = '是否快速旅行至附近信标并追踪目标'
_CLOSER_PROMPT = '当前位置更接近目标点，是否确认使用快速旅行'


def _text(box):
    return ''.join(str(box.name).split())


def _inside(box, bounds):
    return (all(isfinite(value) for value in (box.x, box.y, box.width, box.height))
            and box.width > 0 and box.height > 0
            and bounds.x <= box.x and bounds.y <= box.y
            and box.x + box.width <= bounds.x + bounds.width
            and box.y + box.height <= bounds.y + bounds.height)


def _click(task, box):
    if not _inside(box, Box(0, 0, 1920, 1080)):
        raise RuntimeError('Tracking control is outside the reference frame')
    task.prepare_input()
    task.click_relative((box.x + box.width / 2) / 1920,
                        (box.y + box.height / 2) / 1080, after_sleep=.7)


def _unique_text(boxes, text, bounds):
    matches = [box for box in boxes if _text(box) == text and _inside(box, bounds)]
    if len(matches) != 1:
        raise RuntimeError(f'Expected exactly one tracking control: {text}')
    return matches[0]


def confirm_tracking_dialog(task):
    """Confirm only the two observed free-travel prompts, never a generic modal."""
    frame = _reference_frame(task.frame)
    dialog = task.ocr(frame=frame, box=_DIALOG)
    text = ''.join(_text(box) for box in dialog)
    if not any(prompt in text for prompt in (_PROMPT, _CLOSER_PROMPT)):
        return False
    _click(task, _unique_text(dialog, '确认', _DIALOG))
    return True


def find_tracking_marker(task):
    """Match small icons at native resolution, then return reference geometry."""
    native = task.frame
    _reference_frame(native)  # Validate the supported capture geometry.
    scale = 1920 / native.shape[1]
    native_map = Box(_MAP.x / scale, _MAP.y / scale,
                     _MAP.width / scale, _MAP.height / scale)
    carts = []
    # The centered core excludes the translucent tracking ring/background;
    # retain the larger templates for selected and previously recorded states.
    for name in ('scarletthorn_map_tracking', 'scarletthorn_map_tracking_selected',
                 'scarletthorn_map_tracking_core'):
        for cart in task.find_feature(name, threshold=.85, frame=native, box=native_map):
            cart = Box(cart.x * scale, cart.y * scale,
                       cart.width * scale, cart.height * scale,
                       confidence=cart.confidence, name=cart.name)
            if not _inside(cart, _MAP) or not .85 <= cart.confidence <= 1:
                raise RuntimeError('Tracking marker is outside the map or has low confidence')
            carts.append(cart)
    if not carts:
        return None
    # All matches are needed: find_one can hide two copies of the same icon.
    # Prefer the strongest geometry when several templates cover one location.
    positions = []
    for cart in sorted(carts, key=lambda box: box.confidence, reverse=True):
        if not any(hypot(cart.x + cart.width / 2 - seen.x - seen.width / 2,
                         cart.y + cart.height / 2 - seen.y - seen.height / 2) < 20
                   for seen in positions):
            positions.append(cart)
    if len(positions) != 1:
        raise RuntimeError('Multiple different tracking markers were found')
    return positions[0]


def select_tracked_scarletthorn(task) -> Point | None:
    """Verify marker identity before travel; return its pan-independent point."""
    cart = find_tracking_marker(task)
    if cart is None:
        return None
    frame = _reference_frame(task.frame)
    found = task.route_anchor(frame)
    if found is None:
        raise RuntimeError('Tracking marker has no verified route anchor')
    anchor, origin = found
    if anchor is None or not _inside(anchor, _MAP):
        raise RuntimeError('Tracking route anchor is outside the map')
    target = Point(cart.x + cart.width / 2 + origin[0] - anchor.x,
                   cart.y + cart.height / 2 + origin[1] - anchor.y)

    _click(task, cart)
    task.next_frame()
    frame = _reference_frame(task.frame)
    panel = task.ocr(frame=frame, box=_PANEL)
    if not any(_text(box) == _TITLE and _inside(box, Box(1280, 0, 640, 250)) for box in panel):
        raise RuntimeError('Tracking panel title is not 红针晶簇富集区域')
    travel = _unique_text(panel, '前往', Box(1280, 800, 640, 280))
    _click(task, travel)

    # Both saved preferences are supported: immediate travel, or one explicit
    # nearby-beacon confirmation. Never click a generic unrelated dialog.
    for attempt in range(8):
        task.next_frame()
        if confirm_tracking_dialog(task):
            continue
        if task.in_team_and_world():
            break
        if attempt < 7:
            task.sleep(.25)
    if task.wait_in_team_and_world(time_out=45) is not True:
        raise RuntimeError('Tracking travel did not return to the world')
    return target


class ScarletthornTask(BaseWWTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'Scarletthorn gathering (experimental)'
        self.description = 'Use a living melee character. Follow tracked Scarletthorn in the recorded coastal area, or gather the three western camp deposits. Stops when localization or loot cannot be confirmed.'
        self.supported_languages = ['zh_CN']
        self.default_config['Western camp route'] = False
        self.config_description['Western camp route'] = 'Only enable for the recorded western camp route; otherwise use the selected tracked area.'
        self._start_ready = False

    def prepare_input(self):
        if ensure_cloud_session_connected(self) is not True:
            raise RuntimeError('A connected cloud game session is required')
        if ensure_cloud_frames_advance(self) is not True:
            raise RuntimeError('The verified cloud WebRTC backend is required')
        if focus_cloud_game_video(self) is not True:
            raise RuntimeError('Cloud input focus could not be confirmed')

    def loot_texts(self):
        """Read only the visible loot receipts on the left side of the world."""
        return [box.name for box in self.ocr(box=self.box_of_screen(.02, .53, .35, .80))]

    def mining_attack(self, duration, after_sleep):
        """Hold at the current pointer; BaseWWTask.click shortens left presses."""
        interaction = self.executor.interaction
        try:
            interaction.mouse_down(key='left')
            self.sleep(duration)
        finally:
            interaction.mouse_up(key='left')
        self.sleep(after_sleep)

    def mine_visible_nodes(self, counter, expected):
        """Attack a visually confirmed deposit with bounded inputs and receipts."""
        from time import monotonic

        self.next_frame()
        ores = find_visible_ore(self.frame)
        if not ores:
            self.screenshot('scarletthorn-ore-not-visually-confirmed', frame=self.frame)
            raise RuntimeError('Scarletthorn ore must be visually confirmed before attacking')

        # A persistent receipt from the previous deposit cannot open a window.
        for attempt in range(9):
            texts = self.loot_texts()
            if not any('红针晶簇' in ''.join(text.split()) for text in texts):
                counter.start_window(texts)
                break
            if attempt == 8:
                self.screenshot('scarletthorn-old-receipts-not-clear', frame=self.frame)
                raise RuntimeError('Old Scarletthorn receipts did not clear')
            self.sleep(.5)
            self.next_frame()

        starting_total = counter.total
        active_window = True

        def finish_window():
            nonlocal active_window
            increment = counter.finish_window()
            active_window = False
            self.log_info(f'Scarletthorn receipt window +{increment}; '
                          f'attempt {counter.total - starting_total}/{expected}')

        def enough(peak):
            return counter.total - starting_total + peak >= expected

        def wait_for_clear():
            # Observe late receipts from this same attack batch while idle.
            # One empty OCR frame is insufficient to distinguish toast batches.
            clear_frames = 0
            deadline = monotonic() + 8
            for _ in range(16):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                self.sleep(min(.5, remaining))
                self.next_frame()
                texts = self.loot_texts()
                if enough(counter.observe(texts)):
                    return texts
                if any('红针晶簇' in ''.join(text.split()) for text in texts):
                    clear_frames = 0
                else:
                    clear_frames += 1
                    if clear_frames >= 2:
                        return texts
            raise RuntimeError('Scarletthorn receipts did not clear within eight seconds')

        try:
            height, width = self.frame.shape[:2]
            ore = min(ores, key=lambda box: hypot(box.x + box.width / 2 - width / 2,
                                                 box.y + box.height / 2 - height / 2))
            x = ore.x + ore.width / 2
            direction = 'a' if x < .43 * width else 'd' if x > .57 * width else 'w'
            self.prepare_input()
            if not self.in_team_and_world():
                raise RuntimeError('World HUD disappeared before mining')
            self.send_key(direction, down_time=.08, after_sleep=.3)

            groups = [(.08, 3)] * 4 + [(1.4, 1)] * 2
            for index, (duration, count) in enumerate(groups):
                self.prepare_input()
                if not self.in_team_and_world():
                    raise RuntimeError('World HUD disappeared during mining')
                for _ in range(count):
                    self.mining_attack(duration, after_sleep=.35 if duration == .08 else .5)
                self.next_frame()
                peak = counter.observe(self.loot_texts())
                if not peak:
                    continue
                if enough(peak):
                    finish_window()
                    return counter.total - starting_total
                clear_texts = wait_for_clear()
                finish_window()
                if counter.total - starting_total >= expected:
                    return counter.total - starting_total
                if index + 1 < len(groups):
                    if not find_visible_ore(self.frame):
                        raise RuntimeError('Remaining Scarletthorn ore must be visually confirmed before attacking')
                    counter.start_window(clear_texts)
                    active_window = True
            quantity = counter.total - starting_total
            if quantity < expected:
                raise RuntimeError(f'Scarletthorn receipt count {quantity} is below expected {expected}')
            return quantity
        finally:
            if active_window:
                finish_window()
            self.screenshot('scarletthorn-mining-receipts', frame=self.frame)

    @staticmethod
    def heading(frame):
        frame = _reference_frame(frame)
        hsv = cv2.cvtColor(frame[88:164, 95:171], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (20, 90, 160), (38, 255, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        angles = []
        for contour in contours:
            _, _, w, h = cv2.boundingRect(contour)
            if not (25 <= w <= 65 and 25 <= h <= 65 and 250 <= cv2.contourArea(contour) <= 1600):
                continue
            depth, tail, tip = arrow_geometry(contour)
            if 4 <= depth <= 20 and hypot(tip[0] - tail[0], tip[1] - tail[1]) >= 16:
                angles.append(degrees(atan2(tip[1] - tail[1], tip[0] - tail[0])) % 360)
        if len(angles) != 1:
            raise RuntimeError(f'Expected one minimap heading arrow, found {len(angles)}')
        return angles[0]

    def route_anchor(self, frame):
        reference = _reference_frame(frame)
        coast = self.find_one('scarletthorn_map_coast_anchor', threshold=.85, frame=reference,
                              box=Box(96, 108, 1728, 918))
        if coast is not None and coast.confidence >= .85:
            return coast, (720, 810)
        road = find_route_anchor(self, frame)
        return (road, (805, 640)) if road is not None else None

    def map_position(self, frame):
        found = self.route_anchor(frame)
        if found is None:
            raise RuntimeError('Route terrain anchor was not found')
        anchor, reference_origin = found
        frame = _reference_frame(frame)
        hsv = cv2.cvtColor(frame[108:1026, 96:1824], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (22, 100, 170), (34, 255, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        players = []
        for contour in contours:
            _, _, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if not (25 <= w <= 75 and 25 <= h <= 75 and 200 <= area <= 1800):
                continue
            hull = cv2.convexHull(contour)
            # A beacon outline can clip a few yellow pixels from the arrow's
            # tail. Keep the notch and 3/4-corner checks to distinguish labels.
            if not 0.55 <= area / cv2.contourArea(hull) <= 0.88:
                continue
            polygon = cv2.approxPolyDP(hull, .06 * cv2.arcLength(hull, True), True)
            if len(polygon) not in (3, 4) or arrow_geometry(contour)[0] < 4:
                continue
            (x, y), _ = cv2.minEnclosingCircle(contour)
            players.append(Point(x + 96 - anchor.x + reference_origin[0],
                                 y + 108 - anchor.y + reference_origin[1]))
        if len(players) != 1:
            raise RuntimeError(f'Expected one route-map player, found {len(players)}')
        return players[0]

    def read_position(self):
        assert self.in_team_and_world(), 'Route position must start from the world'
        self.prepare_input()
        self.send_key('m', down_time=.2, after_sleep=.7)
        verified_map, primary_error = False, None
        try:
            last_error = None
            for attempt in range(5):
                self.next_frame()
                if self.route_anchor(self.frame) is not None:
                    verified_map = True
                    try:
                        height, width = self.frame.shape[:2]
                        self.executor.interaction.move(width / 2, height / 2)
                        self._camera_cursor_x = width / 2
                        return self.map_position(self.frame)
                    except RuntimeError as error:
                        last_error = error
                else:
                    last_error = RuntimeError('The route map did not open')
                    # A world-only subtitle/startup interval may reject the first M.
                    if attempt == 2 and self.in_team_and_world():
                        self.prepare_input()
                        self.send_key('m', down_time=.2, after_sleep=.7)
                if attempt < 4:
                    self.sleep(.15)
            self.screenshot('scarletthorn-route-position-failed', frame=self.frame)
            raise last_error
        except BaseException as error:
            primary_error = error
            raise
        finally:
            if verified_map:
                try:
                    self.prepare_input()
                    self.send_key('m', down_time=.2, after_sleep=.7)
                    self.wait_in_team_and_world(time_out=5)
                except Exception as error:
                    if primary_error is None:
                        raise
                    self.log_warning(f'Map recovery also failed: {error}')

    def reset_to_start(self):
        self._start_ready = False
        self.executor.feature_set.process_data()
        capture = self.executor.interaction.capture
        async def minimize():
            session = await capture.browser.new_cdp_session(capture.page)
            info = await session.send('Browser.getWindowForTarget')
            await session.send('Browser.setWindowBounds', {
                'windowId': info['windowId'], 'bounds': {'windowState': 'minimized'}})
            await session.detach()
        capture.run_in_loop(minimize())
        self.prepare_input()
        if not self.in_team_and_world():
            for _ in range(2):
                if not confirm_tracking_dialog(self):
                    break
                self.next_frame()
        if self.in_team_and_world():
            self.send_key('m', down_time=.2, after_sleep=.8)
        elif self.route_anchor(self.frame) is None:
            self.wait_in_team_and_world(time_out=45)
            self.prepare_input()
            self.send_key('m', down_time=.2, after_sleep=.8)
        if not self.config.get('Western camp route', False):
            self.restore_nearby_tracking()
        self._tracked_target = self.choose_destination()
        if self._tracked_target is None:
            position = self.read_position()
            if hypot(position.x - 960, position.y - 540) > 6:
                raise RuntimeError('Teleport did not return to the western camp beacon')
        else:
            position = self.read_position()
            if hypot(position.x - self._tracked_target.x, position.y - self._tracked_target.y) > 150:
                raise RuntimeError('Tracked area is too far from its arrival beacon for this coastal route')
        self._start_ready = True

    def restore_nearby_tracking(self):
        """Reset a partially completed coastal visit before its marker is read."""
        try:
            current = self.map_position(self.frame)
        except RuntimeError:
            return False
        if hypot(current.x - 1208, current.y - 966) > 45:
            return False
        self.select_start_beacon(reference=Point(1128, 975),
                                 required_names=('小型信标', '荒石高地'))
        self.prepare_input()
        self.send_key('m', down_time=.2, after_sleep=.8)
        return True

    def choose_destination(self):
        if self.config.get('Western camp route', False):
            self.select_start_beacon()
            return None
        target = select_tracked_scarletthorn(self)
        if target is None:
            raise RuntimeError('Scarletthorn tracking marker is not visible; select its resource area again')
        return target

    def select_start_beacon(self, reference=Point(960, 540),
                            required_names=('小型信标', '荒石高地', '远望营地')):
        found = self.route_anchor(self.frame)
        if found is None:
            raise RuntimeError('Open the map near 远望营地 at the calibrated map zoom')
        anchor, origin = found
        x, y = anchor.x + reference.x - origin[0], anchor.y + reference.y - origin[1]
        if not (96 < x < 1824 and 108 < y < 1026):
            raise RuntimeError('The western camp beacon is outside the visible map')
        self.prepare_input()
        self.click_relative(x / 1920, y / 1080, after_sleep=.8)
        texts = ''.join(box.name for box in self.ocr(box=self.box_of_screen(.67, .02, .99, .19)))
        if not all(name in texts for name in required_names):
            raise RuntimeError('Selected beacon identity is not ' + ' '.join(required_names))
        self.prepare_input()
        self.wait_click_travel()
        self.wait_in_team_and_world(time_out=45)

    def verify_start_state(self):
        assert self.in_team_and_world(), 'World HUD is missing'
        assert self._start_ready, 'The starting beacon has not been verified'
        return True

    def walk_to_reference(self, target, tolerance=3):
        guard = ProgressGuard(target, tolerance=tolerance)
        for index in range(41):
            current = self.read_position()
            self.log_info(f'Scarletthorn route {index}: {current} -> {target}')
            if guard.observe(current):
                return current
            if index == 40:
                raise RuntimeError('Route movement limit reached')
            self.prepare_input()
            # The arrow follows the character, not the camera. A short forward
            # pulse exposes the camera-relative W direction without middle-click
            # target locking. Resample it before every movement pulse.
            self.send_key('w', down_time=.08, after_sleep=.35)
            heading = self.heading(self.frame)
            desired = degrees(atan2(target.y - current.y, target.x - current.x)) % 360
            difference = (desired - heading + 180) % 360 - 180
            direction = ('w' if -45 <= difference <= 45 else 'd' if 45 < difference <= 135
                         else 'a' if -135 <= difference < -45 else 's')
            self.prepare_input()
            distance = hypot(target.x - current.x, target.y - current.y)
            self.send_key(direction, down_time=min(.8, max(.12, distance / 12)), after_sleep=.2)

    def verify_stationary_after_flight(self):
        """Reject a restored tool icon while flight still carries us forward."""
        first = self.read_position()
        self.sleep(1)
        second = self.read_position()
        drift = hypot(second.x - first.x, second.y - first.y)
        if drift > 2:
            self.screenshot('scarletthorn-flight-still-moving', frame=self.frame)
            raise RuntimeError(f'Flight has not stopped: position drifted {drift:.1f} map pixels')
        return second

    def align_flight_heading(self, target):
        """Turn with bounded mouse deltas; middle-click can lock enemies."""
        current = self.read_position()  # Also centers the cursor while the map is open.
        self.prepare_input()
        for _ in range(16):
            self.send_key('w', down_time=.08, after_sleep=.35)
            desired = degrees(atan2(target.y - current.y, target.x - current.x)) % 360
            difference = (desired - self.heading(self.frame) + 180) % 360 - 180
            if abs(difference) <= 15:
                return self.read_position()
            height, width = self.frame.shape[:2]
            delta = max(-100, min(100, difference / .15))
            x = self._camera_cursor_x + delta
            if not .08 * width < x < .92 * width:
                current = self.read_position()
                self.prepare_input()
                continue
            self.executor.interaction.move(x, height / 2)
            self._camera_cursor_x = x
            self.sleep(.25)
        raise RuntimeError('The flight camera did not align with the deposit')

    def flight_hop(self, duration):
        """Exit a short flight and require restored controls without horizontal drift."""
        if not isinstance(duration, (int, float)) or not isfinite(duration) or not 0 < duration <= 2:
            raise ValueError('Flight pulse must be greater than zero and at most two seconds')
        if not self.find_one('scarletthorn_flight_equipped', threshold=.85):
            raise RuntimeError('The flight tool must be equipped before takeoff')
        self.prepare_input()
        self.send_key('t', down_time=.12, after_sleep=.1)
        self._flight_in_progress = True
        self.wait_feature('scarletthorn_in_flight', threshold=.85, time_out=3,
                          raise_if_not_found=True)
        self.screenshot('scarletthorn-takeoff', frame=self.frame)
        self.sleep(duration)
        self.prepare_input()
        self.send_key('space', down_time=.12, after_sleep=.3)
        self.next_frame()
        self.screenshot('scarletthorn-flight-exit', frame=self.frame)
        self.wait_until(lambda: not self.find_one('scarletthorn_in_flight', threshold=.85),
                        time_out=2, raise_if_not_found=True)
        self.prepare_input()
        self.mining_attack(.05, after_sleep=1.2)
        try:
            self.wait_until(lambda: self.find_one('scarletthorn_flight_equipped', threshold=.85),
                            time_out=10, raise_if_not_found=True)
            settled = self.verify_stationary_after_flight()
            self._flight_in_progress = False
            return settled
        except Exception:
            self.screenshot('scarletthorn-landing-unconfirmed', frame=self.frame)
            raise

    def fly_to_reference(self, target, tolerance=3):
        """Use bounded short flights with an exit and settling check after each."""
        previous_distance = None
        for index in range(4):
            current = self.read_position()
            distance = hypot(target.x - current.x, target.y - current.y)
            self.log_info(f'Scarletthorn flight {index}: {current} -> {target}, distance={distance:.1f}')
            if distance <= tolerance:
                return current
            if previous_distance is not None and distance >= previous_distance - 2:
                raise RuntimeError('Flight made no measurable progress toward the deposit')
            if distance <= 25:
                return self.walk_to_reference(target, tolerance=tolerance)
            if index == 3 or distance > 150:
                raise RuntimeError('Tracked deposit is outside the bounded flight route')
            current = self.align_flight_heading(target)
            distance = hypot(target.x - current.x, target.y - current.y)
            if distance <= 25:
                return self.walk_to_reference(target, tolerance=tolerance)
            previous_distance = distance
            self.flight_hop(min(1.8, max(.2, (distance - 8) / 40)))

    def run(self):
        failed = True
        try:
            if not self._start_ready:
                self.artifact_directory = Path('logs/gathering') / uuid4().hex
                self.artifact_directory.mkdir(parents=True)
                self.reset_to_start()
                self.verify_start_state()
            counter = ScarletthornReceipts()
            self.info_set('Confirmed Scarletthorn', 0)
            target = self._tracked_target or Point(886, 713)
            known_enrichment = self._tracked_target and hypot(target.x - 1208, target.y - 966) <= 12
            if known_enrichment:
                target = Point(1224, 950)
                current = self.fly_to_reference(target, tolerance=3)
            else:
                current = self.walk_to_reference(target, tolerance=6 if self._tracked_target else 3)
            self.next_frame()
            folder = Path(self.artifact_directory)
            cv2.imwrite(str(folder / 'arrival-world.png'), self.frame)
            (folder / 'arrival.json').write_text(json.dumps(
                {'position': [current.x, current.y], 'target': [target.x, target.y]}), encoding='utf-8')
            expected = 1 if self._tracked_target else 2
            if known_enrichment:
                expected = 3
            self.mine_visible_nodes(counter, expected=expected)
            self.info_set('Confirmed Scarletthorn', counter.total)
            if self._tracked_target is None:
                self.walk_to_reference(Point(896, 714), tolerance=3)
                self.mine_visible_nodes(counter, expected=1)
                self.info_set('Confirmed Scarletthorn', counter.total)
                if counter.total < 3:
                    raise RuntimeError('Three Scarletthorn receipts were not confirmed')
            (folder / 'result.json').write_text(json.dumps(
                {'confirmed_scarletthorn': counter.total,
                 'mode': 'tracked-area-batch' if self._tracked_target else 'western-camp-three'}), encoding='utf-8')
            failed = False
        finally:
            self._start_ready = False
            # The short pulses already release; also clean up an interrupted attempt.
            for key in ('w', 'a', 's', 'd', 't', 'space'):
                try:
                    self.executor.interaction.send_key_up(key)
                except Exception as error:
                    self.log_warning(f'Could not release {key}: {error}')
            for button in ('left', 'middle', 'right'):
                try:
                    self.executor.interaction.mouse_up(key=button)
                except Exception as error:
                    self.log_warning(f'Could not release {button}: {error}')
            if failed:
                try:
                    if self.in_team_and_world():
                        self.prepare_input()
                        self.send_key('m', down_time=.2, after_sleep=.5)
                    if getattr(self, '_flight_in_progress', False) and self.route_anchor(self.frame) is not None:
                        self.select_start_beacon(reference=Point(1128, 975),
                                                 required_names=('小型信标', '荒石高地'))
                        self._flight_in_progress = False
                        self.prepare_input()
                        self.send_key('m', down_time=.2, after_sleep=.5)
                except Exception as error:
                    self.log_warning(f'Could not park the stopped attempt on its map: {error}')


class Task(ScarletthornTask):
    """MCP file entry point; the GUI uses the stable ScarletthornTask name."""
