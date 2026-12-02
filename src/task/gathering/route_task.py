"""Bounded visual Scarletthorn gathering on the recorded coast map."""

import json
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from uuid import uuid4

import cv2
from ok import Box, TaskDisabledException

from src.task.BaseWWTask import BaseWWTask
from src.task.gathering.browser_focus import focus_cloud_game_video
from src.task.gathering.cloud_session import ensure_cloud_session_connected
from src.task.gathering.combat_guard import defend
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
_BAG_HEADER = Box(35, 25, 410, 90)
_BAG_GRID = Box(160, 130, 1050, 775)
_BAG_SIDEBAR = Box(15, 125, 110, 820)
_BAG_SCROLL_TOP, _BAG_SCROLL_BOTTOM = 138, 905


def ore_is_near(frame, ore):
    """Use bright-facet size calibrated against the recorded successful mine views.

    The detector does not return the full mineral base. Its bottom coordinate
    cannot establish range when the camera tilts or the character occludes it.
    This gate allows bounded attacks; only exact loot receipts establish success.
    """
    height, width = frame.shape[:2]
    return ore.width >= width * 50 / 1280 and ore.height >= height * 80 / 720


def inventory_scroll_thumb(frame):
    """Locate the bright scrollbar handle, without assuming its current position."""
    reference = _reference_frame(frame)
    x, y = 1226, _BAG_SCROLL_TOP
    strip = reference[y:_BAG_SCROLL_BOTTOM, x:1240]
    mask = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV), (0, 0, 145), (180, 85, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        left, top, width, height = cv2.boundingRect(contour)
        # The handle is contained in the central track (x=1228..1238).
        # Adjacent background glare enters from the wider strip's edges.
        if (2 <= left and left + width <= 12
                and 2 <= width <= 12 and 10 <= height <= 760 and height > 3 * width
                and cv2.contourArea(contour) / (width * height) >= .6):
            candidates.append(Box(x + left, y + top, width, height))
    if len(candidates) > 1:
        raise RuntimeError('素材列表滚动条识别不唯一，已停止。')
    return candidates[0] if candidates else None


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
        raise RuntimeError('追踪按钮超出画面范围，已停止操作。')
    task.prepare_input()
    task.click_relative((box.x + box.width / 2) / 1920,
                        (box.y + box.height / 2) / 1080, after_sleep=.7)


def _unique_text(boxes, text, bounds):
    matches = [box for box in boxes if _text(box) == text and _inside(box, bounds)]
    if len(matches) != 1:
        raise RuntimeError(f'未能唯一识别追踪界面的“{text}”按钮，已停止操作。')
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
                 'scarletthorn_map_tracking_core', 'scarletthorn_map_tracking_selected_1080'):
        for cart in task.find_feature(name, threshold=.85, frame=native, box=native_map):
            cart = Box(cart.x * scale, cart.y * scale,
                       cart.width * scale, cart.height * scale,
                       confidence=cart.confidence, name=cart.name)
            if not _inside(cart, _MAP) or not .85 <= cart.confidence <= 1:
                raise RuntimeError('富集区标记超出地图范围或识别不可靠，已停止。')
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
        raise RuntimeError('地图上识别到多个不同的富集区标记，无法确定目标，已停止。')
    return positions[0]


def select_tracked_scarletthorn(task) -> Point | None:
    """Verify marker identity before travel; return its pan-independent point."""
    cart = find_tracking_marker(task)
    if cart is None:
        return None
    frame = _reference_frame(task.frame)
    found = task.route_anchor(frame)
    if found is None:
        raise RuntimeError('未能识别追踪区域的地图参照，无法可靠定位，已停止。')
    anchor, origin = found
    if anchor is None or not _inside(anchor, _MAP):
        raise RuntimeError('地图参照超出可用范围，无法可靠定位，已停止。')
    target = Point(cart.x + cart.width / 2 + origin[0] - anchor.x,
                   cart.y + cart.height / 2 + origin[1] - anchor.y)

    _click(task, cart)
    task.next_frame()
    frame = _reference_frame(task.frame)
    panel = task.ocr(frame=frame, box=_PANEL)
    if not any(_text(box) == _TITLE and _inside(box, Box(1280, 0, 640, 250)) for box in panel):
        raise RuntimeError('目标详情未确认为“红针晶簇富集区域”，已停止前往。')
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
        raise RuntimeError('传送后未能确认返回大世界，已停止。')
    return target


class ScarletthornTask(BaseWWTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = 'Scarletthorn gathering (experimental)'
        self.description = '自动从背包选择红针晶簇并开启富集区追踪。仅支持简体中文游戏界面及已记录的荒石高地沿海范围。请使用存活的近战角色；无法确认位置、矿点或掉落时会停止。'
        self.supported_languages = ['zh_CN']
        self.default_config['Western camp route'] = False
        self.default_config['采矿角色'] = 1
        self.config_description['采矿角色'] = '采矿前切换到此队伍位置（1、2或3），请设置为存活的近战角色；遇敌战斗后也会恢复该位置。'
        self.config_description['Western camp route'] = '开启后使用远望营地西侧固定路线；关闭时自动从背包选择红针晶簇并开启富集区追踪。'
        self._start_ready = False

    def prepare_input(self):
        checks = (
            (ensure_cloud_session_connected, '云游戏连接已断开或尚未进入游戏，采集已停止。'),
            (ensure_cloud_frames_advance, '云游戏实时画面未正常更新，采集已停止。'),
            (focus_cloud_game_video, '无法确认云游戏输入焦点，采集已停止。'),
        )
        for check, message in checks:
            try:
                verified = check(self)
            except RuntimeError as error:
                self.log_warning(f'{message} {error}')
                raise RuntimeError(message) from error
            if verified is not True:
                raise RuntimeError(message)

    def loot_texts(self):
        """Read only the visible loot receipts on the left side of the world."""
        return [box.name for box in self.ocr(box=self.box_of_screen(.02, .53, .35, .80))]

    def defend_if_needed(self):
        return defend(self)

    def inventory_header(self):
        frame = _reference_frame(self.frame)
        text = ''.join(_text(box) for box in self.ocr(frame=frame, box=_BAG_HEADER))
        return next((name for name in ('素材', '武器', '声骸', '道具', '特殊', '任务')
                     if text.startswith(name)), None)

    def close_inventory_if_open(self):
        """Make retrying a stopped inventory search safe without manual recovery."""
        if self.inventory_header() is None:
            return False
        self.prepare_input()
        self.send_key(self.key_config.get('Bag Key', 'b'), down_time=.2, after_sleep=.7)
        self.wait_in_team_and_world(time_out=5)
        return True

    def inventory_features(self, names, bounds, gray=False):
        native = self.frame
        scale = 1920 / native.shape[1]
        region = Box(bounds.x / scale, bounds.y / scale,
                     bounds.width / scale, bounds.height / scale)
        matches = []
        for name in names:
            for box in self.find_feature(name, frame=native, box=region,
                                         threshold=.85, use_gray_scale=gray):
                reference = Box(box.x * scale, box.y * scale,
                                box.width * scale, box.height * scale,
                                confidence=box.confidence)
                if _inside(reference, bounds):
                    matches.append(reference)
        return sorted(matches, key=lambda box: (box.y, box.x, -box.confidence))

    def drag_inventory_thumb(self, thumb, target_center_y):
        if self.inventory_header() != '素材':
            raise RuntimeError('背包没有停在素材分类，已停止滚动。')
        self.prepare_input()
        scale = self.frame.shape[1] / 1920
        x, y = thumb.x + thumb.width / 2, thumb.y + thumb.height / 2
        interaction = self.executor.interaction
        try:
            interaction.mouse_down(x * scale, y * scale)
            interaction.move(x * scale, target_center_y * scale)
            self.sleep(.2)
        finally:
            interaction.mouse_up()
        self.sleep(.45)
        self.next_frame()

    def open_scarletthorn_tracking_from_bag(self):
        """Find the material visually, verify its name, and open its resource area."""
        self.info_set('当前步骤', '自动打开背包并选择红针晶簇')
        self.prepare_input()
        for _ in range(3):
            if self.inventory_header() is not None or self.route_anchor(self.frame) is None:
                break
            # M may first dismiss a selected marker or return to the underlying
            # bag. Reobserve that state before trying to open a new inventory.
            self.prepare_input()
            self.send_key('m', down_time=.2, after_sleep=.7)
            self.next_frame()
        if self.inventory_header() is None:
            self.wait_in_team_and_world(time_out=5)
            self.send_key(self.key_config.get('Bag Key', 'b'), down_time=.2, after_sleep=.8)
            if not self.wait_until(lambda: self.inventory_header() is not None,
                                   time_out=5, raise_if_not_found=False):
                raise RuntimeError('未能打开背包，请确认已进入云游戏大世界且背包快捷键正确。')
        if self.inventory_header() != '素材':
            tabs = self.inventory_features(
                ('scarletthorn_materials_tab', 'scarletthorn_materials_tab_unselected'),
                _BAG_SIDEBAR, gray=True)
            if not tabs:
                raise RuntimeError('未在背包侧栏找到素材分类，已停止。')
            _click(self, max(tabs, key=lambda box: box.confidence))
            if not self.wait_until(lambda: self.inventory_header() == '素材',
                                   time_out=5, raise_if_not_found=False):
                raise RuntimeError('点击后未进入背包素材分类，已停止。')

        # Scan the current page first. If absent, start at the observed top and
        # move by less than a viewport each time, allowing different inventories.
        items = self.inventory_features(('scarletthorn_bag_item',), _BAG_GRID)
        if not items:
            thumb = inventory_scroll_thumb(self.frame)
            if thumb and thumb.y > _BAG_SCROLL_TOP + 5:
                self.drag_inventory_thumb(thumb, _BAG_SCROLL_TOP + thumb.height / 2)
                reset_thumb = inventory_scroll_thumb(self.frame)
                if reset_thumb is None or reset_thumb.y > _BAG_SCROLL_TOP + 8:
                    raise RuntimeError('素材列表未能回到开头，已停止，避免漏查物品。')
        for page in range(64):
            self.info_set('当前步骤', f'在背包素材中寻找红针晶簇（第 {page + 1} 页）')
            if self.inventory_header() != '素材':
                raise RuntimeError('查找材料时背包分类发生变化，已停止。')
            items = self.inventory_features(('scarletthorn_bag_item',), _BAG_GRID)
            if items:
                _click(self, items[0])
                for _ in range(2):
                    self.next_frame()
                    names = self.ocr(frame=_reference_frame(self.frame), box=Box(1300, 105, 570, 115))
                    if not any(_text(box) == '红针晶簇' for box in names):
                        raise RuntimeError('所选物品名称未确认为红针晶簇，已停止，未执行使用操作。')
                    self.sleep(.2)
                panel = self.ocr(frame=_reference_frame(self.frame), box=_PANEL)
                source = _unique_text(panel, '富集区采集获得', Box(1280, 500, 640, 400))
                self.info_set('当前步骤', '自动开启红针晶簇富集区追踪')
                _click(self, source)
                if not self.wait_until(lambda: any(_text(box) == _TITLE for box in
                        self.ocr(frame=_reference_frame(self.frame), box=Box(1280, 0, 640, 250))),
                        time_out=6, raise_if_not_found=False):
                    raise RuntimeError('点击富集区来源后未打开红针晶簇追踪地图，已停止。')
                return
            thumb = inventory_scroll_thumb(self.frame)
            if thumb is None or thumb.y + thumb.height >= _BAG_SCROLL_BOTTOM - 5:
                break
            target = min(_BAG_SCROLL_BOTTOM - thumb.height / 2,
                         thumb.y + thumb.height / 2 + max(6, thumb.height * .7))
            old_top = thumb.y
            def progressed():
                moved = inventory_scroll_thumb(self.frame)
                return moved is not None and moved.y > old_top + 2
            scrolled = False
            for _ in range(2):
                self.drag_inventory_thumb(thumb, target)
                if self.wait_until(progressed, time_out=2, raise_if_not_found=False):
                    scrolled = True
                    break
                if self.inventory_header() != '素材':
                    break
            if not scrolled:
                raise RuntimeError('素材列表未能向下滚动，已停止，未盲点其他物品。')
        raise RuntimeError('已检查背包素材列表，未找到红针晶簇；当前无法从背包开启该材料追踪。')

    def mining_attack(self, duration, after_sleep):
        """Hold at the current pointer; BaseWWTask.click shortens left presses."""
        interaction = self.executor.interaction
        try:
            interaction.mouse_down(key='left')
            self.sleep(duration)
        finally:
            interaction.mouse_up(key='left')
        self.sleep(after_sleep)

    def select_mining_character(self):
        slot = self.config.get('采矿角色', 1)
        if type(slot) is not int or slot not in (1, 2, 3):
            raise RuntimeError('采矿角色必须设置为队伍位置1、2或3。')
        self.prepare_input()
        self.send_key(str(slot), down_time=.12, after_sleep=.5)
        if not self.wait_until(lambda: self.in_team()[0] and self.in_team()[1] == slot - 1,
                               time_out=3, raise_if_not_found=False):
            raise RuntimeError('无法切换到所设采矿角色，请确认该角色存活，已停止采集。')

    def turn_camera(self, delta):
        """Send a public video mouse event without exhausting absolute cursor space."""
        if not isfinite(delta) or not 0 < abs(delta) <= 100:
            raise ValueError('扫视鼠标步长必须在1到100之间。')
        delta = round(delta)  # MouseEvent movementX uses integer WebIDL long units.
        if delta == 0:
            raise ValueError('扫视鼠标步长取整后必须至少为1。')
        self.prepare_input()
        capture = self.executor.interaction.capture

        async def turn():
            try:
                visible = []
                for video in await capture.page.query_selector_all('video'):
                    if await video.is_visible():
                        visible.append(video)
                if len(visible) != 1:
                    return False
                return await visible[0].evaluate('''(video, dx) => {
                    const bounds = video.getBoundingClientRect();
                    const event = new MouseEvent('mousemove', {
                        bubbles: true, movementX: dx, movementY: 0,
                        clientX: bounds.x + bounds.width / 2,
                        clientY: bounds.y + bounds.height / 2
                    });
                    video.dispatchEvent(event);
                    return event.movementX === dx;
                }''', float(delta))
            except Exception:
                return False

        operation = turn()
        try:
            if capture.run_in_loop(operation) is not True:
                raise RuntimeError('无法向云游戏发送扫视输入，已停止。')
        finally:
            operation.close()
        self.sleep(.3)
        self.next_frame()

    def coarse_local_step(self, target, position, duration):
        """Use the last map direction and current minimap facing for one short step."""
        if not 0 < duration <= .6:
            raise ValueError('矿区粗接近单步不能超过0.6秒。')
        self.prepare_input()
        self.send_key('w', down_time=.08, after_sleep=.3)
        desired = degrees(atan2(target.y - position.y, target.x - position.x)) % 360
        difference = (desired - self.heading(self.frame) + 180) % 360 - 180
        direction = ('w' if -45 <= difference <= 45 else 'd' if 45 < difference <= 135
                     else 'a' if -135 <= difference < -45 else 's')
        self.prepare_input()
        self.send_key(direction, down_time=duration, after_sleep=.4)
        return duration + .08

    def find_and_approach_ore(self, target=None, position=None):
        """Search locally and approach visible crystals; never reopen the map here."""
        from time import monotonic

        self.info_set('当前步骤', '已接近矿区，扫视并识别附近红针晶簇')
        deadline = monotonic() + 65
        search_turns, turns, approach_steps, walked = 0, 0, 0, 0.0
        if target is not None and position is not None and hypot(target.x - position.x, target.y - position.y) > 6:
            if self.defend_if_needed():
                position = self.read_position()
                if hypot(target.x - position.x, target.y - position.y) > 35:
                    raise RuntimeError('战斗后已离开当前矿区，已停止粗接近。')
            walked += self.coarse_local_step(target, position, .6)
        trace = []
        folder = getattr(self, 'artifact_directory', None)
        for index in range(60):
            fought = self.defend_if_needed()
            if fought and target is not None:
                position = self.read_position()
                if hypot(position.x - target.x, position.y - target.y) > 35:
                    raise RuntimeError('战斗后已离开当前矿区，已停止，避免继续向错误方向搜索。')
            self.next_frame()  # Combat can change both the camera and position.
            if monotonic() >= deadline:
                break
            height, width = self.frame.shape[:2]
            ores = find_visible_ore(self.frame)
            trace.append({'step': index, 'boxes': [[float(box.x), float(box.y),
                float(box.width), float(box.height)] for box in ores],
                'turns': turns, 'walked': walked, 'approach_steps': approach_steps})
            self.info_set('视觉搜索', f'第{index + 1}步，矿簇候选{len(ores)}个，已移动{walked:.2f}秒')
            if folder:
                trace_folder = Path(folder)
                (trace_folder / 'visual-search.json').write_text(
                    json.dumps(trace, ensure_ascii=False), encoding='utf-8')
                if index % 5 == 0:
                    cv2.imwrite(str(trace_folder / f'visual-{index:02d}.png'), self.frame)
            if not ores:
                if turns >= 40:
                    break
                self.turn_camera(100)
                turns += 1
                search_turns += 1
                # A small lateral circuit reveals deposits hidden behind a rock.
                # Its budget belongs to this whole search, never to each loop.
                if search_turns % 10 == 0:
                    if target is not None and position is not None and walked + .48 <= 2:
                        walked += self.coarse_local_step(target, position, .4)
                    elif walked < .8:
                        self.prepare_input()
                        self.send_key('a', down_time=.2, after_sleep=.3)
                        walked += .2
                continue
            ore = min(ores, key=lambda box: abs(box.x + box.width / 2 - width / 2))
            offset = (ore.x + ore.width / 2) / width - .5
            if abs(offset) > .07:
                if approach_steps >= 20 or turns >= 40:
                    break
                self.turn_camera(max(-100, min(100, offset * 400)))
                turns += 1
                approach_steps += 1
                continue
            # Do not walk or attack using a frame still arriving from before a turn.
            self.sleep(.2)
            self.next_frame()
            fresh = find_visible_ore(self.frame)
            stable = [box for box in fresh
                      if abs(box.x + box.width / 2 - ore.x - ore.width / 2) < width * .06
                      and .6 * ore.height <= box.height <= 1.6 * ore.height]
            if not stable:
                continue
            ore = min(stable, key=lambda box: abs(box.x + box.width / 2 - width / 2))
            if abs((ore.x + ore.width / 2) / width - .5) > .07:
                continue
            if ore_is_near(self.frame, ore):
                self.info_set('当前步骤', '已在近距离确认矿簇，准备采矿')
                return ore
            if walked + .25 > 2 or approach_steps >= 20:
                break
            self.prepare_input()
            self.send_key('w', down_time=.25, after_sleep=.35)
            walked += .25
            approach_steps += 1
        self.screenshot('scarletthorn-local-search-stopped', frame=self.frame)
        raise RuntimeError('附近扫视或接近矿簇已达到上限，未能确认可采集位置，已停止。')

    def mine_visible_nodes(self, counter, expected):
        """Attack a visually confirmed deposit with bounded inputs and receipts."""
        from time import monotonic

        if self.defend_if_needed():
            self.reacquire_after_combat()
        self.next_frame()
        ores = find_visible_ore(self.frame)
        if not ores:
            self.screenshot('scarletthorn-ore-not-visually-confirmed', frame=self.frame)
            raise RuntimeError('当前画面中未能确认红针晶簇矿点，已停止攻击。')

        # A persistent receipt from the previous deposit cannot open a window.
        for attempt in range(9):
            texts = self.loot_texts()
            if not any('红针晶簇' in ''.join(text.split()) for text in texts):
                counter.start_window(texts)
                break
            if attempt == 8:
                self.screenshot('scarletthorn-old-receipts-not-clear', frame=self.frame)
                raise RuntimeError('上一批红针晶簇的掉落提示尚未消失，已停止。')
            self.sleep(.5)
            self.next_frame()

        starting_total = counter.total
        active_window = True
        need_reacquire = False

        def finish_window():
            nonlocal active_window
            increment = counter.finish_window()
            active_window = False
            self.log_info(f'Scarletthorn receipt window +{increment}; '
                          f'attempt {counter.total - starting_total}/{expected}')

        def enough(peak):
            return counter.total - starting_total + peak >= expected

        def wait_for_clear():
            nonlocal need_reacquire
            # Observe late receipts from this same attack batch while idle.
            # One empty OCR frame is insufficient to distinguish toast batches.
            clear_frames = 0
            deadline = monotonic() + 8
            for _ in range(16):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                if self.defend_if_needed():
                    need_reacquire = True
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
            raise RuntimeError('等待8秒后，红针晶簇的掉落提示尚未消失，已停止。')

        try:
            height, width = self.frame.shape[:2]
            ore = min(ores, key=lambda box: hypot(box.x + box.width / 2 - width / 2,
                                                 box.y + box.height / 2 - height / 2))
            x = ore.x + ore.width / 2
            direction = 'a' if x < .43 * width else 'd' if x > .57 * width else 'w'
            self.prepare_input()
            if not self.in_team_and_world():
                raise RuntimeError('开始采矿前未能确认大世界界面，已停止。')
            self.send_key(direction, down_time=.08, after_sleep=.3)

            groups = [(.08, 3)] * 4 + [(1.4, 1)] * 2
            for index, (duration, count) in enumerate(groups):
                fought = self.defend_if_needed()
                if fought or need_reacquire:
                    self.reacquire_after_combat()
                    need_reacquire = False
                self.prepare_input()
                if not self.in_team_and_world():
                    raise RuntimeError('采矿时大世界界面已消失，已停止攻击。')
                self.next_frame()
                if not find_visible_ore(self.frame):
                    # Crystals may already have broken while the toast arrives late.
                    for _ in range(6):
                        self.sleep(.5)
                        self.next_frame()
                        if enough(counter.observe(self.loot_texts())):
                            finish_window()
                            return counter.total - starting_total
                    raise RuntimeError('矿簇已离开画面且未能确认足够掉落，已停止攻击。')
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
                        raise RuntimeError('当前画面中未能确认剩余红针晶簇矿点，已停止攻击。')
                    counter.start_window(clear_texts)
                    active_window = True
            quantity = counter.total - starting_total
            if quantity < expected:
                raise RuntimeError(f'本轮仅确认获得{quantity}份红针晶簇，预期{expected}份；无法确认采集完成，已停止。')
            return quantity
        finally:
            if active_window:
                finish_window()
            self.screenshot('scarletthorn-mining-receipts', frame=self.frame)

    def reacquire_after_combat(self):
        target = getattr(self, '_visual_target', None)
        if target is None:
            raise RuntimeError('缺少本轮矿区目标，战斗后已停止采集。')
        position = self.read_position()
        if hypot(target.x - position.x, target.y - position.y) > 35:
            raise RuntimeError('战斗后已离开当前矿区，已停止采集。')
        self.select_mining_character()
        self.find_and_approach_ore(target, position=position)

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
            raise RuntimeError(f'无法唯一识别小地图上的角色朝向（识别到{len(angles)}个箭头），已停止。')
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
            raise RuntimeError('未找到路线的地形参照，无法可靠定位，已停止。')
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
            raise RuntimeError(f'无法唯一识别地图上的角色位置（识别到{len(players)}个标记），已停止。')
        return players[0]

    def read_position(self):
        assert self.in_team_and_world(), '读取路线位置前必须处于大世界界面。'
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
        self._safe_beacon = ((Point(960, 540), ('小型信标', '远望营地'))
                             if self.config.get('Western camp route', False)
                             else (Point(1128, 975), ('小型信标', '荒石高地')))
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
        self.close_inventory_if_open()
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
                raise RuntimeError('传送后的位置未确认为远望营地西侧信标，已停止。')
        else:
            position = self.read_position()
            if hypot(position.x - self._tracked_target.x, position.y - self._tracked_target.y) > 150:
                raise RuntimeError('富集区距离传送信标过远，超出已验证的采集范围，已停止。')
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
        self.open_scarletthorn_tracking_from_bag()
        target = select_tracked_scarletthorn(self)
        if target is None:
            raise RuntimeError('自动开启追踪后仍未找到红针晶簇富集区标记，已停止。')
        return target

    def select_start_beacon(self, reference=Point(960, 540),
                            required_names=('小型信标', '荒石高地', '远望营地')):
        found = self.route_anchor(self.frame)
        if found is None:
            raise RuntimeError('未能确认远望营地附近地图及记录的缩放比例，已停止。')
        anchor, origin = found
        x, y = anchor.x + reference.x - origin[0], anchor.y + reference.y - origin[1]
        if not (96 < x < 1824 and 108 < y < 1026):
            raise RuntimeError('远望营地西侧信标不在可见地图内，已停止。')
        self.prepare_input()
        self.click_relative(x / 1920, y / 1080, after_sleep=.8)
        texts = ''.join(box.name for box in self.ocr(box=self.box_of_screen(.67, .02, .99, .19)))
        if not all(name in texts for name in required_names):
            raise RuntimeError('选中的信标信息不匹配，预期为：' + ' '.join(required_names))
        self.prepare_input()
        self.wait_click_travel()
        self.wait_in_team_and_world(time_out=45)

    def verify_start_state(self):
        assert self.in_team_and_world(), '未能确认大世界界面，已停止。'
        assert self._start_ready, '起始信标尚未验证，已停止。'
        return True

    def walk_to_reference(self, target, tolerance=3):
        guard = ProgressGuard(target, tolerance=tolerance)
        for index in range(41):
            self.defend_if_needed()
            current = self.read_position()
            self.log_info(f'Scarletthorn route {index}: {current} -> {target}')
            if guard.observe(current):
                return current
            if index == 40:
                raise RuntimeError('已达到本段路线的移动次数上限，已停止。')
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
        for _ in range(3):
            self.sleep(1)
            second = self.read_position()
            drift = hypot(second.x - first.x, second.y - first.y)
            if drift <= 2:
                return second
            first = second
        self.screenshot('scarletthorn-flight-still-moving', frame=self.frame)
        raise RuntimeError(f'飞行尚未停止：连续复查仍相差{drift:.1f}像素，已停止继续前进。')

    def align_flight_heading(self, target):
        """Turn with bounded mouse deltas; middle-click can lock enemies."""
        current = self.read_position()  # Also centers the cursor while the map is open.
        self.prepare_input()
        for _ in range(16):
            if self.defend_if_needed():
                current = self.read_position()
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
        raise RuntimeError('未能将飞行视角转向目标矿点，已停止。')

    def flight_hop(self, duration):
        """Exit a short flight and require restored controls without horizontal drift."""
        if not isinstance(duration, (int, float)) or not isfinite(duration) or not 0 < duration <= 2:
            raise ValueError('飞行按键持续时间必须大于0秒且不超过2秒。')
        if not self.find_one('scarletthorn_flight_equipped', threshold=.85):
            raise RuntimeError('尚未装备翱翔工具，无法起飞；请先在游戏中装备该工具后重试。')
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
            self.defend_if_needed()
            current = self.read_position()
            distance = hypot(target.x - current.x, target.y - current.y)
            self.log_info(f'Scarletthorn flight {index}: {current} -> {target}, distance={distance:.1f}')
            if distance <= tolerance:
                return current
            if previous_distance is not None and distance >= previous_distance - 2:
                raise RuntimeError('飞行后未检测到向目标矿点靠近，已停止，避免重复前进。')
            if distance <= 25:
                return current
            if index == 3 or distance > 150:
                raise RuntimeError('目标矿点超出已验证的飞行范围，已停止。')
            current = self.align_flight_heading(target)
            distance = hypot(target.x - current.x, target.y - current.y)
            if distance <= 25:
                return current
            previous_distance = distance
            self.flight_hop(min(1.8, max(.2, (distance - 8) / 40)))

    def return_to_safe_beacon(self):
        self.prepare_input()
        self.close_inventory_if_open()
        if self.in_team_and_world():
            self.send_key('m', down_time=.2, after_sleep=.5)
        if self.route_anchor(self.frame) is None:
            raise RuntimeError('未能确认返程地图，无法返回信标，未判定本轮完成。')
        beacon, names = self._safe_beacon
        self.info_set('当前步骤', '返回信标，结束本轮采集')
        self.select_start_beacon(reference=beacon, required_names=names)
        self._flight_in_progress = False
        self.prepare_input()
        self.send_key('m', down_time=.2, after_sleep=.5)
        if self.route_anchor(self.frame) is None:
            raise RuntimeError('返回信标后未能确认停止画面，未判定本轮完成。')

    def run(self):
        failed = True
        cancelled = False
        self._safe_beacon = None
        self._return_attempted = False
        try:
            if not self._start_ready:
                self.artifact_directory = Path('logs/gathering') / uuid4().hex
                self.artifact_directory.mkdir(parents=True)
                self.reset_to_start()
                self.verify_start_state()
            counter = ScarletthornReceipts()
            self.info_set('已确认红针晶簇', 0)
            target = self._tracked_target or Point(886, 713)
            known_enrichment = self._tracked_target and hypot(target.x - 1208, target.y - 966) <= 12
            if known_enrichment:
                self._safe_beacon = (Point(1128, 975), ('小型信标', '荒石高地'))
                target = Point(1224, 950)
                current = self.fly_to_reference(target, tolerance=3)
            else:
                current = self.walk_to_reference(target, tolerance=18)
            self._visual_target = target
            self.select_mining_character()
            self.find_and_approach_ore(target, position=current)
            self.next_frame()
            folder = Path(self.artifact_directory)
            cv2.imwrite(str(folder / 'arrival-world.png'), self.frame)
            (folder / 'arrival.json').write_text(json.dumps(
                {'position': [current.x, current.y], 'target': [target.x, target.y]}), encoding='utf-8')
            expected = 1 if self._tracked_target else 2
            if known_enrichment:
                expected = 3
            self.select_mining_character()
            self.mine_visible_nodes(counter, expected=expected)
            self.info_set('已确认红针晶簇', counter.total)
            if self._tracked_target is None:
                self._visual_target = Point(896, 714)
                current = self.walk_to_reference(self._visual_target, tolerance=8)
                self.select_mining_character()
                self.find_and_approach_ore(self._visual_target, position=current)
                self.mine_visible_nodes(counter, expected=1)
                self.info_set('已确认红针晶簇', counter.total)
                if counter.total < 3:
                    raise RuntimeError('未能确认获得3份红针晶簇，已停止，未判定为采集完成。')
            if self._safe_beacon is not None:
                self._return_attempted = True
                self.return_to_safe_beacon()
            (folder / 'result.json').write_text(json.dumps(
                {'confirmed_scarletthorn': counter.total,
                 'mode': 'tracked-area-batch' if self._tracked_target else 'western-camp-three'}), encoding='utf-8')
            failed = False
        except BaseException as error:
            cancelled = isinstance(error, (TaskDisabledException, KeyboardInterrupt, SystemExit))
            if not cancelled:
                try:
                    self.screenshot('scarletthorn-failure-before-recovery', frame=self.frame)
                except Exception:
                    pass
            raise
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
            if failed and not cancelled and not self._return_attempted:
                self._return_attempted = True
                try:
                    if self._safe_beacon is not None:
                        self.return_to_safe_beacon()
                    elif self.in_team_and_world():
                        self.prepare_input()
                        self.send_key('m', down_time=.2, after_sleep=.5)
                except Exception as error:
                    self.log_warning(f'Could not park the stopped attempt on its map: {error}')


class Task(ScarletthornTask):
    """MCP file entry point; the GUI uses the stable ScarletthornTask name."""
