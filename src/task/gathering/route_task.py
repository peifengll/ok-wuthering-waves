"""Gather Scarletthorn using the game's resource tracker or the saved camp route."""

import json
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from uuid import uuid4

import cv2
from ok import Box, TaskDisabledException

from src.task.BaseWWTask import BaseWWTask
from src.task.gathering.cloud_surface import focus_game_surface as focus_cloud_game_video, get_game_surface
from src.task.gathering.cloud_session import ensure_cloud_session_connected
from src.task.gathering.combat_guard import GatheringCombatEnded, defend
from src.task.gathering.map_vision import _reference_frame, find_route_anchor
from src.task.gathering.map_registration import register_map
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


class MiningResultUnconfirmed(RuntimeError):
    """A mining observation needs authoritative inventory verification."""


def inventory_gain(before, after, expected):
    if type(before) is not int or type(after) is not int or before < 0 or after < 0:
        raise RuntimeError('红针晶簇库存未能可靠核对，未判定采集完成。')
    increase = after - before
    if increase < expected:
        raise RuntimeError(f'红针晶簇库存{before}→{after}，实际增加{increase}份，预期至少{expected}份；未判定完成。')
    return increase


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


def find_tracking_marker(task, frame=None):
    """Match small icons at native resolution, then return reference geometry."""
    native = task.frame if frame is None else frame
    _reference_frame(native)  # Validate the supported capture geometry.
    scale = 1920 / native.shape[1]
    native_map = Box(_MAP.x / scale, _MAP.y / scale,
                     _MAP.width / scale, _MAP.height / scale)
    carts = []
    # The centered core excludes the translucent tracking ring/background;
    # retain the larger templates for selected and previously recorded states.
    for name in ('scarletthorn_map_tracking', 'scarletthorn_map_tracking_selected',
                 'scarletthorn_map_tracking_core', 'scarletthorn_map_tracking_selected_1080',
                 'scarletthorn_map_tracking_basket_1080', 'scarletthorn_map_tracking_plain_1080'):
        for cart in task.find_feature(name, threshold=.85, frame=native, box=native_map):
            cart = Box(cart.x * scale, cart.y * scale,
                       cart.width * scale, cart.height * scale,
                       confidence=cart.confidence, name=cart.name)
            if name == 'scarletthorn_map_tracking_basket_1080':
                # The native source body bbox (935,528,50,40) is centered at
                # (960,548); geographic clicks use the selection circle (960,540).
                cart.y -= 8
            elif name == 'scarletthorn_map_tracking_plain_1080':
                # Plain-map body bbox (940,522,40,48) is centered at (960,546).
                # Match the tracking circle center used by every other state.
                cart.y -= 6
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
    native = task.frame
    cart = find_tracking_marker(task, frame=native)
    if cart is None:
        return None
    frame = _reference_frame(native)
    found = task.route_anchor(frame)
    if found is None:
        raise RuntimeError('未能识别追踪区域的地图参照，无法可靠定位，已停止。')
    anchor, origin = found
    if anchor is None or not _inside(anchor, _MAP):
        raise RuntimeError('地图参照超出可用范围，无法可靠定位，已停止。')
    target = Point(*task.map_registration(native).to_reference(
        (cart.x + cart.width / 2, cart.y + cart.height / 2)))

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
        self.description = '自动开启红针晶簇富集区追踪，跟随小地图矿车，识别并开采附近矿簇。游戏给出新目标后继续采集，结束时显示库存实际增量。请使用简体中文界面与存活的近战角色。'
        self.supported_languages = ['zh_CN']
        self.default_config['Western camp route'] = False
        self.default_config['采矿角色'] = 1
        self.default_config['必须采满目标数量'] = False
        self.config_description['必须采满目标数量'] = '开启后，游戏追踪未能确认全部结束时将本次运行标为未完成。'
        self.config_description['采矿角色'] = '选择一名存活的近战角色（队伍第1、2或3位）。开始找矿时会切换到该角色。'
        self.config_description['Western camp route'] = '开启后使用远望营地西侧固定路线；关闭时自动从背包选择红针晶簇并开启富集区追踪。'
        self._start_ready = False
        self._native_tracking = False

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
        texts = [box.name for box in self.ocr(box=self.box_of_screen(.02, .53, .35, .80))]
        if getattr(self, '_native_tracking', False):
            self.observe_tracking_notice()
        return texts

    def observe_tracking_notice(self):
        """Latch one current-frame resource notice; refresh always wins."""
        if not getattr(self, '_native_tracking', False):
            return None
        from src.task.gathering.native_tracking import read_tracking_notice
        notice = read_tracking_notice(self)
        if notice and getattr(self, '_tracking_notice', None) != 'refresh_pending':
            self._tracking_notice = notice
        return getattr(self, '_tracking_notice', None)

    def defend_if_needed(self):
        fought = defend(self)
        if fought and getattr(self, '_native_tracking', False):
            raise GatheringCombatEnded()
        return fought

    def inventory_header(self):
        """Return a recognized category; None means OCR is currently unknown."""
        frame = _reference_frame(self.frame)
        boxes = self.ocr(frame=frame, box=_BAG_HEADER)
        labels = [_text(box) for box in boxes if box.confidence >= .70]
        categories = ('素材', '武器', '声骸', '道具', '特殊', '任务')
        # The bag icon itself can OCR as “日” before the actual category label.
        matches = {name for label in labels for name in categories if label.startswith(name)}
        if not matches:  # Some frames split the two characters into separate OCR boxes.
            matches = {name for name in categories if ''.join(labels).startswith(name)}
        return next(iter(matches)) if len(matches) == 1 else None

    def close_inventory_if_open(self):
        """Make retrying a stopped inventory search safe without manual recovery."""
        if self.inventory_header() is None:
            return False
        self.leave_overlays()
        return True

    def leave_overlays(self, allow_inventory=False):
        """Dismiss verified map/bag layers, stopping before Esc can open a menu."""
        from time import monotonic

        deadline = monotonic() + 8
        escapes = 0
        native_tracking = getattr(self, '_native_tracking', False)
        closed_layers = set()
        closing_frame = None
        world_reads = 0

        def observed_layer():
            header = self.inventory_header()
            if header is not None:
                return 'inventory'  # OCR category changes are not a new layer.
            if self.in_team_and_world():
                return 'world'
            if native_tracking:
                frame = _reference_frame(self.frame)
                if any(_text(box) == _TITLE for box in
                       self.ocr(frame=frame, box=Box(1280, 0, 640, 160))):
                    return 'resource_details'
                if any(_text(box) == '切换地图' for box in
                       self.ocr(frame=frame, box=Box(1410, 925, 390, 145))):
                    return 'map'
            elif self.route_anchor(self.frame) is not None:
                return 'map'
            return None

        def unchanged_since_escape():
            return (closing_frame is not None and self.frame.shape == closing_frame.shape
                    and cv2.norm(self.frame, closing_frame, cv2.NORM_INF) == 0)

        for _ in range(41):
            self.next_frame()
            layer = observed_layer()
            if layer == 'inventory' and allow_inventory:
                return 'inventory'
            if layer == 'world':
                world_reads += 1
                if world_reads >= 2:
                    return 'world'
            else:
                world_reads = 0
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            if layer in ('inventory', 'resource_details', 'map'):
                if (unchanged_since_escape()
                        or layer in closed_layers and (native_tracking or layer == 'inventory')):
                    # New OCR labels on old pixels do not authorize another
                    # Escape; each known native overlay is closed only once.
                    self.sleep(min(.2, remaining))
                    continue
                if escapes >= 6:
                    break
                self.prepare_input()
                # Input preparation can wait seconds for a cloud frame. The
                # previously observed map may already have closed meanwhile.
                self.next_frame()
                if observed_layer() != layer or unchanged_since_escape():
                    continue
                if monotonic() >= deadline:
                    break
                closing_frame = self.frame.copy()
                self.send_key('esc', down_time=.12, after_sleep=.6)
                escapes += 1
                closed_layers.add(layer)
            else:
                # Loading, an unrelated dialog or an unknown screen grants no
                # permission to press Esc. Reobserve briefly within the deadline.
                self.sleep(min(.2, remaining))
        raise RuntimeError('未能在界面恢复时限内离开已确认的地图或背包，已停止，未盲按退出。')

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
            self.sleep(.15)
            for step in range(1, 7):
                next_y = y + (target_center_y - y) * step / 6
                interaction.move(x * scale, next_y * scale)
                self.sleep(.05)
            self.sleep(.1)
        finally:
            interaction.mouse_up()
        self.sleep(.45)
        self.next_frame()

    def read_selected_scarletthorn_count(self):
        """Read only after the caller has verified the selected material's name."""
        import re

        counts = []
        for attempt in range(2):
            self.next_frame()
            boxes = self.ocr(frame=_reference_frame(self.frame), box=Box(1310, 350, 320, 60))
            matches = [re.fullmatch(r'拥有([0-9]{1,9})', _text(box)) for box in boxes]
            matches = [match for match in matches if match is not None]
            if len(matches) != 1:
                raise RuntimeError('未能唯一识别红针晶簇的“拥有”库存数量，已停止，未猜测为零。')
            counts.append(int(matches[0].group(1)))
            if attempt == 0:
                self.sleep(.2)
        if counts[0] != counts[1]:
            raise RuntimeError('两帧红针晶簇库存数量不一致，已停止。')
        return counts[0]

    def open_scarletthorn_tracking_from_bag(self, open_tracking=True):
        """Find the material visually, verify its name, and open its resource area."""
        from time import monotonic

        def require_materials(stage):
            deadline = monotonic() + 3
            for poll in range(16):
                header = self.inventory_header()
                if header == '素材':
                    return
                if header is not None:
                    raise RuntimeError(f'{stage}背包分类发生变化（{header}），已停止。')
                remaining = deadline - monotonic()
                if remaining <= 0 or poll == 15:
                    break
                # Missing OCR grants no permission to click, drag or scan a
                # different page. Reobserve the existing inventory only.
                self.sleep(min(.2, remaining))
                self.next_frame()
            raise RuntimeError(f'{stage}未能识别背包素材分类，已停止，未继续点击或滚动。')

        self.info_set('当前步骤', '自动打开背包并选择红针晶簇')
        self.leave_overlays(allow_inventory=True)
        if self.inventory_header() is None:
            self.wait_in_team_and_world(time_out=5)
            self.prepare_input()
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
        # A verified page is a shortcut for subsequent inventory checks; its
        # position can change, so always match the item before trusting it.
        if not items and getattr(self, '_inventory_thumb_fraction', None) is not None:
            thumb = inventory_scroll_thumb(self.frame)
            if thumb:
                travel = _BAG_SCROLL_BOTTOM - _BAG_SCROLL_TOP - thumb.height
                y = _BAG_SCROLL_TOP + self._inventory_thumb_fraction * travel
                if abs(thumb.y - y) > 5:
                    self.drag_inventory_thumb(thumb, y + thumb.height / 2)
                # Cloud list pixels can lag the completed drag by over 2s.
                # Prefer a verified cached-page hit before resetting the list.
                for poll in range(16):
                    self.next_frame()
                    require_materials('等待缓存素材页时')
                    items = self.inventory_features(('scarletthorn_bag_item',), _BAG_GRID)
                    if items:
                        break
                    if poll < 15:
                        self.sleep(.2)
        if not items:
            thumb = inventory_scroll_thumb(self.frame)
            if thumb and thumb.y > _BAG_SCROLL_TOP + 5:
                for _ in range(4):
                    old_top = thumb.y
                    self.drag_inventory_thumb(thumb, _BAG_SCROLL_TOP + thumb.height / 2)
                    reset_thumb = None
                    for poll in range(16):
                        self.next_frame()
                        require_materials('素材列表回顶时')
                        reset_thumb = inventory_scroll_thumb(self.frame)
                        if reset_thumb is not None and reset_thumb.y <= _BAG_SCROLL_TOP + 8:
                            break
                        if poll < 15:
                            self.sleep(.2)
                    if reset_thumb is None or reset_thumb.y >= old_top - 2:
                        raise RuntimeError('素材列表未能回到开头，未观察到可靠回顶进展，已停止。')
                    thumb = reset_thumb
                    if thumb.y <= _BAG_SCROLL_TOP + 8:
                        break
                else:
                    raise RuntimeError('素材列表未能回到开头，已停止，避免漏查物品。')
        for page in range(64):
            self.info_set('当前步骤', f'在背包素材中寻找红针晶簇（第 {page + 1} 页）')
            require_materials('查找材料时')
            items = self.inventory_features(('scarletthorn_bag_item',), _BAG_GRID)
            if items:
                def selected_name_matches():
                    self.next_frame()
                    require_materials('核对物品时')
                    names = self.ocr(frame=_reference_frame(self.frame), box=Box(1300, 105, 570, 115))
                    return any(_text(box) == '红针晶簇' for box in names)

                # Inventory checks can reuse an already selected material, but
                # still require two fresh consecutive name confirmations.
                verified = selected_name_matches()
                if verified:
                    self.sleep(.2)
                    verified = selected_name_matches()
                if not verified:
                    for click_attempt in range(2):
                        if len(items) != 1:
                            raise RuntimeError('未能唯一识别红针晶簇图标，已停止，未盲点其他物品。')
                        _click(self, items[0])
                        consecutive = 0
                        # A stationary cloud inventory can update only after
                        # more than two seconds. Wait up to 3s before retrying.
                        for poll in range(16):
                            consecutive = consecutive + 1 if selected_name_matches() else 0
                            if consecutive == 2:
                                verified = True
                                break
                            if poll < 15:
                                self.sleep(.2)
                        if verified:
                            break
                        if click_attempt == 0:
                            self.next_frame()
                            require_materials('重试选材时')
                            # The grid may have finished scrolling. Never reuse
                            # the previous icon position for the sole retry.
                            items = self.inventory_features(('scarletthorn_bag_item',), _BAG_GRID)
                    if not verified:
                        raise RuntimeError('所选物品名称未确认为红针晶簇，已停止，未执行使用操作。')
                count = self.read_selected_scarletthorn_count()
                thumb = inventory_scroll_thumb(self.frame)
                if thumb and _BAG_SCROLL_BOTTOM - _BAG_SCROLL_TOP > thumb.height:
                    self._inventory_thumb_fraction = ((thumb.y - _BAG_SCROLL_TOP) /
                                                      (_BAG_SCROLL_BOTTOM - _BAG_SCROLL_TOP - thumb.height))
                self._last_inventory_count = count
                folder = getattr(self, 'artifact_directory', None)
                if folder:
                    destination = Path(folder)
                    destination.mkdir(parents=True, exist_ok=True)
                    path = destination / f'inventory-selected-{uuid4().hex}.png'
                    if not cv2.imwrite(str(path), self.frame):
                        raise RuntimeError('无法保存本轮红针晶簇库存截图，已停止。')
                if not open_tracking:
                    return count
                panel = self.ocr(frame=_reference_frame(self.frame), box=_PANEL)
                source = _unique_text(panel, '富集区采集获得', Box(1280, 500, 640, 400))
                self.info_set('当前步骤', '自动开启红针晶簇富集区追踪')
                _click(self, source)
                if getattr(self, '_native_tracking', False):
                    from src.task.gathering.native_tracking import inspect_selected_resource
                    def read_source():
                        selection = inspect_selected_resource(self)
                        return selection if selection.status != 'unrecognized' else None
                    return (self.wait_until(read_source, time_out=6, raise_if_not_found=False)
                            or inspect_selected_resource(self))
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
                require_materials('等待素材列表滚动时')
                moved = inventory_scroll_thumb(self.frame)
                return moved is not None and moved.y > old_top + 2
            scrolled = False
            for _ in range(2):
                self.drag_inventory_thumb(thumb, target)
                if self.wait_until(progressed, time_out=2, raise_if_not_found=False):
                    scrolled = True
                    break
                require_materials('重试素材列表滚动时')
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
        team = self.in_team()
        if team[0] and team[1] == slot - 1:
            return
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
                surface = await get_game_surface(capture.page)
                if surface is None:
                    return False
                return await surface.evaluate('''(surface, dx) => {
                    const bounds = surface.getBoundingClientRect();
                    const event = new MouseEvent('mousemove', {
                        bubbles: true, movementX: dx, movementY: 0,
                        clientX: bounds.x + bounds.width / 2,
                        clientY: bounds.y + bounds.height / 2
                    });
                    surface.dispatchEvent(event);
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
        self.leave_wall_if_climbing()
        self.prepare_input()
        self.send_key('w', down_time=.08, after_sleep=.3)
        desired = degrees(atan2(target.y - position.y, target.x - position.x)) % 360
        difference = (desired - self.heading(self.frame) + 180) % 360 - 180
        direction = ('w' if -45 <= difference <= 45 else 'd' if 45 < difference <= 135
                     else 'a' if -135 <= difference < -45 else 's')
        self.prepare_input()
        self.send_key(direction, down_time=duration, after_sleep=.4)
        self.leave_wall_if_climbing()
        return duration + .08

    def is_climbing(self):
        if not self.in_team_and_world():
            return False
        labels = self.ocr(frame=_reference_frame(self.frame), box=Box(1575, 975, 120, 65))
        return any(_text(box).upper() == 'X' and box.confidence >= .85
                   and _inside(box, Box(1605, 995, 40, 40)) for box in labels)

    def leave_wall_if_climbing(self):
        if not self.is_climbing():
            return False
        self.info_set('当前步骤', '检测到攀爬，先下墙')
        self.prepare_input()
        self.send_key('x', down_time=.12, after_sleep=.6)
        if not self.wait_until(lambda: not self.is_climbing(), time_out=3, raise_if_not_found=False):
            raise RuntimeError('下墙后仍检测到攀爬状态，已停止移动与采矿。')
        return True

    def clear_wall_for_search(self):
        """Step away after letting go so the next camera probe cannot reattach."""
        for _ in range(2):
            self.next_frame()
            if not self.leave_wall_if_climbing():
                return self.in_team_and_world()
            self.prepare_input()
            self.send_key('s', down_time=.9, after_sleep=.6)
            self.defend_if_needed()
        self.next_frame()
        return self.in_team_and_world() and not self.is_climbing()

    def find_and_approach_ore(self, target=None, position=None, time_budget=65, *, sweep_when_empty=True):
        """Search locally and approach visible crystals; never reopen the map here."""
        from time import monotonic

        self.info_set('当前步骤', '扫视并识别附近红针晶簇' if sweep_when_empty
                      else '查看当前方向，接近可见的红针晶簇')
        if not 0 < time_budget <= 65:
            raise ValueError('附近搜索时限必须大于0且不超过65秒。')
        deadline = monotonic() + time_budget
        native_follow = (getattr(self, '_native_tracking', False)
                         and target is None and position is None)
        input_limit = 8.0 if native_follow else 2.0
        approach_limit = 52 if native_follow else 20
        following = False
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
                if (native_follow and following) or not sweep_when_empty:
                    break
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
            # Do not walk or attack using a frame still arriving from before a turn.
            self.sleep(.2)
            self.next_frame()
            fresh = find_visible_ore(self.frame)
            stable = [box for box in fresh
                      if abs(box.x + box.width / 2 - ore.x - ore.width / 2) < width * .06
                      and .6 * ore.height <= box.height <= 1.6 * ore.height]
            if not stable:
                if native_follow and following:
                    break
                continue
            ore = min(stable, key=lambda box: abs(box.x + box.width / 2 - width / 2))
            following = True
            if native_follow and (monotonic() >= deadline or not self.in_team_and_world()):
                break
            offset = (ore.x + ore.width / 2) / width - .5
            # A close crystal can already reach the character while its centre
            # is to one side. Align using its nearest edge, capped at melee range.
            facing_ore = abs(offset) <= .07 + min(ore.width / (2 * width), .09)
            if ore_is_near(self.frame, ore) and (not native_follow or facing_ore):
                if folder:
                    cv2.imwrite(str(Path(folder) / 'ore-before-attack.png'), self.frame)
                self.info_set('当前步骤', '近处发现疑似红针晶簇，尝试采矿')
                return ore
            if abs(offset) > .07:
                if approach_steps >= approach_limit or turns >= 40:
                    break
                self.turn_camera(max(-100, min(100, offset * 400)))
                turns += 1
                approach_steps += 1
                continue
            if walked >= input_limit - 1e-6 or approach_steps >= approach_limit:
                break
            duration = .25
            if native_follow:
                # Small distant crystals need enough forward travel to cross a
                # narrow river; shorten the pulse as their current image grows.
                normalized_height = ore.height * 720 / self.frame.shape[0]
                duration = .9 if normalized_height < 45 else .6 if normalized_height < 65 else .25
                duration = min(duration, input_limit - walked)
                if self.leave_wall_if_climbing():
                    break
            elif walked + duration > input_limit:
                break
            self.prepare_input()
            self.send_key('w', down_time=duration, after_sleep=.35)
            walked += duration
            approach_steps += 1
        if sweep_when_empty:
            self.screenshot('scarletthorn-local-search-stopped', frame=self.frame)
        raise MiningResultUnconfirmed('附近扫视或接近矿簇已达到上限，未能确认可采集位置，已停止。')

    def mine_visible_nodes(self, counter, expected):
        """Attack a visually confirmed deposit with bounded inputs and receipts."""
        from time import monotonic

        if self.defend_if_needed():
            self.reacquire_after_combat()
        self.leave_wall_if_climbing()
        self.next_frame()
        def nearby_candidates():
            frame = self.frame
            return [ore for ore in find_visible_ore(frame) if ore_is_near(frame, ore)]

        ores = nearby_candidates()
        if not ores:
            self.screenshot('scarletthorn-ore-not-visually-confirmed', frame=self.frame)
            raise MiningResultUnconfirmed('当前画面中未能确认红针晶簇矿点，已停止攻击。')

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

        def collected():
            quantity = counter.total - starting_total
            if (quantity <= 0 or not getattr(self, '_native_tracking', False)
                    or getattr(self, '_tracking_notice', None)):
                return quantity
            # The game can announce the next area after the item receipt.
            # Remain idle and sample notices without reopening/counting toasts.
            deadline = monotonic() + 3
            for _ in range(15):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                self.sleep(min(.2, remaining))
                self.next_frame()
                if not self.in_team_and_world():
                    raise MiningResultUnconfirmed('等待采矿后追踪通知时已离开大世界，已停止。')
                if self.observe_tracking_notice():
                    break
            return quantity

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
            self.prepare_input()
            if not self.in_team_and_world():
                raise RuntimeError('开始采矿前未能确认大世界界面，已停止。')
            if not getattr(self, '_native_tracking', False):
                height, width = self.frame.shape[:2]
                ore = min(ores, key=lambda box: hypot(box.x + box.width / 2 - width / 2,
                                                     box.y + box.height / 2 - height / 2))
                x = ore.x + ore.width / 2
                direction = 'a' if x < .43 * width else 'd' if x > .57 * width else 'w'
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
                if not nearby_candidates():
                    # Crystals may already have broken while the toast arrives late.
                    for _ in range(6):
                        self.sleep(.5)
                        self.next_frame()
                        if enough(counter.observe(self.loot_texts())):
                            finish_window()
                            return collected()
                    finish_window()
                    if counter.total > starting_total:
                        return collected()
                    raise MiningResultUnconfirmed('矿簇已离开画面且未能确认足够掉落，已停止攻击。')
                for _ in range(count):
                    self.mining_attack(duration, after_sleep=.35 if duration == .08 else .5)
                self.log_info(f'采矿攻击已执行 {count} 次，按下时长 {duration:.2f} 秒')
                self.next_frame()
                peak = counter.observe(self.loot_texts())
                if not peak:
                    continue
                if enough(peak):
                    finish_window()
                    return collected()
                clear_texts = wait_for_clear()
                finish_window()
                if counter.total - starting_total >= expected:
                    return collected()
                if index + 1 < len(groups):
                    if not nearby_candidates():
                        return collected()
                    counter.start_window(clear_texts)
                    active_window = True
            quantity = counter.total - starting_total
            if quantity < expected:
                if quantity > 0:
                    return collected()
                raise MiningResultUnconfirmed(f'本轮仅确认获得{quantity}份红针晶簇，预期{expected}份；无法确认采集完成，已停止。')
            return collected()
        finally:
            if active_window:
                finish_window()
            self.screenshot('scarletthorn-mining-receipts', frame=self.frame)

    def gather_visible_region(self, counter, expected, target):
        """Reacquire nearby nodes after a partial batch, without reopening the map."""
        from time import monotonic
        if type(expected) is not int or not 1 <= expected <= 3:
            raise ValueError('本轮采矿目标必须为1到3份。')
        starting_total = counter.total
        deadline = monotonic() + 150
        for attempt in range(expected):
            before = counter.total
            self.mine_visible_nodes(counter, expected=expected - counter.total + starting_total)
            gained = counter.total - starting_total
            if gained >= expected:
                return gained
            if counter.total <= before:
                raise MiningResultUnconfirmed('本批未确认新增红针，已停止重复攻击。')
            remaining = deadline - monotonic()
            if attempt + 1 == expected or remaining <= 0:
                break
            self.info_set('当前步骤', f'已采到{gained}份，重新扫视附近剩余矿簇')
            self.select_mining_character()
            self.find_and_approach_ore(target, time_budget=min(65, remaining))
        raise MiningResultUnconfirmed('附近采矿已达批次或时间上限，仍未确认目标数量。')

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
        frame = _reference_frame(frame)
        registration = self.map_registration(frame)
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
            players.append(Point(*registration.to_reference((x + 96, y + 108))))
        if len(players) != 1:
            raise RuntimeError(f'无法唯一识别地图上的角色位置（识别到{len(players)}个标记），已停止。')
        return players[0]

    def map_registration(self, frame):
        return register_map(frame)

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
        self._native_tracking = not self.config.get('Western camp route', False)
        self._safe_beacon = None if self._native_tracking else (Point(960, 540), ('小型信标', '远望营地'))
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
        if self._native_tracking:
            self._tracking_notice = None
            self._native_selection = self.open_scarletthorn_tracking_from_bag()
            self._start_ready = True
            return
        self.leave_overlays()
        self.prepare_input()
        self.send_key('m', down_time=.2, after_sleep=.8)
        self.select_start_beacon()
        self._tracked_target = None
        position = self.read_position()
        if hypot(position.x - 960, position.y - 540) > 6:
            raise RuntimeError('传送后的位置未确认为远望营地西侧信标，已停止。')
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
        x, y = self.map_registration(self.frame).to_screen((reference.x, reference.y))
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
        if getattr(self, '_native_tracking', False):
            if not self._start_ready or type(self._last_inventory_count) is not int:
                raise RuntimeError('未能读取红针追踪的起始库存。')
            return True
        assert self.in_team_and_world(), '未能确认大世界界面，已停止。'
        assert self._start_ready, '起始信标尚未验证，已停止。'
        return True

    def selected_area_signature(self):
        """Compare live selected maps using their terrain and resource marker."""
        from src.task.gathering.area_identity import capture_area_signature
        native = self.frame
        marker = find_tracking_marker(self, frame=native)
        if marker is None:
            return None
        reference = _reference_frame(native)
        title = self.ocr(frame=reference, box=Box(1380, 9, 510, 112))
        if not any(_text(box) == _TITLE for box in title):
            return None
        labels = self.ocr(frame=reference, box=Box(1310, 136, 574, 47))
        label = _text(labels[0]) if len(labels) == 1 and labels[0].confidence >= .95 else ''
        return capture_area_signature(native, (marker.x + marker.width / 2, marker.y + marker.height / 2),
                                      map_title=_TITLE, region_label=label)

    def collect_tracked_area(self, counter):
        from src.task.gathering.circuit_movement import sweep_sector
        from src.task.gathering.tracked_flight import approach_distant_tracker, GroundApproachBlocked
        self.prepare_input()
        self.wait_in_team_and_world(time_out=8)
        self.sleep(.35)
        if not self.clear_wall_for_search():
            return '角色仍在岩壁上，未开始本区寻路。'
        try:
            flew = approach_distant_tracker(self)
        except GroundApproachBlocked as error:
            return str(error)
        self.info_set('接近方式', '短飞落地，绕行找矿' if flew else '地面绕行找矿')
        self.defend_if_needed()
        self.select_mining_character()
        folder = self.artifact_directory
        steps = []
        for sector in range(12):
            self.next_frame()
            if self.observe_tracking_notice():
                return ''
            if not self.clear_wall_for_search():
                return f'角色仍在岩壁上，已查看{sector}个地面方向。'
            self.info_set('附近搜索', f'绕行找矿，第{sector + 1}/12段')
            if folder:
                name = f'area-{self._tracked_area_number:02d}-view-{sector + 1:02d}.jpg'
                cv2.imwrite(str(Path(folder) / name), self.frame)
            for _ in range(3):
                try:
                    self.find_and_approach_ore(time_budget=40, sweep_when_empty=False)
                    self.mine_visible_nodes(counter, expected=1)
                except MiningResultUnconfirmed:
                    break
                if self._tracking_notice:
                    return ''
            self.next_frame()
            if self.observe_tracking_notice():
                return ''
            movement = sweep_sector(self)
            if folder:
                steps.append(dict(view=sector + 1, receipts=counter.total, movement=movement))
                (Path(folder) / f'area-{self._tracked_area_number:02d}-circuit.json').write_text(
                    json.dumps(steps, ensure_ascii=False), encoding='utf-8')
        self.next_frame()
        if self.observe_tracking_notice():
            return ''
        return '已绕行查找12段，重新核对游戏追踪目标。'

    def open_advanced_target(self):
        """Use the current game marker directly after the game's next-area notice."""
        from src.task.gathering.native_tracking import inspect_selected_resource
        if not self.in_team_and_world():
            return None
        self.prepare_input()
        self.send_key('m', down_time=.15, after_sleep=.7)
        self.next_frame()
        native = self.frame
        frame = _reference_frame(native)
        if not any(_text(b) == '切换地图' for b in self.ocr(frame=frame, box=Box(1410, 925, 390, 145))):
            return None
        marker = find_tracking_marker(self, frame=native)
        if marker is None:
            return None
        _click(self, marker)
        self.next_frame()
        selection = inspect_selected_resource(self)
        return selection if selection.status != 'unrecognized' else None

    def run_resource_tracker(self):
        from time import monotonic
        from src.task.gathering.area_identity import compare_area_signatures
        from src.task.gathering.native_tracking import travel_selected_resource

        folder = Path(self.artifact_directory)
        before = self._last_inventory_count
        selection = self._native_selection
        counter = ScarletthornReceipts()
        seen = []
        visited = 0
        exhausted = False
        stock_is_current = True
        note = ''
        deadline = monotonic() + 7200
        (folder / 'inventory-before.json').write_text(json.dumps({'scarletthorn': before}), encoding='utf-8')
        while True:
            if selection.status in ('refresh_pending', 'exhausted'):
                exhausted = True
                break
            if selection.status not in ('travel_available', 'already_tracked'):
                note = '未能确认游戏给出的下一处红针目标'
                break
            if visited >= 64 or monotonic() >= deadline:
                note = '达到本次追踪运行上限'
                break
            signature = self.selected_area_signature()
            if visited:
                relations = [compare_area_signatures(previous, signature) for previous in seen]
                if 'same' in relations:
                    note = '游戏仍指向已查找的富集区，可能还有遗漏'
                    break
                if self._tracking_notice != 'advanced' and (
                        not relations or relations[-1] != 'different' or 'unknown' in relations):
                    note = '未能确认游戏已切换到新的富集区'
                    break
            seen.append(signature)
            self._tracking_notice = None
            self.info_set('当前步骤', f'跟随游戏追踪，前往第{visited + 1}处红针富集区')
            arrival = travel_selected_resource(self)
            if arrival.status == 'already_tracked':
                self.leave_overlays()
            elif arrival.status != 'arrived':
                if arrival.status in ('refresh_pending', 'exhausted'):
                    exhausted = True
                else:
                    note = '未能确认前往游戏选中的富集区'
                break
            visited += 1
            self._tracked_area_number = visited
            self._nearby_source_bearing = getattr(arrival, 'nearby_bearing', None)
            while True:
                try:
                    local_note = self.collect_tracked_area(counter)
                    break
                except GatheringCombatEnded:
                    self._nearby_source_bearing = None
                    self.info_set('当前步骤', '战斗结束，从角色当前位置重新寻路')
                    if self._tracking_notice or monotonic() >= deadline:
                        local_note = ''
                        break
            stock_is_current = False
            if local_note:
                self.info_set('附近搜索', local_note)
            if self._tracking_notice == 'refresh_pending':
                exhausted = True
                break
            self.info_set('当前步骤', '核对游戏当前追踪的红针富集区')
            if self._tracking_notice == 'advanced':
                advanced = self.open_advanced_target()
                if advanced is not None:
                    selection = advanced
                    continue
            selection = self.open_scarletthorn_tracking_from_bag()
            stock_is_current = True
            self.info_set('已确认红针晶簇', inventory_gain(before, self._last_inventory_count, 0))

        # The last source inspection already read the stock twice. Only a
        # world notification after mining requires a fresh inventory check.
        after = (self.open_scarletthorn_tracking_from_bag(open_tracking=False)
                 if not stock_is_current
                 else self._last_inventory_count)
        gained = inventory_gain(before, after, 0)
        self.info_set('已确认红针晶簇', gained)
        self.info_set('当前步骤', (f'游戏提示当前红针富集区已结束，实际新增{gained}份' if exhausted
                  else f'{note}。本次实际新增{gained}份，全区采完尚未确认'))
        totals = dict(before=before, after=after, increase=gained, receipt_confirmed=counter.total)
        (folder / 'inventory-result.json').write_text(json.dumps(totals), encoding='utf-8')
        result = dict(mode='game-resource-tracking', status='exhausted' if exhausted else 'partial',
                      areas_visited=visited, confirmed_scarletthorn=gained, inventory_before=before,
                      inventory_after=after, receipt_confirmed=counter.total, search_note=note)
        (folder / 'result.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        if not exhausted and self.config.get('必须采满目标数量', False):
            raise RuntimeError(f'{note}，已确认新增{gained}份。')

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
        current = self.read_position()
        self.prepare_input()
        for _ in range(24):
            if self.defend_if_needed():
                current = self.read_position()
            self.send_key('w', down_time=.08, after_sleep=.35)
            if self.leave_wall_if_climbing():
                raise RuntimeError('飞行转向时进入攀爬，已下墙并停止本段移动。')
            desired = degrees(atan2(target.y - current.y, target.x - current.x)) % 360
            difference = (desired - self.heading(self.frame) + 180) % 360 - 180
            if abs(difference) <= 15:
                return self.read_position()
            self.turn_camera(max(-100, min(100, difference / .1)))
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
            if distance <= 30:
                return current
            if index == 3 or distance > 150:
                raise RuntimeError('目标矿点超出已验证的飞行范围，已停止。')
            current = self.align_flight_heading(target)
            distance = hypot(target.x - current.x, target.y - current.y)
            if distance <= 30:
                return current
            previous_distance = distance
            self.flight_hop(min(1.3, max(.2, (distance - 15) / 40)))

    def return_to_safe_beacon(self):
        self.leave_overlays()
        self.prepare_input()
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
            if getattr(self, '_native_tracking', False):
                self.run_resource_tracker()
                failed = False
                return
            counter = ScarletthornReceipts()
            inventory_before = getattr(self, '_last_inventory_count', None) if self._tracked_target is not None else None
            if self._tracked_target is not None and type(inventory_before) is not int:
                raise RuntimeError('未能确认采集前的红针晶簇库存，已停止。')
            if inventory_before is not None:
                (Path(self.artifact_directory) / 'inventory-before.json').write_text(
                    json.dumps({'scarletthorn': inventory_before}), encoding='utf-8')
            self.info_set('已确认红针晶簇', 0)
            target = self._tracked_target or Point(886, 713)
            # The cart marks an area, not an individual deposit. Reuse the same
            # recorded coastal envelope used by retry recovery, then visit its
            # verified ore coordinates instead of chasing a shifted cart center.
            known_enrichment = self._tracked_target and hypot(target.x - 1208, target.y - 966) <= 45
            if known_enrichment:
                self._safe_beacon = (Point(1128, 975), ('小型信标', '荒石高地'))
                target = Point(1224, 950)
                current = self.fly_to_reference(target, tolerance=3)
            else:
                current = self.walk_to_reference(target, tolerance=18)
            self._visual_target = target
            self.select_mining_character()
            folder = Path(self.artifact_directory)
            expected = 1 if self._tracked_target else 2
            if known_enrichment:
                expected = 3
            mining_error = None
            try:
                self.find_and_approach_ore(target, position=current)
                self.next_frame()
                cv2.imwrite(str(folder / 'arrival-world.png'), self.frame)
                (folder / 'arrival.json').write_text(json.dumps(
                    {'coarse_position_before_search': [current.x, current.y],
                     'target': [target.x, target.y]}), encoding='utf-8')
                self.select_mining_character()
                self.gather_visible_region(counter, expected, target)
            except MiningResultUnconfirmed as error:
                if inventory_before is None:
                    raise
                mining_error = error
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
            inventory_after = None
            confirmed = counter.total
            required = expected if getattr(self, 'config', {}).get('必须采满目标数量', False) else 0
            if inventory_before is not None:
                self.info_set('当前步骤', '核对采集后的红针晶簇库存')
                inventory_after = self.open_scarletthorn_tracking_from_bag(open_tracking=False)
                (folder / 'inventory-result.json').write_text(json.dumps({
                    'before': inventory_before, 'after': inventory_after,
                    'increase': inventory_after - inventory_before,
                    'expected': expected, 'receipt_confirmed': counter.total,
                    'target_met': inventory_after - inventory_before >= expected,
                    'required': required,
                }), encoding='utf-8')
                self.info_set('已确认红针晶簇', max(0, inventory_after - inventory_before))
                try:
                    confirmed = inventory_gain(inventory_before, inventory_after, required)
                except RuntimeError as error:
                    if mining_error is not None:
                        raise error from mining_error
                    raise
            if self._safe_beacon is not None:
                self._return_attempted = True
                self.return_to_safe_beacon()
            self.info_set('当前步骤', f'本轮结束，实际新增{confirmed}份红针晶簇'
                          if confirmed else '本轮搜索结束，未确认新增红针晶簇（0份）')
            (folder / 'result.json').write_text(json.dumps(
                {'confirmed_scarletthorn': confirmed, 'receipt_confirmed': counter.total,
                 'inventory_before': inventory_before, 'inventory_after': inventory_after,
                 'status': 'collected' if confirmed else 'no_new_material',
                 'full_batch': confirmed >= expected,
                 'search_note': str(mining_error) if mining_error else None,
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
