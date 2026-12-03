"""Use the game's selected resource panel, independent of terrain and map zoom.

Call immediately after opening the known Scarletthorn material's source. Notices
do not name the material; the caller owns that source/tracking context. An absent
marker, button, or notice never establishes resource depletion.
"""

from dataclasses import dataclass, replace
from math import atan2, degrees, hypot, isfinite
from time import monotonic
from typing import Callable, Literal

import cv2
import numpy as np
from ok import Box


Status = Literal['travel_available', 'already_tracked', 'exhausted',
                 'refresh_pending', 'unrecognized', 'arrived']

# Public extraction of the actual client localization, not an official code repo.
# Keys and exact text were checked at this immutable commit. The explored-range
# error below is deliberately NOT evidence of depletion.
LOCALIZATION_SOURCE = (
    'https://github.com/Arikatsu/WutheringWaves_Data/blob/'
    'a96f6c6e87717d528a340de37374d9fc5a5ba563/'
    'Textmaps/zh-Hans/multi_text/MultiText.json'
)
NOTICE_STRINGS = {
    'SearchNextRichArea': '当前区域采集完成，已追踪下一区域',
    'AllRichAreaClear': '当前无该种类资源富集区域，请等待明日刷新',
}
EXPLORED_RANGE_ONLY = '当前已探索范围无富集区域，请继续探索'  # ErrorCode_900073_Text

_TITLE_TEXT = '红针晶簇富集区域'
_PANEL = Box(1280, 0, 640, 1080)
_TITLE = Box(1280, 0, 640, 250)
_BUTTONS = Box(1280, 800, 640, 280)
# Central notification/dialog area, excluding account watermarks and HUD corners.
# This is a UI region only; it carries no geography or prerecorded map features.
_NOTICE = Box(180, 140, 1560, 700)
_DIALOG = Box(250, 230, 1420, 680)
_PROMPTS = ('是否快速旅行至附近信标并追踪目标',
            '当前位置更接近目标点，是否确认使用快速旅行')


@dataclass(frozen=True)
class Selection:
    status: Status
    evidence: tuple[str, ...] = ()
    travel_button: Box | None = None
    reason: str = ''
    nearby_bearing: float | None = None


def _reference(frame):
    if (frame is None or len(frame.shape) != 3 or frame.shape[2] != 3
            or frame.shape[1] < 1280 or frame.shape[0] < 720
            or abs(frame.shape[1] / frame.shape[0] - 16 / 9) > .005):
        raise RuntimeError('追踪界面截图尺寸无效，无法可靠识别。')
    return (frame if frame.shape[:2] == (1080, 1920)
            else cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_CUBIC))


def read_map_player_arrow(frame) -> tuple[float, float] | None:
    """Read one large-map UI arrow, in 1920 reference pixels, without input.

    Geometry and pale/bright color checks preserve the previously verified
    ``tracked_flight.read_map_relative`` detector; yellow terrain is insufficient.
    """
    reference = _reference(frame)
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
    return players[0] if len(players) == 1 else None


def _text(box):
    return ''.join(str(box.name).split()).replace(',', '，')


def _inside(box, bounds):
    return (all(isfinite(value) for value in (box.x, box.y, box.width, box.height))
            and box.width > 0 and box.height > 0
            and bounds.x <= box.x and bounds.y <= box.y
            and box.x + box.width <= bounds.x + bounds.width
            and box.y + box.height <= bounds.y + bounds.height)


def _notice_from_frame(task, reference):
    text = ''.join(_text(box) for box in task.ocr(frame=reference, box=_NOTICE)
                   if _inside(box, _NOTICE))
    advanced = NOTICE_STRINGS['SearchNextRichArea'] in text
    cleared = NOTICE_STRINGS['AllRichAreaClear'] in text
    # Contradictory observations do not establish a state.
    if advanced == cleared:
        return None
    return 'advanced' if advanced else 'refresh_pending'


def read_tracking_notice(task, frame=None) -> Literal['advanced', 'refresh_pending'] | None:
    """Read only exact client notices in a central ROI, never infer from absence.

    The caller must bind this generic resource notice to the active source. This
    function neither clicks nor decides whether material targets were fulfilled.
    """
    return _notice_from_frame(task, _reference(task.frame if frame is None else frame))


def inspect_selected_resource(task, frame=None) -> Selection:
    """Inspect a known source's selected panel or explicit all-areas-clear toast.

    ``exhausted`` is reserved for a future separately verified permanent-depletion
    signal. The client signal available today explicitly says to wait for refresh
    and is therefore ``refresh_pending``. Unknown always remains unrecognized.
    """
    reference = _reference(task.frame if frame is None else frame)
    boxes = task.ocr(frame=reference, box=_PANEL)
    titles = [box for box in boxes if _inside(box, _TITLE)
              and _text(box).endswith('富集区域')]
    title_ok = len(titles) == 1 and _text(titles[0]) == _TITLE_TEXT
    if titles and not title_ok:
        return Selection('unrecognized', reason='选中来源不是唯一的红针晶簇富集区域。')

    notice = _notice_from_frame(task, reference)
    if notice == 'refresh_pending':
        return Selection('refresh_pending', (NOTICE_STRINGS['AllRichAreaClear'],))
    if not title_ok:
        return Selection('unrecognized', reason='尚未确认红针晶簇富集区域标题。')

    travel = [box for box in boxes if _inside(box, _BUTTONS) and _text(box) == '前往']
    if len(travel) == 1:
        return Selection('travel_available', (_TITLE_TEXT, '前往'), travel[0])
    if len(travel) > 1:
        return Selection('unrecognized', (_TITLE_TEXT,), reason='前往按钮识别不唯一。')
    tracked = [box for box in boxes if _inside(box, _BUTTONS)
               and _text(box) in ('已追踪', '取消追踪')]
    if len(tracked) == 1:
        return Selection('already_tracked', (_TITLE_TEXT, _text(tracked[0])))
    return Selection('unrecognized', (_TITLE_TEXT,), reason='未确认前往按钮或已追踪状态。')


def _click(task, box):
    if not _inside(box, Box(0, 0, 1920, 1080)):
        raise RuntimeError('追踪按钮超出画面，已停止。')
    task.prepare_input()
    task.click_relative((box.x + box.width / 2) / 1920,
                        (box.y + box.height / 2) / 1080, after_sleep=.7)


def _try_nearby_tracking(task, frame, selection):
    """Use only a known source's current map; never open or pan another map."""
    if not selection.evidence or selection.evidence[0] != _TITLE_TEXT:
        return None
    player = read_map_player_arrow(frame)
    if player is None:
        return None
    boxes = task.ocr(frame=_reference(frame), box=_PANEL)
    controls = [box for box in boxes if _inside(box, _BUTTONS)
                and _text(box) in ('追踪', '取消追踪')]
    if len(controls) != 1:
        return None
    from .route_task import find_tracking_marker
    cart = find_tracking_marker(task, frame=frame)
    if cart is None:
        return None
    dx = cart.x + cart.width / 2 - player[0]
    dy = cart.y + cart.height / 2 - player[1]
    if hypot(dx, dy) > 120:
        return None
    if _text(controls[0]) == '追踪':
        _click(task, controls[0])
    return Selection('already_tracked', (_TITLE_TEXT, '近区直接追踪', _text(controls[0])),
                     nearby_bearing=degrees(atan2(dy, dx)) % 360)


def _track_from_here(task, deadline=None):
    from .minimap_tracking import MinimapTrackingError, read_minimap_tracking

    deadline = monotonic() + 45 if deadline is None else deadline
    world_reads = 0
    for _ in range(226):
        if monotonic() >= deadline:
            break
        task.next_frame()
        if task.in_team_and_world():
            try:
                read_minimap_tracking(task, task.frame)
            except MinimapTrackingError as error:
                if error.__cause__ is not None:
                    raise  # Invalid capture/templates are not uncertain pixels.
                world_reads = 0  # Uncertain pixels do not establish arrival.
            else:
                world_reads += 1
                if world_reads >= 2:
                    # Valid arrow/cart observations establish the HUD. Player
                    # or camera movement need not leave their pixels unchanged.
                    return Selection('arrived', (_TITLE_TEXT, '从当前位置追踪', '大世界两帧矿车识别'))
        else:
            world_reads = 0
        boxes = task.ocr(frame=_reference(task.frame), box=_PANEL)
        titles = [_text(box) for box in boxes if _inside(box, _TITLE)
                  and _text(box).endswith('富集区域')]
        if titles == [_TITLE_TEXT]:
            controls = [box for box in boxes if _inside(box, _BUTTONS)
                        and _text(box) in ('追踪', '已追踪', '取消追踪', '停止追踪')]
            if len(controls) == 1:
                if _text(controls[0]) == '追踪':
                    _click(task, controls[0])
                return Selection('already_tracked', (_TITLE_TEXT, '从当前位置追踪'))
        remaining = deadline - monotonic()
        if remaining > 0:
            task.sleep(min(.2, remaining))
    raise RuntimeError('等待云游戏转场后仍未能确认红针追踪按钮或大世界矿车，已停止。')


def travel_selected_resource(task, reopen_source: Callable[[], object] | None = None) -> Selection:
    """Travel through verified controls, optionally reopening the source once.

    The verified source owns one 45-second transition budget, including loading
    and temporary overlays. ``already_tracked`` does not claim world arrival. A
    caller can close verified overlays itself. Only ``arrived`` confirms world.
    Disabled-task and other input/OCR exceptions propagate without conversion.
    """
    frame = task.frame
    selection = inspect_selected_resource(task, frame=frame)
    nearby = _try_nearby_tracking(task, frame, selection)
    if nearby is not None:
        return nearby
    if selection.status == 'unrecognized' and reopen_source is not None:
        reopen_source()
        task.next_frame()
        frame = task.frame
        selection = inspect_selected_resource(task, frame=frame)
        nearby = _try_nearby_tracking(task, frame, selection)
        if nearby is not None:
            return nearby
    if selection.status in ('already_tracked', 'exhausted', 'refresh_pending'):
        return selection
    if selection.status != 'travel_available':
        raise RuntimeError(f'无法确认红针晶簇追踪来源，未执行前往。{selection.reason}')
    deadline = monotonic() + 45
    _click(task, selection.travel_button)

    confirmations = 0
    for _ in range(226):
        if monotonic() >= deadline:
            break
        task.next_frame()
        if task.in_team_and_world():
            # The source/forward action was already verified. World confirms
            # handoff to navigation, not arrival at an individual ore node.
            return replace(selection, status='arrived', travel_button=None)
        reference = _reference(task.frame)
        boxes = task.ocr(frame=reference, box=_DIALOG)
        text = ''.join(_text(box) for box in boxes if _inside(box, _DIALOG))
        if _PROMPTS[1] in text:
            cancel = [box for box in boxes if _inside(box, _DIALOG) and _text(box) == '取消']
            if len(cancel) != 1:
                raise RuntimeError('当前位置更近，但无法确认取消快速旅行的按钮。')
            _click(task, cancel[0])
            return _track_from_here(task, deadline)
        if _PROMPTS[0] in text:
            if confirmations:
                # The accepted prompt can remain on a stale cloud frame. Never
                # click its coordinates again while a different dialog loads.
                remaining = deadline - monotonic()
                if remaining > 0:
                    task.sleep(min(.25, remaining))
                continue
            buttons = [box for box in boxes if _inside(box, _DIALOG) and _text(box) == '确认']
            if len(buttons) != 1:
                raise RuntimeError('快速旅行确认按钮识别不唯一，已停止。')
            _click(task, buttons[0])
            confirmations += 1
        else:
            remaining = deadline - monotonic()
            if remaining > 0:
                task.sleep(min(.25, remaining))
    raise RuntimeError('快速旅行转场等待结束，仍未能确认返回带红针追踪的大世界，已停止。')
