"""Use the game's selected resource panel, independent of terrain and map zoom.

Call immediately after opening the known Scarletthorn material's source. Notices
do not name the material; the caller owns that source/tracking context. An absent
marker, button, or notice never establishes resource depletion.
"""

from dataclasses import dataclass, replace
from math import hypot, isfinite
from typing import Callable, Literal

import cv2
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


def _reference(frame):
    if (frame is None or len(frame.shape) != 3 or frame.shape[2] != 3
            or frame.shape[1] < 1280 or frame.shape[0] < 720
            or abs(frame.shape[1] / frame.shape[0] - 16 / 9) > .005):
        raise RuntimeError('追踪界面截图尺寸无效，无法可靠识别。')
    return (frame if frame.shape[:2] == (1080, 1920)
            else cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_CUBIC))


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


def _track_from_here(task):
    from .minimap_tracking import MinimapTrackingError, read_minimap_tracking

    previous = None
    for _ in range(5):
        task.next_frame()
        if task.in_team_and_world():
            try:
                current = read_minimap_tracking(task, task.frame)
            except MinimapTrackingError as error:
                if error.__cause__ is not None:
                    raise  # Invalid capture/templates are not uncertain pixels.
                previous = None  # Uncertain pixels do not establish arrival.
            else:
                if (previous is not None and hypot(current.cart[0] - previous.cart[0],
                                                   current.cart[1] - previous.cart[1]) <= 8):
                    return Selection('arrived', (_TITLE_TEXT, '从当前位置追踪', '大世界两帧稳定矿车'))
                previous = current
        else:
            previous = None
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
        task.sleep(.2)
    raise RuntimeError('取消绕远传送后，未能确认红针追踪按钮。')


def travel_selected_resource(task, reopen_source: Callable[[], object] | None = None) -> Selection:
    """Travel through verified controls, optionally reopening the source once.

    ``already_tracked`` returns without claiming arrival or leaving the map. A
    caller can close verified overlays itself. Only ``arrived`` confirms world.
    Disabled-task and other input/OCR exceptions propagate without conversion.
    """
    selection = inspect_selected_resource(task)
    if selection.status == 'unrecognized' and reopen_source is not None:
        reopen_source()
        task.next_frame()
        selection = inspect_selected_resource(task)
    if selection.status in ('already_tracked', 'exhausted', 'refresh_pending'):
        return selection
    if selection.status != 'travel_available':
        raise RuntimeError(f'无法确认红针晶簇追踪来源，未执行前往。{selection.reason}')
    _click(task, selection.travel_button)

    confirmations = 0
    for attempt in range(8):
        task.next_frame()
        if task.in_team_and_world():
            break
        reference = _reference(task.frame)
        boxes = task.ocr(frame=reference, box=_DIALOG)
        text = ''.join(_text(box) for box in boxes if _inside(box, _DIALOG))
        if _PROMPTS[1] in text:
            cancel = [box for box in boxes if _inside(box, _DIALOG) and _text(box) == '取消']
            if len(cancel) != 1:
                raise RuntimeError('当前位置更近，但无法确认取消快速旅行的按钮。')
            _click(task, cancel[0])
            return _track_from_here(task)
        if _PROMPTS[0] in text:
            buttons = [box for box in boxes if _inside(box, _DIALOG) and _text(box) == '确认']
            if len(buttons) != 1 or confirmations >= 2:
                raise RuntimeError('快速旅行确认界面识别不唯一或反复出现，已停止。')
            _click(task, buttons[0])
            confirmations += 1
        elif attempt < 7:
            task.sleep(.25)
    if task.wait_in_team_and_world(time_out=45) is not True:
        raise RuntimeError('快速旅行后未能确认返回大世界，已停止。')
    return replace(selection, status='arrived', travel_button=None)
