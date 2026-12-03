"""Visual localization at the Scarletthorn route's calibrated map scale."""

import cv2
from ok import Box


_ANCHOR_NAME = 'scarletthorn_map_anchor'
_ANCHOR_THRESHOLD = 0.85
_MAP_ROI = (96, 108, 1728, 918)  # Keep map controls and the top HUD outside the search.


def _reference_frame(frame):
    """Keep matching and arrow geometry in one 1920x1080 coordinate space."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise RuntimeError('Scarletthorn map localization requires a 16:9 BGR capture of at least 1280x720')
    height, width = frame.shape[:2]
    if width < 1280 or height < 720 or width * 9 != height * 16:
        raise RuntimeError('Scarletthorn map localization requires a 16:9 BGR capture of at least 1280x720')
    if (width, height) == (1920, 1080):
        return frame
    # Cubic interpolation preserves the low-resolution arrow's triangular hull.
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_CUBIC)


def find_route_anchor(task, frame) -> Box | None:
    """Find route terrain in reference pixels, or return None for another map."""
    frame = _reference_frame(frame)
    anchor = task.find_one(_ANCHOR_NAME, threshold=_ANCHOR_THRESHOLD,
                           frame=frame, box=Box(*_MAP_ROI, name='scarletthorn_map_search'))
    return anchor if anchor is not None and anchor.confidence >= _ANCHOR_THRESHOLD else None
