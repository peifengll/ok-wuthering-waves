"""Conservative visible-crystal candidates for the recorded Scarletthorn coast.

This is a near-range confirmation aid for pale pink crystals against the coast's
blue rock, not a general ore detector. Empty results also mean uncertain,
occluded, off-screen, or unsupported lighting; they do not prove depletion.
"""

import cv2
import numpy as np
from ok import Box


def find_visible_ore(frame) -> list[Box]:
    """Return candidate boxes in the input frame's pixel coordinate space.

    Only 16:9 uint8 BGR captures at least 1280x720 are supported. A common
    1280x720 working image keeps color/geometry thresholds resolution-independent.
    HUD areas and the lower combat-effect area are deliberately excluded, so an
    ore in those areas requires a different camera view before confirmation.
    """
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3
            or frame.dtype != np.uint8):
        raise ValueError('Visible ore confirmation requires a uint8 BGR capture')
    height, width = frame.shape[:2]
    if width < 1280 or height < 720 or width * 9 != height * 16:
        raise ValueError('Visible ore confirmation requires a 16:9 capture of at least 1280x720')
    image = frame if (width, height) == (1280, 720) else cv2.resize(
        frame, (1280, 720), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(hsv, (0, 55, 145), (17, 220, 255))
    # Exclude minimap/top HUD, portraits, pickup toast and combat buttons.
    pink[:160] = 0
    pink[580:] = 0
    pink[:, :90] = 0
    pink[:, 1200:] = 0
    pink[:385, 1140:] = 0
    # Join adjacent bright crystal facets, keeping separate nearby deposits.
    clusters = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(clusters)
    candidates = []
    scale = width / 1280
    for x, y, w, h, _ in stats[1:]:
        if not (25 <= w <= 250 and 35 <= h <= 290):
            continue
        if cv2.countNonZero(pink[y:y + h, x:x + w]) < 250:
            continue
        context = hsv[max(0, y - 20):min(720, y + h + 20),
                      max(0, x - 20):min(1280, x + w + 20)]
        cool_rock = ((context[:, :, 0] >= 85) & (context[:, :, 0] <= 125)
                     & (context[:, :, 2] < 170))
        # Reject warm pink flowers and pale clothing without the recorded rock
        # background. This intentionally rejects other environments.
        if np.mean(cool_rock) < 0.40:
            continue
        candidates.append(Box(x * scale, y * scale, w * scale, h * scale,
                              name='scarletthorn_visible_candidate'))
    return candidates
