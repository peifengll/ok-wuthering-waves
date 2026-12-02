"""Conservative visible-crystal candidates for the recorded Scarletthorn coast.

This is a near-range confirmation aid for pale pink crystals against the coast's
blue or sunlit gray rock, not a general ore detector. Empty results also mean uncertain,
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
    raw_pink = cv2.inRange(hsv, (0, 55, 145), (17, 220, 255))
    # Exclude minimap/top HUD, portraits, pickup toast and combat buttons.
    allowed = np.full(raw_pink.shape, 255, np.uint8)
    allowed[:160] = 0
    allowed[580:] = 0
    allowed[:, :90] = 0
    allowed[:, 1200:] = 0
    allowed[:385, 1140:] = 0
    pink = cv2.bitwise_and(raw_pink, allowed)
    outside = cv2.bitwise_and(raw_pink, cv2.bitwise_not(allowed))
    crossing = ((pink > 0)
                & (cv2.dilate(outside, np.ones((3, 3), np.uint8)) > 0))
    # Join adjacent bright crystal facets, keeping separate nearby deposits.
    clusters = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(clusters)
    candidates = []
    scale = width / 1280
    for label, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if not (25 <= w <= 250 and 35 <= h <= 290):
            continue
        pink_count = cv2.countNonZero(pink[y:y + h, x:x + w])
        if pink_count < 250:
            continue
        # A HUD cut can manufacture a compact shape from a broad warm field.
        # Reject a cut bounding edge only when the same color continues outside.
        # Internal notch contact alone must not discard a complete nearby ore.
        boundary_contact = crossing[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == label)
        boundary_contact[1:-1, 1:-1] = False
        if np.count_nonzero(boundary_contact) >= 3:
            continue
        # Sunset clouds can share the pink hue and sit above dark blue rock.
        # Require the observed crystal facets' internal edges, rather than a
        # tall box: genuine tilted deposits can be wider than they are high.
        facets = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        if cv2.countNonZero(cv2.Canny(facets, 50, 100)) < .05 * w * h:
            continue
        context = hsv[max(0, y - 20):min(720, y + h + 20),
                      max(0, x - 20):min(1280, x + w + 20)]
        cool_rock = ((context[:, :, 0] >= 85) & (context[:, :, 0] <= 125)
                     & (context[:, :, 2] < 170))
        base = hsv[y + int(h * .65):min(720, y + h + 55),
                   max(0, x - 8):min(1280, x + w + 8)]
        dark_base = (base[:, :, 2] < 115) & (base[:, :, 1] < 140)
        # The observed mineral base is dark in both lighting conditions. Distant
        # orange tree crowns can have blue scenery behind them, but lack this base.
        if np.mean(dark_base) < .45:
            continue
        if np.mean(cool_rock) < 0.40:
            # Daylight turns the coast rock gray. Gray context alone also fits
            # pale character clothing: require dense pink facets seated in a
            # dark mineral base, which the observed clothing/flower frames lack.
            gray_rock = ((context[:, :, 1] < 65) & (context[:, :, 2] >= 90)
                         & (context[:, :, 2] <= 240))
            if (np.mean(gray_rock) < .40 or pink_count / (w * h) < .13
                    or h < 1.8 * w):
                continue
        candidates.append(Box(x * scale, y * scale, w * scale, h * scale,
                              name='scarletthorn_visible_candidate'))
    return candidates
