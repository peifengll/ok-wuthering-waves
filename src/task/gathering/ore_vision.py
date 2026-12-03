"""Conservative visible-crystal candidates for the recorded Scarletthorn coast.

This is a near-range confirmation aid for pale pink crystals against the coast's
blue or sunlit gray rock, not a general ore detector. Empty results also mean uncertain,
occluded, off-screen, or unsupported lighting; they do not prove depletion.
"""

import cv2
import numpy as np
from ok import Box


def _seated_near_crystals(image, hsv, scale):
    """Confirm several independent needles attached to one local black socket.

    This close-view branch can use the clear strip above the health bar. It
    measures real needle contours; it never enlarges a far candidate for attack.
    """
    allowed = np.full(hsv.shape[:2], 255, np.uint8)
    allowed[:160] = 0
    allowed[650:] = 0  # Health/team HUD and bottom combat effects remain masked.
    allowed[:, :90] = 0
    allowed[:, 1200:] = 0
    allowed[:385, 1140:] = 0
    allowed[580:, 940:] = 0  # Right-side skills, including their key labels.
    raw = cv2.inRange(hsv, (145, 30, 85), (179, 140, 230))
    pink = raw & allowed
    crossing = (pink > 0) & (cv2.dilate(raw & ~allowed, np.ones((3, 3), np.uint8)) > 0)
    contours, _ = cv2.findContours(pink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    needles = []
    for contour in contours:
        area = cv2.contourArea(contour)
        rectangle = cv2.minAreaRect(contour)
        short, length = sorted(rectangle[1])
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if (area < 80 or length < 35 or short < 4 or length < 3 * short
                or hull_area == 0 or area / hull_area < .4):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [contour - np.array((x, y), np.int32)], -1, 255, -1)
        mask &= pink[y:y + h, x:x + w]
        if np.count_nonzero((mask > 0) & crossing[y:y + h, x:x + w]) >= 3:
            continue
        angle = (rectangle[2] + (90 if rectangle[1][0] < rectangle[1][1] else 0)) % 180
        needles.append(((x, y, w, h), mask, length, angle))
    black = np.uint8(hsv[:, :, 2] < 45) * 255 & allowed
    black = cv2.morphologyEx(black, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(black)
    result = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (30 <= w <= 220 and 35 <= h <= 240 and area >= 500 and area / (w * h) >= .3):
            continue
        contact = cv2.dilate(np.uint8(labels == label) * 255, np.ones((15, 15), np.uint8))
        seated = [needle for needle in needles if cv2.countNonZero(
            needle[1] & contact[needle[0][1]:needle[0][1] + needle[0][3],
                                needle[0][0]:needle[0][0] + needle[0][2]]) >= 8]
        if len(seated) < 3 or max(needle[2] for needle in seated) < 70:
            continue
        if max(abs((a[3] - b[3] + 90) % 180 - 90) for a in seated for b in seated) < 20:
            continue
        if sum(needle[0][1] + needle[0][3] / 2 < y + h / 2 for needle in seated) < 2:
            continue
        left = min(needle[0][0] for needle in seated)
        top = min(needle[0][1] for needle in seated)
        right = max(needle[0][0] + needle[0][2] for needle in seated)
        bottom = max(needle[0][1] + needle[0][3] for needle in seated)
        result.append(Box(left * scale, top * scale, (right - left) * scale,
                          (bottom - top) * scale, name='scarletthorn_visible_candidate'))
    return result


def _shadow_crystals(image, hsv, scale):
    """Read dim red-violet facets using their needles, cold cliff and dark base.

    Shadow shifts the recorded crystals across red's hue wrap and into violet.
    Small candidates keep their measured size: these permit approaching only,
    while the caller's separate near-range gate still controls attacks.
    """
    raw = cv2.inRange(hsv, (145, 30, 85), (179, 140, 230))
    allowed = np.full(raw.shape, 255, np.uint8)
    allowed[:110, 900:] = 0  # Top-right menus/currency; central cliff is unobstructed.
    allowed[:160, :300] = 0  # Minimap/quest and top-left menu controls.
    allowed[580:] = 0
    allowed[:, :90] = 0
    allowed[:, 1200:] = 0
    allowed[:385, 1140:] = 0
    pink = raw & allowed
    crossing = ((pink > 0) & (cv2.dilate(raw & ~allowed, np.ones((3, 3), np.uint8)) > 0))
    clusters = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(clusters)
    result = []
    for label, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if not (8 <= w <= 220 and 14 <= h <= 300 and h >= w):
            continue
        count = cv2.countNonZero(pink[y:y + h, x:x + w])
        small = w <= 45 and h <= 70
        if not small and (w < 25 or h < 70):
            continue
        density = count / (w * h)
        if count < (25 if small else 180) or density < (.10 if small else .20):
            continue
        contact = crossing[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == label)
        contact[1:-1, 1:-1] = False
        if np.count_nonzero(contact) >= 3:
            continue
        facets = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        if cv2.countNonZero(cv2.Canny(facets, 40, 80)) < (.12 if small else .08) * w * h:
            continue
        context = hsv[max(0, y - 10):min(720, y + h + 10),
                      max(0, x - 10):min(1280, x + w + 10)]
        cool = ((context[:, :, 0] >= 85) & (context[:, :, 0] <= 125)
                & (context[:, :, 2] < 170))
        base = hsv[y + int(h * .7):min(720, y + h + max(8, int(h * .3))),
                   max(0, x - 3):min(1280, x + w + 3)]
        dark = (base[:, :, 2] < 115) & (base[:, :, 1] < 140)
        if small:
            strict = density >= .18 and np.mean(cool) >= .75 and np.mean(dark) >= .33
            if not strict:
                # Thin distant needles leave much of their bounding box empty.
                # Require stronger positive evidence instead of accepting a
                # low-density pink mark on cold scenery: multiple facets seated
                # in the very dark center of a mineral socket.
                if count < 50 or np.mean(cool) < .80:
                    continue
                socket = hsv[y + int(h * .85):min(720, y + h + max(4, int(h * .15))),
                             x + int(w * .15):x + max(int(w * .85), int(w * .15) + 1)]
                if np.mean(socket[:, :, 2] < 65) < .45:
                    continue
                _, _, facets_stats, _ = cv2.connectedComponentsWithStats(pink[y:y + h, x:x + w])
                if np.count_nonzero(facets_stats[1:, cv2.CC_STAT_AREA] >= 3) < 2:
                    continue
        elif np.mean(cool) < .50 or np.mean(dark) < .45:
            continue
        result.append(Box(x * scale, y * scale, w * scale, h * scale,
                          name='scarletthorn_visible_candidate'))
    return result


def find_visible_ore(frame) -> list[Box]:
    """Return candidate boxes in the input frame's pixel coordinate space.

    Only 16:9 uint8 BGR captures at least 1280x720 are supported. A common
    1280x720 working image keeps color/geometry thresholds resolution-independent.
    HUD areas stay excluded. Independent close needles seated in a local black
    socket can use the unobstructed strip immediately above the health bar.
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
    for shadow in (_shadow_crystals(image, hsv, scale)
                   + _seated_near_crystals(image, hsv, scale)):
        def overlaps(existing):
            area = (max(0, min(existing.x + existing.width, shadow.x + shadow.width)
                        - max(existing.x, shadow.x))
                    * max(0, min(existing.y + existing.height, shadow.y + shadow.height)
                          - max(existing.y, shadow.y)))
            return area > .25 * min(existing.width * existing.height, shadow.width * shadow.height)
        if not any(overlaps(existing) for existing in candidates):
            candidates.append(shadow)
    return candidates
