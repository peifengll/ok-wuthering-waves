"""Compare two selected Scarletthorn areas without fixed map/world coordinates.

The caller must verify the map detail title and unique selected basket first.
Signatures neither prove that an area is empty nor authorize travel. A changed
image/hash, missing marker, or failed terrain match is always inconclusive.
"""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .map_registration import _terrain_features
from .map_vision import _reference_frame


AreaRelation = Literal['same', 'different', 'unknown']


@dataclass(frozen=True, eq=False)
class AreaSignature:
    marker_center: tuple[float, float]
    region_label: str
    _points: np.ndarray
    _descriptors: np.ndarray


def _spread(points):
    return (len(points) >= 30 and min(np.ptp(points, axis=0)) >= 200
            and cv2.contourArea(cv2.convexHull(points)) >= 20000)


def capture_area_signature(frame, marker_center, *, map_title,
                           region_label='') -> AreaSignature | None:
    """Capture verified map terrain, or None when evidence is insufficient.

    marker_center is in normalized 1920x1080 screen pixels, even for 720 input.
    map_title must be the confirmed detail title. region_label, when supplied,
    must be the reliable full location subtitle (e.g. 瑝珑-荒石高地), not the
    player's current location. UI coordinates only bound terrain extraction;
    no geographic anchor/reference image or map-centering assumption is used.
    """
    if map_title != '红针晶簇富集区域' or not isinstance(frame, np.ndarray):
        return None
    if frame.dtype != np.uint8:
        return None
    try:
        center = np.asarray(marker_center, dtype=np.float64)
        if center.shape != (2,) or not np.isfinite(center).all():
            return None
        if not (96 <= center[0] < 1280 and 108 <= center[1] < 1000):
            return None
        reference = _reference_frame(frame)
        keys, descriptors = _terrain_features(reference)
        if descriptors is None:
            return None
        points = np.float32([key.pt for key in keys])
        # Ignore the basket/ring and moving player around it. Match terrain,
        # rather than giving the same UI icon a geographical identity.
        keep = np.linalg.norm(points - center, axis=1) > 150
        points, descriptors = points[keep].copy(), descriptors[keep].copy()
        if not _spread(points):
            return None
        points.setflags(write=False)
        descriptors.setflags(write=False)
        label = ''.join(region_label.split()) if isinstance(region_label, str) else ''
        return AreaSignature(tuple(float(value) for value in center), label,
                             points, descriptors)
    except (RuntimeError, ValueError, TypeError, cv2.error):
        return None


def compare_area_signatures(before, after) -> AreaRelation:
    """Return same/different only with location or registered-terrain evidence.

    Nonoverlapping maps remain unknown. On matching terrain the selected marker
    must agree within 8 reference pixels for same, or move at least 30 pixels
    for different; the uncertainty band prevents localization noise becoming a
    new area. Different verified full region subtitles also establish different.
    """
    if not isinstance(before, AreaSignature) or not isinstance(after, AreaSignature):
        return 'unknown'
    if before.region_label and after.region_label and before.region_label != after.region_label:
        return 'different'
    try:
        pairs = cv2.BFMatcher().knnMatch(before._descriptors, after._descriptors, k=2)
        matches = [pair[0] for pair in pairs
                   if len(pair) == 2 and pair[0].distance < .65 * pair[1].distance]
        if len(matches) < 30:
            return 'unknown'
        source = np.float32([before._points[match.queryIdx] for match in matches])
        target = np.float32([after._points[match.trainIdx] for match in matches])
        matrix, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=2,
            maxIters=3000, confidence=.995)
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            return 'unknown'
        inliers = inliers.ravel().astype(bool)
        if inliers.mean() < .4 or not _spread(source[inliers]) or not _spread(target[inliers]):
            return 'unknown'
        scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        rotation = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
        if not .7 <= scale <= 1.4 or abs(rotation) > 2:
            return 'unknown'
        errors = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)[inliers]
        if np.median(errors) > 2 or np.quantile(errors, .95) > 5:
            return 'unknown'
        predicted = matrix[:, :2] @ before.marker_center + matrix[:, 2]
        # Express displacement in the earlier map's pixels, independent of zoom.
        distance = float(np.linalg.norm(predicted - after.marker_center) / scale)
        return 'same' if distance <= 8 else 'different' if distance >= 30 else 'unknown'
    except cv2.error:
        return 'unknown'
