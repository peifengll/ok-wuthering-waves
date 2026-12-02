"""Register the route map to its canonical terrain, including map zoom changes.

All screen coordinates use normalized 1920x1080 pixels, including when the
input capture is 1280x720. This module never starts a task or sends input.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .map_vision import _reference_frame


_REFERENCE = Path(__file__).resolve().parents[3] / 'assets/gathering/coast-map-reference.png'


def _terrain_features(frame):
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    mask[108:1000, 96:1280] = 255
    # Exclude fixed UI shared with other screens, including the left map control.
    mask[108:280, 96:500] = 0
    mask[440:660, 96:280] = 0
    mask[900:1000, 96:450] = 0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.SIFT_create(nfeatures=5000).detectAndCompute(gray, mask)


@lru_cache(maxsize=1)
def _source_features():
    reference = cv2.imread(str(_REFERENCE))
    if reference is None or reference.shape != (1080, 1920, 3):
        raise RuntimeError('地图配准参考图缺失或尺寸不正确，已停止定位。')
    return _terrain_features(reference)


@dataclass(frozen=True)
class MapRegistration:
    _matrix: np.ndarray
    _inverse: np.ndarray
    scale: float
    inlier_count: int
    inlier_ratio: float
    residual: float
    residual_p95: float

    @staticmethod
    def _transform(matrix, point):
        point = np.asarray(point, dtype=np.float64)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError('地图坐标必须是两个有限数值。')
        transformed = matrix[:, :2] @ point + matrix[:, 2]
        return float(transformed[0]), float(transformed[1])

    def to_reference(self, point):
        """Convert normalized screen pixels to the route's canonical pixels."""
        return self._transform(self._inverse, point)

    def to_screen(self, point):
        """Convert canonical pixels to normalized 1920x1080 screen pixels."""
        return self._transform(self._matrix, point)


def register_map(frame) -> MapRegistration:
    """Require widespread, consistent terrain matches before returning a map."""
    try:
        frame = _reference_frame(frame)
    except RuntimeError as error:
        raise RuntimeError('地图配准需要至少1280×720的16:9彩色画面。') from error
    try:
        source_keys, source_descriptors = _source_features()
        target_keys, target_descriptors = _terrain_features(frame)
        if source_descriptors is None or target_descriptors is None or len(target_keys) < 30:
            raise RuntimeError('地图地形特征不足，无法可靠配准，已停止定位。')
        pairs = cv2.BFMatcher().knnMatch(source_descriptors, target_descriptors, k=2)
        matches = [pair[0] for pair in pairs
                   if len(pair) == 2 and pair[0].distance < .65 * pair[1].distance]
        if len(matches) < 30:
            raise RuntimeError('地图有效地形匹配不足，已停止定位。')
        source = np.float32([source_keys[match.queryIdx].pt for match in matches])
        target = np.float32([target_keys[match.trainIdx].pt for match in matches])
        matrix, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=2,
            maxIters=3000, confidence=.995)
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            raise RuntimeError('地图地形变换无法确认，已停止定位。')
        inliers = inliers.ravel().astype(bool)
        count, ratio = int(inliers.sum()), float(inliers.mean())
        if count < 30 or ratio < .4:
            raise RuntimeError('地图一致地形匹配不足，已停止定位。')
        # A small repeated icon or narrow road fragment cannot establish the map.
        span = np.ptp(source[inliers], axis=0)
        area = cv2.contourArea(cv2.convexHull(source[inliers]))
        if min(span) < 200 or area < 20000:
            raise RuntimeError('地图匹配地形范围过小，已停止定位。')
        scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        rotation = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
        if not .7 <= scale <= 1.4 or abs(rotation) > 2:
            raise RuntimeError('地图缩放或旋转超出已验证范围，已停止定位。')
        errors = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)[inliers]
        median, p95 = (float(value) for value in np.quantile(errors, [.5, .95]))
        if median > 2 or p95 > 5:
            raise RuntimeError('地图配准残差过大，已停止定位。')
        return MapRegistration(matrix, cv2.invertAffineTransform(matrix), scale,
                               count, ratio, median, p95)
    except cv2.error as error:
        raise RuntimeError('地图图像配准失败，已停止定位。') from error
