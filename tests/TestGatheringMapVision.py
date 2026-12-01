from pathlib import Path
import unittest

import cv2

from ok.feature.FeatureSet import FeatureSet
from src.task.gathering.map_vision import _reference_frame, find_route_anchor


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/images/gathering'
# These complete local game captures need a privacy review before publication.
START = ROOT / 'ok_templates/scarletthorn-map-start.png'


class FeatureTask:
    """Use the real exported assets and matcher without starting a runtime."""

    def __init__(self):
        self.features = FeatureSet(False, None, 0.002, 0.002,
                                   template_folder=str(ROOT / 'assets/templates'))

    def find_one(self, name, *, frame, **kwargs):
        matches = self.features.find_one_feature(frame, name, limit=1, **kwargs)
        return matches[0] if matches else None


class TestGatheringMapVision(unittest.TestCase):
    def setUp(self):
        self.task = FeatureTask()

    def frame(self, path):
        frame = cv2.imread(str(path))
        self.assertIsNotNone(frame, f'Missing full screenshot fixture: {path}')
        return frame

    def test_anchor_matches_original_screenshot(self):
        anchor = find_route_anchor(self.task, self.frame(START))

        self.assertIsNotNone(anchor)
        self.assertGreaterEqual(anchor.confidence, 0.85)
        self.assertEqual((805, 640, 200, 150), (anchor.x, anchor.y, anchor.width, anchor.height))

    def test_anchor_matches_independent_panned_screenshot(self):
        anchor = find_route_anchor(self.task, self.frame(FIXTURES / 'scarletthorn-map-shifted.png'))

        self.assertIsNotNone(anchor)
        self.assertGreaterEqual(anchor.confidence, 0.85)
        self.assertAlmostEqual(413, anchor.x, delta=2)
        self.assertAlmostEqual(472, anchor.y, delta=2)

    def test_anchor_matches_real_720_captures_at_the_existing_threshold(self):
        for name in ('scarletthorn-map-720.png', 'scarletthorn-map-720-minimized.png'):
            with self.subTest(screenshot=name):
                frame = self.frame(FIXTURES / name)
                self.assertEqual((720, 1280, 3), frame.shape)

                anchor = find_route_anchor(self.task, frame)

                self.assertIsNotNone(anchor)
                self.assertGreaterEqual(anchor.confidence, 0.85)
                self.assertAlmostEqual(818, anchor.x, delta=2)
                self.assertAlmostEqual(655, anchor.y, delta=2)

    def test_uncalibrated_capture_size_is_rejected(self):
        for size in ((960, 540), (1278, 720), (1280, 800), (1920, 1200)):
            with self.subTest(size=size):
                frame = cv2.resize(self.frame(START), size)

                with self.assertRaisesRegex(RuntimeError, 'capture'):
                    find_route_anchor(self.task, frame)

    def test_world_screenshots_do_not_match_the_route_anchor(self):
        for name in ('scarletthorn-world.png', 'scarletthorn-world-720.png'):
            with self.subTest(screenshot=name):
                self.assertIsNone(find_route_anchor(self.task, self.frame(FIXTURES / name)))

    def test_normalization_preserves_original_720_capture(self):
        frame = self.frame(FIXTURES / 'scarletthorn-map-720.png')
        before = frame.copy()
        reference = _reference_frame(frame)
        self.assertEqual((1080, 1920, 3), reference.shape)
        self.assertTrue((frame == before).all())
        full_size = self.frame(START)
        self.assertIs(full_size, _reference_frame(full_size))

    def test_missing_or_non_bgr_captures_are_rejected(self):
        frame = self.frame(START)
        for invalid in (None, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), frame[:, :, :2]):
            with self.assertRaisesRegex(RuntimeError, 'capture'):
                find_route_anchor(self.task, invalid)


if __name__ == '__main__':
    unittest.main()
