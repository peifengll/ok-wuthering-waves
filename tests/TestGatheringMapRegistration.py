"""Real captures exercise map zoom correction without starting a runtime."""

import importlib
from pathlib import Path
import unittest

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/images/gathering'
SOURCE = ROOT / 'ok_templates/scarletthorn-map-start.png'


class TestGatheringMapRegistration(unittest.TestCase):
    def register(self, frame):
        # Missing functionality is a normal, explicit RED, not a collection error.
        try:
            module = importlib.import_module('src.task.gathering.map_registration')
        except ModuleNotFoundError as error:
            if error.name != 'src.task.gathering.map_registration':
                raise
            self.fail('Map registration is missing: implement register_map(frame).')
        return module.register_map(frame)

    def frame(self, path):
        frame = cv2.imread(str(path))
        self.assertIsNotNone(frame, f'Missing real screenshot fixture: {path}')
        return frame

    def assert_point(self, expected, actual, delta=1):
        self.assertAlmostEqual(expected[0], actual[0], delta=delta)
        self.assertAlmostEqual(expected[1], actual[1], delta=delta)

    def assert_quality(self, registration):
        self.assertGreaterEqual(registration.inlier_count, 30)
        self.assertGreaterEqual(registration.inlier_ratio, .4)
        self.assertLessEqual(registration.residual, 2)

    def test_source_coordinates_are_identity_and_round_trip(self):
        registration = self.register(self.frame(SOURCE))

        self.assertAlmostEqual(1, registration.scale, delta=.001)
        self.assert_quality(registration)
        for point in ((805, 640), (720, 810), (959, 540), (1224, 950)):
            with self.subTest(point=point):
                self.assert_point(point, registration.to_reference(point), delta=.2)
                self.assert_point(point, registration.to_screen(point), delta=.2)
                self.assert_point(point, registration.to_screen(
                    registration.to_reference(point)), delta=.01)

    def test_real_zoomed_beacon_corrects_the_24_pixel_translation_error(self):
        # Both independently captured maps show the same beacon. A fixed coast
        # translation incorrectly returns (1141.28, 982.36) for this player.
        for name in ('scarletthorn-map-zoomed-1080.png',
                     'scarletthorn-map-zoomed-second-1080.png'):
            with self.subTest(screenshot=name):
                registration = self.register(self.frame(FIXTURES / name))

                self.assertAlmostEqual(1.0749, registration.scale, delta=.003)
                self.assert_point((1116.8, 974),
                                  registration.to_reference((956.277, 537.357)))
                self.assert_point((956.277, 537.357),
                                  registration.to_screen((1116.8, 974)))
                self.assert_quality(registration)

    def test_720_input_keeps_screen_coordinates_in_the_1920_reference_space(self):
        frame = self.frame(FIXTURES / 'scarletthorn-map-zoomed-1080.png')
        smaller = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)

        registration = self.register(smaller)

        self.assertAlmostEqual(1.0749, registration.scale, delta=.003)
        self.assert_point((1116.8, 974),
                          registration.to_reference((956.277, 537.357)))
        self.assert_point((956.277, 537.357),
                          registration.to_screen((1116.8, 974)))
        self.assert_quality(registration)

    def test_existing_normal_and_panned_maps_keep_their_canonical_landmarks(self):
        # Screen landmark positions were measured independently from the source
        # road crop. They are normalized to 1920 even for native 720 captures.
        for name, screen in (
                ('scarletthorn-map-720.png', (818, 655)),
                ('scarletthorn-map-720-minimized.png', (818, 655)),
                ('scarletthorn-map-shifted.png', (413, 472))):
            with self.subTest(screenshot=name):
                registration = self.register(self.frame(FIXTURES / name))

                self.assertAlmostEqual(1, registration.scale, delta=.003)
                self.assert_point((805, 640), registration.to_reference(screen), delta=2)
                self.assert_point(screen, registration.to_screen((805, 640)), delta=2)
                self.assert_quality(registration)

    def test_world_and_inventory_captures_cannot_supply_a_map_transform(self):
        for name in ('scarletthorn-world.png', 'scarletthorn-world-720.png',
                     'scarletthorn-inventory-upper.png'):
            with self.subTest(screenshot=name):
                frame = self.frame(FIXTURES / name)
                with self.assertRaises(RuntimeError):
                    self.register(frame)

    def test_featureless_frame_fails_instead_of_returning_an_identity_transform(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        with self.assertRaises(RuntimeError):
            self.register(frame)

    def test_shared_ui_alone_is_not_evidence_of_the_recorded_map(self):
        source = self.frame(SOURCE)
        # Synthetic negative: retain the real common HUD and left-side panel,
        # but remove the terrain. Shared UI must not register as a valid map.
        only_ui = np.zeros_like(source)
        only_ui[:108] = source[:108]
        only_ui[:, :300] = source[:, :300]

        with self.assertRaises(RuntimeError):
            self.register(only_ui)

    def test_real_terrain_outside_supported_zoom_is_rejected(self):
        source = self.frame(SOURCE)
        for scale in (.65, 1.45):
            with self.subTest(scale=scale):
                # Synthetic captures retain actual terrain, transformed around
                # the map center. They have enough matches to test the scale gate.
                matrix = cv2.getRotationMatrix2D((960, 540), 0, scale)
                transformed = cv2.warpAffine(source, matrix, (1920, 1080))

                with self.assertRaisesRegex(RuntimeError, '缩放或旋转'):
                    self.register(transformed)

    def test_real_terrain_rotated_four_degrees_is_rejected(self):
        source = self.frame(SOURCE)
        matrix = cv2.getRotationMatrix2D((960, 540), 4, 1)
        transformed = cv2.warpAffine(source, matrix, (1920, 1080))

        with self.assertRaisesRegex(RuntimeError, '缩放或旋转'):
            self.register(transformed)

    def test_one_real_terrain_patch_and_shared_ui_cannot_establish_the_map(self):
        source = self.frame(SOURCE)
        partial = np.zeros_like(source)
        partial[:108] = source[:108]
        partial[:, :300] = source[:, :300]
        # Synthetic negative: this real 195x195 patch has over 50 independently
        # measured SIFT keypoints. Feature count alone must not authorize a map.
        partial[625:820, 800:995] = source[625:820, 800:995]

        with self.assertRaisesRegex(RuntimeError, '范围过小'):
            self.register(partial)

    def test_invalid_capture_geometry_cannot_supply_a_transform(self):
        for shape in ((540, 960, 3), (720, 1278, 3), (1200, 1920, 3),
                      (1080, 1920), (1080, 1920, 4)):
            with self.subTest(shape=shape):
                frame = np.zeros(shape, dtype=np.uint8)

                with self.assertRaises(RuntimeError):
                    self.register(frame)
        with self.assertRaises(RuntimeError):
            self.register(None)


if __name__ == '__main__':
    unittest.main()
