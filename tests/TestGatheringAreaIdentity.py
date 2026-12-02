"""Area identity uses terrain and a verified marker, never screen-center hashes."""

import importlib
from pathlib import Path
import unittest

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/images/gathering'
TITLE = '红针晶簇富集区域'


class TestGatheringAreaIdentity(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module('src.task.gathering.area_identity')
        except ModuleNotFoundError as error:
            if error.name != 'src.task.gathering.area_identity':
                raise
            self.fail('Implement capture_area_signature and compare_area_signatures.')

    @staticmethod
    def frame(path):
        frame = cv2.imread(str(path))
        if frame is None:
            raise AssertionError(f'Missing real capture: {path}')
        return frame

    def signature(self, path, center, **kwargs):
        return self.module().capture_area_signature(
            self.frame(path), center, map_title=TITLE, **kwargs)

    def test_independent_real_720_and_1080_selected_maps_are_the_same_area(self):
        before = self.signature(ROOT / 'ok_templates/scarletthorn-map-tracking-selected.png',
                                (960, 540))
        after = self.signature(FIXTURES / 'scarletthorn-map-tracking-selected-1080.png',
                               (959, 539))

        self.assertIsNotNone(before)
        self.assertIsNotNone(after)
        self.assertEqual('same', self.module().compare_area_signatures(before, after))

    def test_real_pan_and_changed_tracking_ring_do_not_create_a_new_area(self):
        before = self.signature(FIXTURES / 'scarletthorn-map-tracking-circle.png',
                                (1037.25, 526.5))
        after = self.signature(FIXTURES / 'scarletthorn-map-tracking-panned.png',
                               (863.25, 624))

        self.assertEqual('same', self.module().compare_area_signatures(before, after))

    def test_another_marker_on_registered_terrain_is_a_different_area(self):
        path = FIXTURES / 'scarletthorn-map-tracking-selected-1080.png'
        before = self.signature(path, (959, 539))
        # Synthetic marker-location input exercises geometry, not a fabricated
        # real-world claim that this unobserved basket exists in the screenshot.
        after = self.signature(path, (1059, 539))

        self.assertEqual('different', self.module().compare_area_signatures(before, after))

    def test_small_ambiguous_marker_shift_remains_unknown(self):
        path = FIXTURES / 'scarletthorn-map-tracking-selected-1080.png'
        before = self.signature(path, (959, 539))
        after = self.signature(path, (975, 539))

        self.assertEqual('unknown', self.module().compare_area_signatures(before, after))

    def test_different_verified_region_subtitles_establish_different_areas(self):
        path = FIXTURES / 'scarletthorn-map-tracking-selected-1080.png'
        before = self.signature(path, (959, 539), region_label='瑝珑-荒石高地')
        after = self.signature(path, (959, 539), region_label='瑝珑-中曲台地')

        self.assertEqual('different', self.module().compare_area_signatures(before, after))

    def test_unrelated_nonoverlapping_texture_is_unknown_not_different(self):
        before = self.signature(FIXTURES / 'scarletthorn-map-tracking-selected-1080.png',
                                (959, 539))
        # Synthetic negative: no common terrain despite a plausible image size.
        noise = np.random.default_rng(19).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        after = self.module().capture_area_signature(noise, (959, 539), map_title=TITLE)

        self.assertEqual('unknown', self.module().compare_area_signatures(before, after))

    def test_map_zoom_and_pan_preserve_area_identity(self):
        path = FIXTURES / 'scarletthorn-map-tracking-selected-1080.png'
        frame = self.frame(path)
        before = self.module().capture_area_signature(frame, (959, 539), map_title=TITLE)
        # Synthetic view transform of actual map terrain tests scale handling.
        matrix = np.float64([[1.1, 0, -80], [0, 1.1, -45]])
        transformed = cv2.warpAffine(frame, matrix, (1920, 1080))
        center = matrix[:, :2] @ (959, 539) + matrix[:, 2]
        after = self.module().capture_area_signature(transformed, center, map_title=TITLE)

        self.assertEqual('same', self.module().compare_area_signatures(before, after))

    def test_narrow_matching_patch_cannot_prove_area_identity(self):
        frame = self.frame(FIXTURES / 'scarletthorn-map-tracking-selected-1080.png')
        patch = np.zeros_like(frame)
        patch[625:820, 800:995] = frame[625:820, 800:995]

        signature = self.module().capture_area_signature(patch, (959, 539), map_title=TITLE)

        self.assertIsNone(signature)

    def test_missing_map_confirmation_marker_or_terrain_yields_unknown(self):
        module = self.module()
        frame = self.frame(FIXTURES / 'scarletthorn-map-tracking-selected-1080.png')
        cases = [
            (frame, (959, 539), ''),
            (frame, (959, 539), '植珀富集区域'),
            (frame, None, TITLE),
            (frame, (float('nan'), 539), TITLE),
            (frame, (1800, 539), TITLE),
            (np.zeros_like(frame), (959, 539), TITLE),
            (np.zeros((540, 960, 3), dtype=np.uint8), (959, 539), TITLE),
        ]
        for image, center, title in cases:
            with self.subTest(center=center, title=title, shape=image.shape):
                signature = module.capture_area_signature(image, center, map_title=title)
                self.assertIsNone(signature)
                self.assertEqual('unknown', module.compare_area_signatures(None, signature))

    def test_shared_ui_without_terrain_cannot_supply_a_signature(self):
        frame = self.frame(FIXTURES / 'scarletthorn-map-tracking-selected-1080.png')
        only_ui = np.zeros_like(frame)
        only_ui[:108] = frame[:108]
        only_ui[:, :300] = frame[:, :300]
        only_ui[:, 1280:] = frame[:, 1280:]

        signature = self.module().capture_area_signature(only_ui, (959, 539), map_title=TITLE)

        self.assertIsNone(signature)


if __name__ == '__main__':
    unittest.main()
