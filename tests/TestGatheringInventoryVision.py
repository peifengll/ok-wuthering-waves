"""Offline contracts for exported inventory features, using complete real captures."""

from pathlib import Path
import unittest

import cv2

from ok import Box
from ok.feature.FeatureSet import FeatureSet
from src.task.gathering.route_task import inventory_scroll_thumb


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/images/gathering'


class TestGatheringInventoryVision(unittest.TestCase):
    def setUp(self):
        self.features = FeatureSet(False, None, .002, .002,
                                   template_folder=str(ROOT / 'assets/templates'))

    def frame(self, name):
        frame = cv2.imread(str(FIXTURES / name))
        self.assertIsNotNone(frame, name)
        return frame

    def item_matches(self, frame):
        height, width = frame.shape[:2]
        # Search the inventory grid only; the enlarged detail icon is excluded.
        return self.features.find_feature(
            frame, 'scarletthorn_bag_item', threshold=.85,
            box=Box(round(width * .085), round(height * .12),
                    round(width * (.63 - .085)), round(height * (.855 - .12))))

    def test_exported_inventory_features_are_available(self):
        for name in ('scarletthorn_bag_item', 'scarletthorn_materials_tab',
                     'scarletthorn_materials_tab_unselected'):
            with self.subTest(feature=name):
                self.assertTrue(self.features.feature_exists(name), name)

    def test_independent_scrolled_and_selected_items_match_at_720_and_1080(self):
        examples = (
            ('scarletthorn-inventory-upper.png', (164.5, 187)),
            ('scarletthorn-inventory-offset.png', (164.5, 201)),
            ('scarletthorn-inventory-selected-upper.png', (165.5, 188)),
            ('scarletthorn-inventory-selected-offset.png', (165.5, 201)),
        )
        for name, center in examples:
            original = self.frame(name)
            for scale in (1, 1.5):
                with self.subTest(frame=name, scale=scale):
                    frame = (original if scale == 1 else cv2.resize(
                        original, (1920, 1080), interpolation=cv2.INTER_CUBIC))
                    matches = self.item_matches(frame)
                    self.assertEqual(1, len(matches))
                    item = matches[0]
                    self.assertGreaterEqual(item.confidence, .85)
                    self.assertAlmostEqual(center[0] * scale,
                                           item.x + item.width / 2, delta=4)
                    self.assertAlmostEqual(center[1] * scale,
                                           item.y + item.height / 2, delta=4)

    def test_materials_tab_selected_and_unselected_use_gray_matching(self):
        for name in ('scarletthorn-inventory-offset.png',
                     'scarletthorn-inventory-weapons.png'):
            original = self.frame(name)
            for scale in (1, 1.5):
                with self.subTest(frame=name, scale=scale):
                    frame = original if scale == 1 else cv2.resize(
                        original, (1920, 1080), interpolation=cv2.INTER_CUBIC)
                    matches = self.features.find_feature(
                        frame, ['scarletthorn_materials_tab',
                                'scarletthorn_materials_tab_unselected'],
                        threshold=.85, use_gray_scale=True,
                        box=Box(0, 0, round(100 * scale), round(620 * scale)))
                    self.assertTrue(matches)
                    for tab in matches:
                        self.assertAlmostEqual(50 * scale, tab.x + tab.width / 2, delta=4)
                        self.assertAlmostEqual(488 * scale, tab.y + tab.height / 2, delta=4)

    def test_map_world_and_weapon_inventory_do_not_contain_a_grid_item(self):
        for name in ('scarletthorn-map-720.png', 'scarletthorn-world-720.png',
                     'scarletthorn-inventory-weapons.png'):
            with self.subTest(frame=name):
                self.assertEqual([], self.item_matches(self.frame(name)))

    def test_detail_image_cannot_replace_an_absent_grid_item(self):
        frame = self.frame('scarletthorn-inventory-selected-offset.png').copy()
        # Keep the real enlarged Scarletthorn image and title in the right panel.
        frame[:, :820] = 0
        self.assertEqual([], self.item_matches(frame))

    def test_real_1080_scrollbar_rejects_a_sparse_background_highlight(self):
        frame = self.frame('scarletthorn-inventory-scrollbar-1080.png')
        self.assertEqual((1080, 1920, 3), frame.shape)
        try:
            thumb = inventory_scroll_thumb(frame)
        except RuntimeError as error:
            self.fail(f'The real scrollbar was rejected with background highlights: {error}')
        self.assertIsNotNone(thumb)
        self.assertEqual((1229, 213, 6, 113),
                         (thumb.x, thumb.y, thumb.width, thumb.height))

    def test_real_720_inventory_scrollbars_keep_their_reference_geometry(self):
        for name, expected in (
            ('scarletthorn-inventory-offset.png', (1230, 497, 6, 112)),
            ('scarletthorn-inventory-upper.png', (1230, 500, 6, 112)),
            ('scarletthorn-inventory-selected-upper.png', (1230, 500, 6, 112)),
        ):
            with self.subTest(frame=name):
                frame = self.frame(name)
                self.assertEqual((720, 1280, 3), frame.shape)
                thumb = inventory_scroll_thumb(frame)
                self.assertIsNotNone(thumb)
                self.assertEqual(expected, (thumb.x, thumb.y, thumb.width, thumb.height))

    def test_real_1080_page_three_rejects_a_dense_highlight_outside_the_track(self):
        frame = self.frame('scarletthorn-inventory-scrollbar-page3-1080.png')
        self.assertEqual((1080, 1920, 3), frame.shape)
        try:
            thumb = inventory_scroll_thumb(frame)
        except RuntimeError as error:
            self.fail(f'The real scrollbar was rejected by off-track glare: {error}')
        self.assertIsNotNone(thumb)
        self.assertEqual((1229, 371, 6, 113),
                         (thumb.x, thumb.y, thumb.width, thumb.height))


if __name__ == '__main__':
    unittest.main()
