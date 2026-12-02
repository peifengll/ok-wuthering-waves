from pathlib import Path
import unittest

import cv2

from src.task.gathering.ore_vision import find_visible_ore


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/images/gathering'


class TestGatheringOreVision(unittest.TestCase):
    def image(self, path):
        frame = cv2.imread(str(path))
        self.assertIsNotNone(frame, f'Missing real screenshot: {path}')
        return frame

    def test_real_visible_crystals_stay_inside_manually_reviewed_regions(self):
        cases = (
            ('scarletthorn-node-visible.png', [(215, 220, 350, 365)]),
            ('scarletthorn-nodes-close.png', [(260, 300, 390, 525), (400, 300, 590, 575)]),
            ('scarletthorn-third-node.png', [(1030, 345, 1190, 485)]),
        )
        for name, regions in cases:
            with self.subTest(name=name):
                boxes = find_visible_ore(self.image(ROOT / 'ok_templates' / name))
                self.assertEqual(len(regions), len(boxes))
                for left, top, right, bottom in regions:
                    self.assertTrue(any(left <= box.x + box.width / 2 <= right
                                        and top <= box.y + box.height / 2 <= bottom
                                        for box in boxes), f'No ore in reviewed region {(left, top, right, bottom)}')
                # Character, portraits, minimap and action HUD are outside the reviewed regions.
                for box in boxes:
                    self.assertTrue(any(left <= box.x + box.width / 2 <= right
                                        and top <= box.y + box.height / 2 <= bottom
                                        for left, top, right, bottom in regions))

    def test_real_world_map_and_collected_scenes_have_no_visible_ore(self):
        paths = [FIXTURES / name for name in (
            'scarletthorn-world-720.png', 'scarletthorn-world.png',
            'scarletthorn-world-heading-sw.png',
            'scarletthorn-map-720.png', 'scarletthorn-map-selected.png',
            'scarletthorn-ore-collected.png', 'scarletthorn-ore-collected-toast.png',
            'scarletthorn-daylight-character-platform.png',
            'scarletthorn-daylight-character-wall.png',
        )]
        for path in paths:
            with self.subTest(name=path.name):
                self.assertEqual([], find_visible_ore(self.image(path)))

    def test_real_daylight_crystals_on_gray_rock_exclude_the_pink_character(self):
        original = self.image(FIXTURES / 'scarletthorn-ore-daylight.png')
        self.assertEqual((1080, 1920, 3), original.shape)
        for width, height, scale in ((1920, 1080, 1), (1280, 720, 2 / 3)):
            with self.subTest(width=width):
                frame = original if scale == 1 else cv2.resize(
                    original, (width, height), interpolation=cv2.INTER_CUBIC)
                boxes = find_visible_ore(frame)
                self.assertEqual(1, len(boxes))
                # The real ore is at the right; the similarly pink character
                # at the center must never become a second candidate.
                box = boxes[0]
                self.assertTrue(1630 * scale <= box.x + box.width / 2 <= 1760 * scale)
                self.assertTrue(370 * scale <= box.y + box.height / 2 <= 710 * scale)

    def test_real_sunset_sky_beside_blue_rock_is_not_a_crystal(self):
        import numpy as np

        # Unedited local crop from the false positive at (1406,339,152,92).
        # Only sky/rock pixels are retained; the account watermark is absent.
        crop = self.image(FIXTURES / 'scarletthorn-sunset-sky-rock.png')
        self.assertEqual((260, 260, 3), crop.shape)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[300:560, 1370:1630] = crop
        for width, height in ((1920, 1080), (1280, 720)):
            with self.subTest(width=width):
                capture = frame if width == 1920 else cv2.resize(
                    frame, (width, height), interpolation=cv2.INTER_CUBIC)
                self.assertEqual([], find_visible_ore(capture))

    def test_grass_cut_by_the_hud_mask_cannot_supply_a_complete_crystal_shape(self):
        import numpy as np

        # Real pre-attack crop; both the top and right candidate edges were
        # manufactured by the HUD mask. Pixels outside those edges are retained.
        crop = self.image(FIXTURES / 'scarletthorn-hud-clipped-grass.png')
        self.assertEqual((330, 270, 3), crop.shape)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[180:510, 1470:1740] = crop
        for size in ((1920, 1080), (1280, 720)):
            with self.subTest(size=size):
                capture = frame if size[0] == 1920 else cv2.resize(
                    frame, size, interpolation=cv2.INTER_CUBIC)
                self.assertEqual([], find_visible_ore(capture))

    def test_complete_real_crystal_adjacent_to_mask_edges_is_still_visible(self):
        import numpy as np

        source = self.image(ROOT / 'ok_templates/scarletthorn-node-visible.png')
        # Synthetic placement of an unedited real ore patch. The complete pink
        # silhouette touches y=160/x=90 without continuing beyond either mask.
        patch = source[180:420, 200:370]
        for x, y in ((200, 114), (52, 180), (52, 114)):
            with self.subTest(position=(x, y)):
                frame = np.zeros((720, 1280, 3), np.uint8)
                frame[y:y + 240, x:x + 170] = patch
                self.assertEqual(1, len(find_visible_ore(frame)))

    def test_boxes_use_the_input_frame_coordinate_space(self):
        frame = self.image(ROOT / 'ok_templates/scarletthorn-node-visible.png')
        large = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        boxes = find_visible_ore(large)
        self.assertEqual(1, len(boxes))
        box = boxes[0]
        self.assertTrue(215 * 1.5 <= box.x + box.width / 2 <= 350 * 1.5)
        self.assertTrue(220 * 1.5 <= box.y + box.height / 2 <= 365 * 1.5)

    def test_invalid_frames_are_rejected(self):
        import numpy as np
        for frame in (None, np.zeros((720, 1280), dtype=np.uint8),
                      np.zeros((480, 640, 3), dtype=np.uint8)):
            with self.subTest(shape=getattr(frame, 'shape', None)):
                with self.assertRaises(ValueError):
                    find_visible_ore(frame)


if __name__ == '__main__':
    unittest.main()
