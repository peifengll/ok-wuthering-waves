from pathlib import Path
import unittest

import cv2
import numpy as np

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

    def test_real_shadowed_close_crystals_keep_their_actual_size(self):
        crop = self.image(FIXTURES / 'scarletthorn-ore-night-near.png')
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[430:1030, 1000:1420] = crop
        for size, scale in (((1920, 1080), 1), ((1280, 720), 2 / 3)):
            with self.subTest(size=size):
                capture = frame if scale == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
                boxes = find_visible_ore(capture)
                self.assertEqual(1, len(boxes))
                box = boxes[0]
                self.assertTrue(1050 * scale <= box.x + box.width / 2 <= 1355 * scale)
                self.assertTrue(480 * scale <= box.y + box.height / 2 <= 990 * scale)
                self.assertGreaterEqual(box.width, 50 * size[0] / 1280)
                self.assertGreaterEqual(box.height, 80 * size[1] / 720)

    def test_real_small_shadowed_crystals_are_candidates_without_inflating_range(self):
        crop = self.image(FIXTURES / 'scarletthorn-ore-night-far.png')
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[190:410, 620:1570] = crop
        regions = ((670, 292, 710, 344), (1070, 224, 1120, 285), (1438, 237, 1493, 300))
        for size, scale in (((1920, 1080), 1), ((1280, 720), 2 / 3)):
            with self.subTest(size=size):
                capture = frame if scale == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
                boxes = find_visible_ore(capture)
                self.assertEqual(3, len(boxes))
                for left, top, right, bottom in regions:
                    self.assertTrue(any(left * scale <= box.x + box.width / 2 <= right * scale
                                        and top * scale <= box.y + box.height / 2 <= bottom * scale
                                        for box in boxes))
                self.assertTrue(all(box.width < 50 * size[0] / 1280
                                    and box.height < 80 * size[1] / 720 for box in boxes))

    def test_same_night_character_and_red_clothing_without_ore_are_rejected(self):
        crop = self.image(FIXTURES / 'scarletthorn-night-character-clear.png')
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[300:1030, 650:1150] = crop
        self.assertEqual([], find_visible_ore(frame))

    def test_small_crystal_is_also_visible_from_an_independent_camera_view(self):
        crop = self.image(FIXTURES / 'scarletthorn-ore-night-far-other-view.png')
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[330:470, 1400:1570] = crop
        boxes = find_visible_ore(frame)
        self.assertEqual(1, len(boxes))
        box = boxes[0]
        self.assertTrue(1490 <= box.x + box.width / 2 <= 1530)
        self.assertTrue(390 <= box.y + box.height / 2 <= 440)
        self.assertLess(box.width, 50 * 1.5)
        self.assertLess(box.height, 80 * 1.5)

    def test_sparse_real_far_needles_above_black_sockets_remain_small_candidates(self):
        crop = self.image(FIXTURES / 'scarletthorn-ore-night-sparse-far.png')
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[225:440, 250:1700] = crop
        regions = ((290, 350, 345, 425), (820, 280, 875, 350),
                   (1200, 300, 1260, 370), (1600, 340, 1670, 415),
                   (1590, 260, 1640, 310))
        for size, scale in (((1920, 1080), 1), ((1280, 720), 2 / 3)):
            with self.subTest(size=size):
                capture = frame if scale == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
                boxes = find_visible_ore(capture)
                self.assertEqual(5, len(boxes))
                for left, top, right, bottom in regions:
                    self.assertTrue(any(left * scale <= box.x + box.width / 2 <= right * scale
                                        and top * scale <= box.y + box.height / 2 <= bottom * scale
                                        for box in boxes))
                self.assertTrue(all(box.width < 50 * size[0] / 1280
                                    and box.height < 80 * size[1] / 720 for box in boxes))

    def test_clean_upper_cliff_is_visible_between_the_real_hud_regions(self):
        # Water-level camera puts the left crystal across reference y=110.
        # Preserve the top menu/currency HUD in this real account-free crop.
        crop = self.image(FIXTURES / 'scarletthorn-ore-waterline-upper-cliff.png')
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[:350, 250:1700] = crop
        boxes = find_visible_ore(frame)
        self.assertEqual(2, len(boxes))
        for left, top, right, bottom in ((800, 145, 855, 225), (1265, 160, 1320, 245)):
            self.assertTrue(any(left <= box.x + box.width / 2 <= right
                                and top <= box.y + box.height / 2 <= bottom for box in boxes))

    def test_clear_close_ore_overlapping_character_has_independent_needles_and_socket(self):
        crop = self.image(FIXTURES / 'scarletthorn-ore-overlap-clear.png')
        # Neutral unobserved pixels cannot supply an artificial black socket.
        frame = np.full((1080, 1920, 3), 100, np.uint8)
        frame[380:990, 450:1300] = crop
        for size, scale in (((1920, 1080), 1), ((1280, 720), 2 / 3)):
            with self.subTest(size=size):
                capture = frame if scale == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)
                boxes = find_visible_ore(capture)
                self.assertEqual(1, len(boxes))
                box = boxes[0]
                self.assertTrue(500 * scale <= box.x + box.width / 2 <= 850 * scale)
                self.assertTrue(520 * scale <= box.y + box.height / 2 <= 1000 * scale)
                self.assertGreaterEqual(box.width, 50 * size[0] / 1280)
                self.assertGreaterEqual(box.height, 80 * size[1] / 720)
                self.assertLessEqual(box.y + box.height, 975 * scale)

    def test_heavy_character_overlap_can_only_return_the_real_ore_region(self):
        crop = self.image(FIXTURES / 'scarletthorn-ore-overlap-heavy.png')
        frame = np.full((1080, 1920, 3), 100, np.uint8)
        frame[430:990, 650:1350] = crop
        boxes = find_visible_ore(frame)
        self.assertLessEqual(len(boxes), 1)  # A conservative refusal is allowed.
        for box in boxes:
            self.assertTrue(680 <= box.x + box.width / 2 <= 1080)
            self.assertTrue(480 <= box.y + box.height / 2 <= 1000)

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
