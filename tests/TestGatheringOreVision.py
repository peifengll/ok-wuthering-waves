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
            'scarletthorn-map-720.png', 'scarletthorn-map-selected.png',
            'scarletthorn-ore-collected.png', 'scarletthorn-ore-collected-toast.png',
        )]
        for path in paths:
            with self.subTest(name=path.name):
                self.assertEqual([], find_visible_ore(self.image(path)))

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
