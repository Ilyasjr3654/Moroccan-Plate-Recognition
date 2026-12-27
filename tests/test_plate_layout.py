"""Contrôles géométriques de la séparation des champs."""

import unittest

import cv2
import numpy as np

from src.plate_layout import rectify_plate, split_plate_fields


class LayoutTests(unittest.TestCase):
    def test_blank_plate_has_no_fields(self):
        self.assertEqual(split_plate_fields(np.full((96, 500), 255, np.uint8)), [])

    def test_detected_separators_are_excluded_from_fields(self):
        gray = np.full((96, 500), 255, np.uint8)
        cv2.line(gray, (290, 5), (290, 90), 0, 3)
        cv2.line(gray, (395, 5), (395, 90), 0, 3)
        boxes = split_plate_fields(gray)
        self.assertEqual(len(boxes), 3)
        self.assertLess(boxes[0][2], 290)
        self.assertGreater(boxes[1][0], 290)
        self.assertLess(boxes[1][2], 395)
        self.assertGreater(boxes[2][0], 395)

    def test_rectification_validates_input_and_preserves_gray_shape(self):
        with self.assertRaises(ValueError):
            rectify_plate(np.zeros((4, 4, 3), np.uint8))
        rectified = rectify_plate(np.full((40, 200, 3), 255, np.uint8))
        self.assertEqual(rectified.shape[0], 96)
        self.assertEqual(rectified.ndim, 2)


if __name__ == '__main__':
    unittest.main()
