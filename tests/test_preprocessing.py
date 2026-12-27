"""Vérifications ciblées du prétraitement avant la segmentation."""

import unittest

import cv2
import numpy as np

from src.preprocessing import estimate_skew, preprocess_plate, rotate_expanded


class PreprocessingTests(unittest.TestCase):
    def test_horizontal_plate_needs_no_rotation(self):
        image = np.full((100, 300), 255, np.uint8)
        cv2.line(image, (20, 25), (280, 25), 0, 3)
        cv2.line(image, (20, 75), (280, 75), 0, 3)
        self.assertLess(abs(estimate_skew(image)), 1)

    def test_deskew_known_angle(self):
        image = np.full((120, 320), 255, np.uint8)
        cv2.line(image, (25, 40), (290, 40), 0, 3)
        cv2.line(image, (25, 80), (290, 80), 0, 3)
        tilted = rotate_expanded(image, -12)
        estimated = estimate_skew(tilted)
        self.assertAlmostEqual(estimated, 12, delta=2)
        corrected = rotate_expanded(tilted, estimated)
        self.assertLess(abs(estimate_skew(corrected)), 2)

    def test_real_crop_has_expected_stages(self):
        plate = np.full((40, 160, 3), 230, np.uint8)
        cv2.putText(plate, "12345", (8, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    .8, (15, 15, 15), 2)
        result = preprocess_plate(plate)
        self.assertEqual(result.gray.dtype, np.uint8)
        self.assertEqual(result.gray.ndim, 2)
        self.assertEqual(result.binary.ndim, 2)
        self.assertTrue(set(np.unique(result.binary)) <= {0, 255})
        self.assertGreaterEqual(result.gray.shape[0], 96)
        self.assertEqual(result.original.shape, plate.shape)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            preprocess_plate(np.zeros((5, 5, 3), np.uint8))


if __name__ == "__main__":
    unittest.main()
