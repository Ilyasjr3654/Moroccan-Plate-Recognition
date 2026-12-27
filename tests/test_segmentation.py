"""Vérifie les propriétés géométriques de l'extraction des candidats."""

import unittest

import cv2
import numpy as np

from src.segmentation import normalize_character, segment_characters


class SegmentationTests(unittest.TestCase):
    def test_left_to_right_and_border_rejection(self):
        plate = np.full((100, 300), 255, np.uint8)
        cv2.rectangle(plate, (1, 1), (298, 98), 0, 3)
        for x in (25, 65, 105):
            cv2.rectangle(plate, (x, 30), (x+16, 70), 0, 3)
        result = segment_characters(plate)
        self.assertEqual(len(result.candidates), 3)
        self.assertEqual([c.index for c in result.candidates], [1, 2, 3])
        self.assertEqual([c.x1 for c in result.candidates],
                         sorted(c.x1 for c in result.candidates))
        self.assertTrue(all(c.image.shape == (48, 32) for c in result.candidates))

    def test_short_wide_letter(self):
        plate = np.full((100, 300), 255, np.uint8)
        cv2.ellipse(plate, (150, 60), (24, 9), 0, 0, 180, 0, 3)
        result = segment_characters(plate)
        self.assertEqual(len(result.candidates), 1)

    def test_blank_and_validation(self):
        blank = np.full((100, 300), 255, np.uint8)
        self.assertEqual(segment_characters(blank).candidates, [])
        self.assertTrue(np.all(normalize_character(blank) == 255))
        with self.assertRaises(ValueError):
            segment_characters(np.full((100, 300), 127, np.uint8))


if __name__ == "__main__":
    unittest.main()
