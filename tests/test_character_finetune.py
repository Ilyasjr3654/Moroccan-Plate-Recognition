"""Guard the pseudo-label alignment before character fine-tuning."""

import unittest

from src.prepare_character_finetune import align_boxes


class CharacterFineTuneAlignmentTests(unittest.TestCase):
    def test_single_digit_substitution_can_reuse_box(self):
        boxes = [{"confidence": 0.8, "box": ((i, 0), (i + 1, 1))}
                 for i in range(8)]
        aligned = align_boxes("26305أ61", "26308أ61", boxes)
        self.assertIsNotNone(aligned)
        self.assertEqual(aligned[1], "one_corrected_class")
        self.assertEqual(aligned[0], boxes)

    def test_duplicate_detection_drops_lower_confidence_box(self):
        boxes = [{"confidence": 0.9, "box": ((i, 0), (i + 1, 1))}
                 for i in range(9)]
        boxes[4]["confidence"] = 0.2
        aligned = align_boxes("26305أ61", "263005أ61", boxes)
        self.assertIsNotNone(aligned)
        self.assertEqual(aligned[1], "one_extra_box_removed")
        self.assertIsNot(aligned[0][4], boxes[4])

    def test_missing_character_and_cross_type_change_are_rejected(self):
        boxes = [{"confidence": 0.8} for _ in range(7)]
        self.assertIsNone(align_boxes("26305أ61", "2630أ61", boxes))
        boxes.append({"confidence": 0.8})
        self.assertIsNone(align_boxes("26305أ61", "26305061", boxes))


if __name__ == "__main__":
    unittest.main()
