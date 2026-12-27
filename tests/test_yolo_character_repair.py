"""Checks for the conservative one-character OCR repair."""

import unittest

from src.recognition import OCRToken
from src.recognition_yolo_chars import remove_extra_character


def tokens(text, weak_index, weak_confidence):
    return [OCRToken(char, weak_confidence if index == weak_index else .95, [])
            for index, char in enumerate(text)]


class CharacterRepairTests(unittest.TestCase):
    def test_duplicate_letter_can_be_removed(self):
        original = tokens("18923أأ10", 5, .70)
        cleaned, changed = remove_extra_character(original)
        self.assertTrue(changed)
        self.assertEqual("".join(token.text for token in cleaned), "18923أ10")

    def test_weak_extra_digit_can_be_removed(self):
        original = tokens("108923أ10", 1, .39)
        cleaned, changed = remove_extra_character(original)
        self.assertTrue(changed)
        self.assertEqual("".join(token.text for token in cleaned), "18923أ10")

    def test_confident_or_ambiguous_characters_are_kept(self):
        original = tokens("18923أأ10", 5, .87)
        cleaned, changed = remove_extra_character(original)
        self.assertFalse(changed)
        self.assertIs(cleaned, original)
        original = tokens("18923أأ10", 5, .70)
        original[6].confidence = .75
        cleaned, changed = remove_extra_character(original)
        self.assertFalse(changed)
        self.assertIs(cleaned, original)


if __name__ == "__main__":
    unittest.main()
