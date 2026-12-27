"""Tests sans téléchargement de modèles OCR."""

import unittest
from unittest.mock import MagicMock, patch

from src.recognition import (RecognitionResult, format_plate_number, normalize_text,
                             recognize_plate, select_best_result, _tokens)
from src.recognition_paddle import _clean_arabic_field


class RecognitionTests(unittest.TestCase):
    def test_experimental_modes_are_explicit(self):
        reader = MagicMock()
        sample = [([[0, 0], [10, 0], [10, 10], [0, 10]], '123', 0.8)]
        reader.readtext.return_value = sample
        reader.recognize.return_value = sample
        image = object()
        self.assertEqual(_tokens(reader, image)[0].text, '123')
        reader.recognize.assert_not_called()
        self.assertIsNone(reader.readtext.call_args.kwargs['allowlist'])
        _tokens(reader, image, allowlist='0123456789', whole_plate=True)
        reader.recognize.assert_called_once_with(
            image, detail=1, paragraph=False, allowlist='0123456789')

    def test_complete_structure_preferred_to_confident_incomplete_reading(self):
        complete = RecognitionResult('31339أ50', '31339أ50', 0.3, [], 'binary')
        incomplete = RecognitionResult('31339150', '31339150', 0.9, [], 'plain_gray')
        self.assertIs(select_best_result([incomplete, complete]), complete)
        self.assertTrue(complete.format_complete)
        self.assertFalse(incomplete.format_complete)

    def test_empty_and_reversed_candidates(self):
        self.assertEqual(select_best_result([]).formatted_text, '')
        reversed_plate = RecognitionResult('61أ26305', '61أ26305', 0.5, [], 'gray')
        self.assertTrue(reversed_plate.format_complete)
        self.assertEqual(select_best_result([reversed_plate]).formatted_text, '26305 | أ | 61')

    def test_selection_prefers_confidence_over_extra_characters(self):
        shorter = RecognitionResult('61122', '61122', 0.813, [], 'enhanced_gray')
        longer = RecognitionResult('5112Z11', '5112Z11', 0.184, [], 'binary')
        with patch('src.recognition.recognize_variants', return_value=[longer, shorter]):
            self.assertIs(recognize_plate(None, advanced=False), shorter)

    def test_advanced_reading_uses_fields_and_rectified_candidates(self):
        old = RecognitionResult('31339150', '31339150', .9, [], 'gray')
        fields = RecognitionResult('31339أ50', '31339أ50', .8, [], 'separate_fields')
        empty = RecognitionResult('', '', 0, [], 'none')
        with patch('src.recognition.recognize_variants', return_value=[old]), \
                patch('src.recognition_fields.recognize_rectified', return_value=empty), \
                patch('src.recognition_fields.recognize_fields', return_value=fields), \
                patch('src.recognition_paddle.recognize_paddle_fields', return_value=None):
            self.assertIs(recognize_plate(None, reader=object()), fields)

    def test_paddle_fields_are_used_when_available(self):
        easy = RecognitionResult('31339أ50', '31339أ50', .8, [], 'separate_fields')
        paddle = RecognitionResult('31339أ50', '31339أ50', .9, [], 'paddle_fields')
        empty = RecognitionResult('', '', 0, [], 'none')
        with patch('src.recognition.recognize_variants', return_value=[easy]), \
                patch('src.recognition_fields.recognize_rectified', return_value=empty), \
                patch('src.recognition_fields.recognize_fields', return_value=easy), \
                patch('src.recognition_paddle.recognize_paddle_fields', return_value=paddle):
            self.assertIs(recognize_plate(None, reader=object(), use_paddle=True), paddle)

    def test_hybrid_uses_complete_character_read_when_paddle_fails(self):
        easy = RecognitionResult('15406ب6', '15406ب6', .8, [], 'deskewed_gray')
        yolo = RecognitionResult('15486ب6', '15486ب6', .85, [], 'yolo_characters')
        empty = RecognitionResult('', '', 0, [], 'none')
        with patch('src.recognition.recognize_variants', return_value=[easy]), \
                patch('src.recognition_fields.recognize_rectified', return_value=empty), \
                patch('src.recognition_fields.recognize_fields', return_value=None), \
                patch('src.recognition_paddle.recognize_paddle_fields', return_value=None), \
                patch('src.recognition_yolo_chars.recognize_yolo_characters', return_value=yolo):
            result = recognize_plate(None, reader=object(), use_yolo_chars=True)
        self.assertIs(result, yolo)
        self.assertTrue(result.needs_review)

    def test_hybrid_preserves_valid_paddle_read(self):
        easy = RecognitionResult('', '', 0, [], 'none')
        paddle = RecognitionResult('37400ب40', '37400ب40', .9, [], 'paddle_fields')
        yolo = RecognitionResult('374ب40', '374ب40', .87, [], 'yolo_characters')
        with patch('src.recognition.recognize_variants', return_value=[easy]), \
                patch('src.recognition_fields.recognize_rectified', return_value=easy), \
                patch('src.recognition_fields.recognize_fields', return_value=None), \
                patch('src.recognition_paddle.recognize_paddle_fields', return_value=paddle), \
                patch('src.recognition_yolo_chars.recognize_yolo_characters', return_value=yolo):
            result = recognize_plate(None, reader=object(), use_yolo_chars=True)
        self.assertIs(result, paddle)
        self.assertTrue(result.needs_review)

    def test_secondary_characters_rescue_only_incomplete_primary(self):
        empty = RecognitionResult('', '', 0, [], 'none')
        primary = RecognitionResult('19600ب45X', '19600ب45X', .9, [], 'yolo_characters')
        secondary = RecognitionResult('19600ب40', '19600ب40', .8, [], 'yolo_characters')
        with patch('src.recognition.recognize_variants', return_value=[]), \
                patch('src.recognition_fields.recognize_rectified', return_value=empty), \
                patch('src.recognition_fields.recognize_fields', return_value=None), \
                patch('src.recognition_yolo_chars.recognize_yolo_characters',
                      side_effect=[primary, secondary]) as recognize:
            result = recognize_plate(None, reader=object(), use_paddle=False,
                                     use_yolo_chars=True, character_model=(object(), object()))
        self.assertIs(result, secondary)
        self.assertEqual(recognize.call_count, 2)

    def test_primary_complete_characters_keep_priority_and_mark_disagreement(self):
        empty = RecognitionResult('', '', 0, [], 'none')
        primary = RecognitionResult('19600ب45', '19600ب45', .9, [], 'yolo_characters')
        secondary = RecognitionResult('19600ب40', '19600ب40', .8, [], 'yolo_characters')
        with patch('src.recognition.recognize_variants', return_value=[]), \
                patch('src.recognition_fields.recognize_rectified', return_value=empty), \
                patch('src.recognition_fields.recognize_fields', return_value=None), \
                patch('src.recognition_yolo_chars.recognize_yolo_characters',
                      side_effect=[primary, secondary]):
            result = recognize_plate(None, reader=object(), use_paddle=False,
                                     use_yolo_chars=True, character_model=(object(), object()))
        self.assertIs(result, primary)
        self.assertTrue(result.needs_review)

    def test_conflicting_complete_reads_require_review(self):
        whole = RecognitionResult('61أ26355', '61أ26355', .3, [], 'deskewed_gray')
        fields = RecognitionResult('26305آ51', '26305آ51', .8, [], 'separate_fields')
        empty = RecognitionResult('', '', 0, [], 'none')
        with patch('src.recognition.recognize_variants', return_value=[whole]), \
                patch('src.recognition_fields.recognize_rectified', return_value=empty), \
                patch('src.recognition_fields.recognize_fields', return_value=fields):
            result = recognize_plate(None, reader=object())
        self.assertIs(result, fields)
        self.assertTrue(result.needs_review)

    def test_normalize_digits_and_arabic(self):
        self.assertEqual(normalize_text(" ١٢٣٤٥ | ب | ٦ "), "12345ب6")
        self.assertEqual(normalize_text("12-AB/3"), "12AB3")

    def test_remove_unsupported_symbols(self):
        self.assertEqual(normalize_text("abc!? 42"), "abc42")

    def test_paddle_arabic_field_discards_latin_ocr_noise(self):
        self.assertEqual(_clean_arabic_field('lأ'), 'أ')

    def test_format_plate_number(self):
        self.assertEqual(format_plate_number("61أ26305"), "26305 | أ | 61")
        self.assertEqual(format_plate_number("26305أ61"), "26305 | أ | 61")
        self.assertEqual(format_plate_number("073أ22215"), "22215 | أ | 73")

    def test_ambiguous_reading_is_not_reordered(self):
        self.assertEqual(format_plate_number("12أ34"), "12أ34")
        self.assertEqual(format_plate_number("61A26305"), "61A26305")


if __name__ == "__main__":
    unittest.main()
