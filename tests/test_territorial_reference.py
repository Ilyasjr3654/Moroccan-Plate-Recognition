import json
import tempfile
import unittest
from pathlib import Path

from src.territorial_reference import (
    extract_plate_fields,
    extract_territorial_code,
    load_territorial_reference,
    lookup_territory,
)


class TerritorialReferenceTests(unittest.TestCase):
    def test_extracts_last_group_from_formatted_and_raw_plates(self):
        self.assertEqual(extract_plate_fields("26305 | أ | 61"), ("26305", "أ", "61"))
        self.assertEqual(extract_territorial_code("18923أ10"), "10")
        self.assertIsNone(extract_territorial_code("1892 | أ |"))

    def test_lookup_handles_two_codes_historical_and_unknown(self):
        payload = [
            {"code": "61", "prefecture": "Lieu test A", "historique": False},
            {"code": "10", "province": "Lieu test B", "statut": "historique"},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "codes.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            reference = load_territorial_reference(path)
        code_a, place_a = lookup_territory("26305 | أ | 61", reference)
        code_b, place_b = lookup_territory("18923 | أ | 10", reference)
        code_unknown, place_unknown = lookup_territory("18923 | أ | 88", reference)
        self.assertEqual((code_a, place_a.place, place_a.historical), ("61", "Lieu test A", False))
        self.assertEqual((code_b, place_b.place, place_b.historical), ("10", "Lieu test B", True))
        self.assertEqual(code_unknown, "88")
        self.assertIsNone(place_unknown)

    def test_accepts_mapping_keyed_by_code_and_normalizes_zero_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "codes.json"
            path.write_text(json.dumps({"061": {"lieu": "Lieu test C"}}, ensure_ascii=False),
                            encoding="utf-8")
            reference = load_territorial_reference(path)
        self.assertEqual(reference["61"].place, "Lieu test C")

    def test_rejects_duplicate_normalized_codes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "codes.json"
            path.write_text(json.dumps({"1": "Lieu A", "01": "Lieu B"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dupliqué"):
                load_territorial_reference(path)


if __name__ == "__main__":
    unittest.main()
