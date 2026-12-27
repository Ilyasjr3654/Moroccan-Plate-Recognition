"""Smoke checks for the Streamlit entry point without loading OCR models."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class StreamlitSmokeTests(unittest.TestCase):
    def test_home_page_starts_without_exceptions(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)

    def test_image_examples_are_removed_from_upload_screen(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.selectbox), 0)


if __name__ == "__main__":
    unittest.main()
