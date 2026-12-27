import csv
import tempfile
import unittest
from pathlib import Path

from src import prepare_ocr_corpus


class PrepareOcrCorpusTests(unittest.TestCase):
    def test_rebuild_drops_stale_rows_and_ignores_unverified_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            previous_root = prepare_ocr_corpus.ROOT
            prepare_ocr_corpus.ROOT = root
            try:
                self._write_manifest(
                    root / "results/phase5/validation/transcriptions.csv",
                    root / "results/phase5/validation/crops",
                    [{"crop": "valid.png", "source": "valid/images/valid.jpg",
                      "reference": "123 | " + chr(0x0623) + " | 40", "status": "verified"}],
                )
                self._write_manifest(
                    root / "results/phase5/holdout/transcriptions.csv",
                    root / "results/phase5/holdout/crops",
                    [{"crop": "holdout.png", "source": "valid/images/holdout.jpg",
                      "reference": "456 | " + chr(0x0628) + " | 6", "status": "verified"}],
                )
                self._write_manifest(
                    root / "data/recognition/annotation_queue.csv",
                    root / "data/recognition/annotation_crops",
                    [
                        {"crop": "new.png", "source": "train/images/new.jpg",
                         "reference": "789 | " + chr(0x062F) + " | 1", "status": "verified"},
                        {"crop": "bad.png", "source": "train/images/bad.jpg",
                         "reference": "", "status": "unreadable"},
                    ],
                )

                recognition = root / "data/recognition"
                recognition.mkdir(parents=True, exist_ok=True)
                with (recognition / "train.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["image", "text", "source", "status"])
                    writer.writeheader()
                    writer.writerow({"image": "old/stale.png", "text": "123", "source": "old",
                                     "status": "verified"})

                prepare_ocr_corpus.main()

                with (recognition / "train.csv").open(encoding="utf-8-sig", newline="") as stream:
                    train = list(csv.DictReader(stream))
                with (recognition / "test.csv").open(encoding="utf-8-sig", newline="") as stream:
                    test = list(csv.DictReader(stream))
                self.assertEqual({row["image"] for row in train}, {
                    "results/phase5/validation/crops/valid.png",
                    "data/recognition/annotation_crops/new.png",
                })
                self.assertEqual([row["image"] for row in test], [
                    "results/phase5/holdout/crops/holdout.png",
                ])
                self.assertNotIn("data/recognition/annotation_crops/bad.png",
                                 {row["image"] for row in train})
            finally:
                prepare_ocr_corpus.ROOT = previous_root

    @staticmethod
    def _write_manifest(path, crops, rows):
        crops.mkdir(parents=True, exist_ok=True)
        for row in rows:
            (crops / row["crop"]).touch()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["crop", "source", "reference", "status"])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
