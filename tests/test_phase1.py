"""Tests de géométrie et de cohérence pour les données de la phase 1."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.check_splits import OUT, scene
from src.prepare_dataset import DATA, paired_images, polygon, yolo_box


class GeometryTests(unittest.TestCase):
    def test_rotated_plate(self):
        points = polygon("0 0 .5 .5 .25 1 .5 .5 .75 0 .5")
        self.assertEqual(yolo_box(points), (.5, .5, 1., .5))

    def test_invalid_rows(self):
        for line in ["1 0 0 1 0 1 1", "0 0 0 1 0 0", "0 0 0 1 0 nan 1",
                     "0 0 0 1 0 2 1", "0 0 0 1 1 .5 .5", "0 .5 .5 .2 .1"]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                polygon(line)

    def test_missing_label(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "images").mkdir()
            (path / "labels").mkdir()
            (path / "images" / "x.jpg").touch()
            with self.assertRaises(ValueError):
                paired_images(path)

    def test_video_prefix(self):
        self.assertEqual(scene(Path("VID-20200725-WA0336-01-2-_jpg.rf.a.jpg")),
                         scene(Path("VID-20200725-WA0336-11_jpg.rf.b.jpg")))


class ExportTests(unittest.TestCase):
    def test_original_counts(self):
        for name, count, boxes in [("train", 3273, 3285), ("valid", 311, 313), ("test", 156, 156)]:
            paths = paired_images(DATA / name)
            self.assertEqual(len(paths), count)
            files = (DATA / name / "labels").glob("*.txt")
            self.assertEqual(sum(len(p.read_text().splitlines()) for p in files), boxes)

    def test_filtered_splits(self):
        kept = set(paired_images(DATA / "test"))
        for split in ("valid", "train"):
            lines = (DATA / f"{split}_filtered.txt").read_text(encoding="utf-8").splitlines()
            paths = {DATA / line for line in lines}
            self.assertTrue(paths)
            self.assertEqual(len(paths), len(lines))
            self.assertTrue(paths <= set(paired_images(DATA / split)))
            self.assertTrue({scene(p) for p in paths}.isdisjoint(scene(p) for p in kept))
            kept.update(paths)
        with (OUT / "similar_pairs.csv").open(encoding="utf-8") as stream:
            for pair in csv.DictReader(stream):
                self.assertFalse(DATA / pair["image_a"] in kept and DATA / pair["image_b"] in kept)


if __name__ == "__main__":
    unittest.main()
