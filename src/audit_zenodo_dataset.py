"""Audit overlap between the public Zenodo detector test and local images."""

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA = ROOT / "data" / "detection" / "roboflow"
EXTERNAL_ROOT = (ROOT / "data" / "detection" / "external" / "zenodo_17618637"
                 / "Moroccan_ALPR_Detector_Benchmark_Test_Set")
DEFAULT_OUTPUT = ROOT / "results" / "phase6" / "zenodo_detector_audit.json"


def source_stem(path: Path) -> str:
    return re.sub(r"_jpg\.rf\.[^.]+$", "", path.stem)


def perceptual_hash(path: Path) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Image illisible : {path}")
    dct = cv2.dct(cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
                  .astype(np.float32))[:8, :8].flatten()
    median = float(np.median(dct[1:]))
    value = 0
    for coefficient in dct:
        value = (value << 1) | int(coefficient > median)
    return value


def image_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def annotation_box_count(path: Path) -> int:
    root = ET.parse(path).getroot()
    boxes = root.findall("object/bndbox")
    if not boxes:
        raise ValueError(f"Aucune boîte Pascal VOC dans {path}")
    for box in boxes:
        coordinates = [float(box.findtext(name, "nan"))
                       for name in ("xmin", "ymin", "xmax", "ymax")]
        if (not all(np.isfinite(value) for value in coordinates)
                or coordinates[2] <= coordinates[0]
                or coordinates[3] <= coordinates[1]):
            raise ValueError(f"Boîte Pascal VOC invalide dans {path}")
    return len(boxes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, default=EXTERNAL_ROOT)
    parser.add_argument("--local", type=Path, default=LOCAL_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    external = args.external if args.external.is_absolute() else ROOT / args.external
    local = args.local if args.local.is_absolute() else ROOT / args.local
    output = args.output if args.output.is_absolute() else ROOT / args.output
    images_dir, labels_dir = external / "images", external / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        parser.error(f"Dossiers images/labels absents sous {external}")

    local_info = []
    for split in ("train", "valid", "test"):
        for image in sorted((local / split / "images").glob("*.jpg")):
            local_info.append({"path": image, "split": split,
                               "stem": source_stem(image),
                               "phash": perceptual_hash(image),
                               "sha256": image_sha256(image)})
    if not local_info:
        parser.error(f"Aucune image locale sous {local}")
    by_stem = {}
    for item in local_info:
        by_stem.setdefault(item["stem"], []).append(item)

    external_images = sorted(images_dir.glob("*.jpg"))
    labels = {path.stem: path for path in labels_dir.glob("*.xml")}
    if not external_images or {path.stem for path in external_images} != set(labels):
        parser.error("Les images externes et les annotations XML ne sont pas appariées")

    rows = []
    total_boxes = 0
    for image in external_images:
        label = labels[image.stem]
        box_count = annotation_box_count(label)
        total_boxes += box_count
        stem = source_stem(image)
        image_hash = perceptual_hash(image)
        digest = image_sha256(image)
        nearest, distance = min(
            ((item, (image_hash ^ item["phash"]).bit_count()) for item in local_info),
            key=lambda pair: pair[1],
        )
        matching_stem = by_stem.get(stem, [])
        rows.append({
            "image": image.name,
            "annotation": label.name,
            "box_count": box_count,
            "same_source_stem_count": len(matching_stem),
            "same_source_stem_exact_sha256": any(
                item["sha256"] == digest for item in matching_stem),
            "nearest_local_split": nearest["split"],
            "nearest_local_image": nearest["path"].relative_to(ROOT).as_posix(),
            "nearest_local_phash_distance": distance,
        })

    summary = {
        "external_images": len(external_images),
        "external_xml_annotations": len(labels),
        "external_boxes": total_boxes,
        "local_images": len(local_info),
        "same_normalized_source_stem": sum(row["same_source_stem_count"] > 0 for row in rows),
        "same_sha256_with_same_stem": sum(row["same_source_stem_exact_sha256"] for row in rows),
        "nearest_phash_distance_le_2": sum(row["nearest_local_phash_distance"] <= 2
                                            for row in rows),
        "nearest_phash_distance_3_to_4": sum(3 <= row["nearest_local_phash_distance"] <= 4
                                              for row in rows),
        "nearest_phash_distance_5_to_8": sum(5 <= row["nearest_local_phash_distance"] <= 8
                                              for row in rows),
        "nearest_phash_distance_gt_8": sum(row["nearest_local_phash_distance"] > 8
                                            for row in rows),
    }
    report = {
        "dataset": "Moroccan ALPR Detector Benchmark - Test Set",
        "doi": "10.5281/zenodo.17618637",
        "url": "https://zenodo.org/records/17618637",
        "license": "CC BY 4.0",
        "annotation_format": "Pascal VOC XML",
        "method": ("Normalized Roboflow source stems were compared exactly. Every external image was also "
                   "compared with local train/valid/test images using a 64-bit DCT perceptual hash."),
        "summary": summary,
        "decision": ("Not merged and not treated as an independent test set: every external image has a "
                     "normalized source stem already present in the local dataset; the archive contains "
                     "bounding boxes only and no OCR transcriptions."),
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
