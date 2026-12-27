"""Build a conservative real-plate character set from verified plate strings.

Character boxes come from the public Siinlab model, not human annotation. A
sample is accepted only if every reference character can be aligned to one
detected box with at most one correction. The 20-image grouped test is never
read by this script.
"""

import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

from .evaluate_ocr_corpus import edit_distance
from .recognition import COMPLETE_PLATE_PATTERN, normalize_text
from .recognition_yolo_chars import CHARACTER_MAP, PUBLIC_MODEL, get_character_model

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data/recognition/annotation_queue.csv"
PREDICTIONS = ROOT / "results/phase5/siinlab_yolo_chars_dev.json"
GROUPS = ROOT / "data/detection/grouped_v2/split_manifest.csv"
CROPS = ROOT / "data/recognition/annotation_crops"
OUTPUT = ROOT / "data/recognition/character_finetune_v1"
REPORT = ROOT / "results/phase5/character_finetune_selection.json"
SEED = 20261223


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def align_boxes(reference: str, prediction: str, boxes: list[dict]) -> tuple[list[dict], str] | None:
    """Return one box per reference character, or reject ambiguous alignment."""
    if len(prediction) != len(boxes):
        return None
    if prediction == reference:
        return boxes, "exact_pseudo_boxes"
    distance = edit_distance(reference, prediction)
    if distance != 1:
        return None
    if len(prediction) == len(reference):
        # A one-character substitution is safe only if the numeric/letter
        # partition is unchanged; otherwise an adjacent shift is possible.
        same_kinds = all(left.isdigit() == right.isdigit()
                         for left, right in zip(reference, prediction))
        return (boxes, "one_corrected_class") if same_kinds else None
    if len(prediction) == len(reference) + 1:
        removable = [index for index in range(len(prediction))
                     if prediction[:index] + prediction[index + 1:] == reference]
        if not removable:
            return None
        # Duplicate detections can create several valid removals. Prefer to
        # discard the least confident box; all remaining positions stay exact.
        dropped = min(removable, key=lambda index: boxes[index]["confidence"])
        return boxes[:dropped] + boxes[dropped + 1:], "one_extra_box_removed"
    return None


def main() -> None:
    queue = [row for row in _read_csv(QUEUE) if row["status"] == "verified"]
    predictions = json.loads(PREDICTIONS.read_text(encoding="utf-8"))["rows"]
    by_crop = {Path(row["image"]).name: row for row in predictions}
    source_to_group = defaultdict(set)
    for row in _read_csv(GROUPS):
        source_to_group[Path(row["source"]).name].add(row["group_id"])

    model = get_character_model(PUBLIC_MODEL)
    character_to_class = {CHARACTER_MAP[name]: class_id
                          for class_id, name in model.names.items()}
    accepted, rejected = [], Counter()
    for row in queue:
        crop_name = row["crop"]
        reference = normalize_text(row["reference"])
        groups = source_to_group[row["source"]]
        if len(groups) != 1:
            rejected["ambiguous_source_group"] += 1
            continue
        if COMPLETE_PLATE_PATTERN.fullmatch(reference) is None or any(
            char not in character_to_class for char in reference
        ):
            rejected["unsupported_reference"] += 1
            continue
        saved = by_crop.get(crop_name)
        if saved is None:
            rejected["missing_predictions"] += 1
            continue
        aligned = align_boxes(reference, saved["raw_prediction"], saved["characters"])
        if aligned is None:
            rejected["uncertain_character_alignment"] += 1
            continue
        boxes, reason = aligned
        image_path = CROPS / crop_name
        image = cv2.imread(str(image_path))
        if image is None:
            rejected["unreadable_crop"] += 1
            continue
        height, width = image.shape[:2]
        labels = []
        for char, token in zip(reference, boxes):
            (x1, y1), (x2, y2) = token["box"]
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                labels = []
                break
            labels.append((character_to_class[char], (x1 + x2) / (2 * width),
                           (y1 + y2) / (2 * height), (x2 - x1) / width,
                           (y2 - y1) / height))
        if len(labels) != len(reference):
            rejected["invalid_box"] += 1
            continue
        accepted.append({"crop": crop_name, "source": row["source"],
                         "group_id": next(iter(groups)), "reference": reference,
                         "prediction": saved["raw_prediction"], "reason": reason,
                         "labels": labels, "letter": next(c for c in reference if not c.isdigit())})

    # Stratify by the one Arabic series letter and assign entire source groups.
    rng = random.Random(SEED)
    group_rows = defaultdict(list)
    for row in accepted:
        group_rows[row["group_id"]].append(row)
    by_letter = defaultdict(list)
    for group_id, rows in group_rows.items():
        by_letter[rows[0]["letter"]].append(group_id)
    validation_groups = set()
    for group_ids in by_letter.values():
        rng.shuffle(group_ids)
        validation_groups.update(group_ids[:max(1, round(len(group_ids) * .2))])

    manifest = []
    classes = Counter()
    for index, row in enumerate(sorted(accepted, key=lambda item: item["crop"]), 1):
        split = "val" if row["group_id"] in validation_groups else "train"
        stem = f"{index:04d}"
        image_source = CROPS / row["crop"]
        image_target = OUTPUT / "images" / split / f"{stem}{image_source.suffix.lower()}"
        label_target = OUTPUT / "labels" / split / f"{stem}.txt"
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_source, image_target)
        label_target.write_text("\n".join(
            f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            for class_id, x, y, w, h in row["labels"]
        ) + "\n", encoding="utf-8")
        classes.update(row["reference"])
        manifest.append({key: row[key] for key in
                         ("crop", "source", "group_id", "reference", "prediction", "reason")}
                        | {"split": split, "image": image_target.relative_to(ROOT).as_posix()})
    train_groups = {row["group_id"] for row in manifest if row["split"] == "train"}
    assert train_groups.isdisjoint(validation_groups)
    data_yaml = {"path": OUTPUT.as_posix(), "train": "images/train", "val": "images/val",
                 "names": [model.names[index] for index in sorted(model.names)]}
    (OUTPUT / "data.yaml").write_text(yaml.safe_dump(data_yaml, allow_unicode=True,
                                                       sort_keys=False), encoding="utf-8")
    with (OUTPUT / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    report = {
        "source_verified": len(queue),
        "accepted": len(accepted),
        "train_images": sum(row["split"] == "train" for row in manifest),
        "val_images": sum(row["split"] == "val" for row in manifest),
        "train_groups": len(train_groups),
        "val_groups": len(validation_groups),
        "accepted_reasons": dict(Counter(row["reason"] for row in accepted)),
        "rejected_reasons": dict(rejected),
        "character_counts": dict(classes),
        "seed": SEED,
        "data_yaml": (OUTPUT / "data.yaml").relative_to(ROOT).as_posix(),
        "warning": "Boîtes pseudo-annotées à partir du modèle initial; le texte est vérifié visuellement une seule fois.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
