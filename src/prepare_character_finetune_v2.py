"""Extend the character training set with conservatively aligned hard crops.

The first fine-tuned model proposes boxes for previously rejected training
crops. The original 30 validation crops are copied unchanged, and test groups
are never used. Character boxes are still pseudo-labels, not manual labels.
"""

import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

from .prepare_character_finetune import align_boxes
from .recognition import COMPLETE_PLATE_PATTERN, normalize_text
from .recognition_yolo_chars import CHARACTER_MAP, DEFAULT_MODEL, get_character_model

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data/recognition/character_finetune_v1"
OUTPUT = ROOT / "data/recognition/character_finetune_v2"
QUEUE = ROOT / "data/recognition/annotation_queue.csv"
PREDICTIONS = ROOT / "results/phase5/character_finetune_dev_all_v1.json"
GROUPS = ROOT / "data/detection/grouped_v2/split_manifest.csv"
TEST = ROOT / "data/recognition/grouped_test/transcriptions.csv"
CROPS = ROOT / "data/recognition/annotation_crops"
REPORT = ROOT / "results/phase5/character_finetune_v2_selection.json"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def label_lines(reference: str, boxes: list[dict], image_shape: tuple[int, int],
                character_to_class: dict[str, int]) -> list[str] | None:
    height, width = image_shape
    lines = []
    for character, token in zip(reference, boxes):
        (x1, y1), (x2, y2) = token["box"]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        lines.append(
            f"{character_to_class[character]} {(x1 + x2) / (2 * width):.6f} "
            f"{(y1 + y2) / (2 * height):.6f} {(x2 - x1) / width:.6f} "
            f"{(y2 - y1) / height:.6f}"
        )
    return lines if len(lines) == len(reference) else None


def main() -> None:
    v1_rows = read_csv(V1 / "manifest.csv")
    queue = [row for row in read_csv(QUEUE) if row["status"] == "verified"]
    predictions = {
        Path(row["image"]).name: row
        for row in json.loads(PREDICTIONS.read_text(encoding="utf-8"))["rows"]
    }
    group_info = defaultdict(set)
    for row in read_csv(GROUPS):
        group_info[Path(row["source"]).name].add((row["group_id"], row["grouped_split"]))
    test_groups = {row["group_id"] for row in read_csv(TEST)}
    val_groups = {row["group_id"] for row in v1_rows if row["split"] == "val"}
    v1_crops = {row["crop"] for row in v1_rows}
    model = get_character_model(DEFAULT_MODEL)
    character_to_class = {
        CHARACTER_MAP[name]: class_id for class_id, name in model.names.items()
    }

    candidates = []
    rejected = Counter()
    for row in queue:
        if row["crop"] in v1_crops:
            continue
        reference = normalize_text(row["reference"])
        info = group_info[row["source"]]
        if len(info) != 1:
            rejected["ambiguous_or_missing_group"] += 1
            continue
        group_id, grouped_split = next(iter(info))
        if grouped_split != "train" or group_id in val_groups or group_id in test_groups:
            rejected["held_out_group"] += 1
            continue
        if COMPLETE_PLATE_PATTERN.fullmatch(reference) is None or any(
            character not in character_to_class for character in reference
        ):
            rejected["unsupported_reference"] += 1
            continue
        prediction = predictions.get(row["crop"])
        if prediction is None:
            rejected["missing_prediction"] += 1
            continue
        aligned = align_boxes(reference, prediction["raw_prediction"],
                              prediction["characters"])
        if aligned is None:
            rejected["uncertain_character_alignment"] += 1
            continue
        image = cv2.imread(str(CROPS / row["crop"]))
        if image is None:
            rejected["unreadable_crop"] += 1
            continue
        boxes, reason = aligned
        labels = label_lines(reference, boxes, image.shape[:2], character_to_class)
        if labels is None:
            rejected["invalid_box"] += 1
            continue
        candidates.append({
            "crop": row["crop"], "source": row["source"], "group_id": group_id,
            "reference": reference, "prediction": prediction["raw_prediction"],
            "reason": reason, "labels": labels,
        })

    manifest = []
    for row in v1_rows:
        source = ROOT / row["image"]
        target = OUTPUT / "images" / row["split"] / source.name
        source_label = V1 / "labels" / row["split"] / (source.stem + ".txt")
        target_label = OUTPUT / "labels" / row["split"] / (source.stem + ".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        shutil.copy2(source_label, target_label)
        manifest.append({**row, "image": target.relative_to(ROOT).as_posix(),
                         "origin": "v1"})

    for index, row in enumerate(sorted(candidates, key=lambda item: item["crop"]),
                                len(v1_rows) + 1):
        stem = f"{index:04d}"
        source = CROPS / row["crop"]
        target = OUTPUT / "images/train" / f"{stem}{source.suffix.lower()}"
        label = OUTPUT / "labels/train" / f"{stem}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        label.write_text("\n".join(row["labels"]) + "\n", encoding="utf-8")
        manifest.append({key: row[key] for key in
                         ("crop", "source", "group_id", "reference", "prediction", "reason")}
                        | {"split": "train", "image": target.relative_to(ROOT).as_posix(),
                           "origin": "v1_hard_pseudo_boxes"})

    train_groups = {row["group_id"] for row in manifest if row["split"] == "train"}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    data_yaml = {"path": OUTPUT.as_posix(), "train": "images/train", "val": "images/val",
                 "names": [model.names[index] for index in sorted(model.names)]}
    (OUTPUT / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    with (OUTPUT / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    report = {
        "source_verified": len(queue),
        "v1_train": sum(row["split"] == "train" for row in v1_rows),
        "v1_val_unchanged": sum(row["split"] == "val" for row in v1_rows),
        "new_hard_train": len(candidates),
        "train_images": sum(row["split"] == "train" for row in manifest),
        "val_images": sum(row["split"] == "val" for row in manifest),
        "new_reasons": dict(Counter(row["reason"] for row in candidates)),
        "rejected_reasons": dict(rejected),
        "train_val_group_overlap": len(train_groups & val_groups),
        "train_test_group_overlap": len(train_groups & test_groups),
        "val_test_group_overlap": len(val_groups & test_groups),
        "note": "Text labels visually reviewed once; character boxes proposed by v1. Test groups excluded.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
