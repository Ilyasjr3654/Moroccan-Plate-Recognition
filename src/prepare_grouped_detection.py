"""Build leakage-aware YOLO splits from the local Roboflow export.

Source stems, frames from the same video family, and near-identical images
are kept in one split. The original train/valid/test folders are read-only.
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from .prepare_dataset import DATA

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "valid", "test")
NEAR_DUPLICATE_DISTANCE = 2
VIDEO_FAMILY = re.compile(r"^(VID.*?WA\d+)(?:[-_]\d+)?$", re.IGNORECASE)


class UnionFind:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, first, second):
        root_a, root_b = self.find(first), self.find(second)
        if root_a != root_b:
            self.parent[root_b] = root_a


def source_stem(path: Path) -> str:
    """Remove Roboflow's file hash while preserving video frame suffixes."""
    return re.sub(r"_jpg\.rf\.[^.]+$", "", path.stem)


def perceptual_hash(path: Path) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Image illisible : {path}")
    dct = cv2.dct(cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
                  .astype(np.float32))[:8, :8].flatten()
    median = float(np.median(dct[1:]))
    result = 0
    for value in dct:
        result = (result << 1) | int(value > median)
    return result


def structural_similarity(first: Path, second: Path) -> float:
    image_a = cv2.imread(str(first), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    image_b = cv2.imread(str(second), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    if image_a.shape != image_b.shape:
        image_b = cv2.resize(image_b, (image_a.shape[1], image_a.shape[0]),
                             interpolation=cv2.INTER_AREA)
    mean_a = cv2.GaussianBlur(image_a, (11, 11), 1.5)
    mean_b = cv2.GaussianBlur(image_b, (11, 11), 1.5)
    var_a = cv2.GaussianBlur(image_a * image_a, (11, 11), 1.5) - mean_a * mean_a
    var_b = cv2.GaussianBlur(image_b * image_b, (11, 11), 1.5) - mean_b * mean_b
    covariance = cv2.GaussianBlur(image_a * image_b, (11, 11), 1.5) - mean_a * mean_b
    numerator = (2 * mean_a * mean_b + 6.5025) * (2 * covariance + 58.5225)
    denominator = ((mean_a * mean_a + mean_b * mean_b + 6.5025)
                   * (var_a + var_b + 58.5225))
    return float(np.mean(numerator / denominator))


def validate_label(path: Path) -> int:
    count = 0
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5 or values[0] != "0":
            raise ValueError(f"{path}:{number}: une boîte YOLO classe 0 attendue")
        try:
            coordinates = [float(value) for value in values[1:]]
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: coordonnées invalides") from exc
        if (not all(np.isfinite(value) and 0 <= value <= 1 for value in coordinates)
                or coordinates[2] <= 0 or coordinates[3] <= 0):
            raise ValueError(f"{path}:{number}: boîte hors limites ou vide")
        count += 1
    if count == 0:
        raise ValueError(f"Annotation vide : {path}")
    return count


def read_sources():
    sources = defaultdict(lambda: {"files": [], "splits": set()})
    for split in SPLITS:
        image_dir = DATA / split / "images"
        label_dir = DATA / split / "labels"
        images = sorted(image_dir.glob("*.jpg"))
        if not images:
            raise ValueError(f"Images absentes : {image_dir}")
        labels = {path.stem for path in label_dir.glob("*.txt")}
        if labels != {path.stem for path in images}:
            raise ValueError(f"Images et labels non appariés dans {split}")
        for image in images:
            label = label_dir / f"{image.stem}.txt"
            validate_label(label)
            stem = source_stem(image)
            sources[stem]["files"].append({"image": image, "label": label,
                                            "split": split,
                                            "phash": perceptual_hash(image)})
            sources[stem]["splits"].add(split)
    return sources


def build_groups(sources):
    stems = sorted(sources)
    groups = UnionFind(stems)
    video_families = defaultdict(list)
    for stem in stems:
        match = VIDEO_FAMILY.fullmatch(stem)
        if match:
            video_families[match.group(1).lower()].append(stem)
    for members in video_families.values():
        for stem in members[1:]:
            groups.union(members[0], stem)

    near_pairs = []
    hashes = {stem: [item["phash"] for item in sources[stem]["files"]]
              for stem in stems}
    for index, first in enumerate(stems):
        for second in stems[index + 1:]:
            distance = min((hash_a ^ hash_b).bit_count()
                           for hash_a in hashes[first] for hash_b in hashes[second])
            if distance <= NEAR_DUPLICATE_DISTANCE:
                near_pairs.append({"first": first, "second": second,
                                   "distance": distance,
                                   "first_splits": sorted(sources[first]["splits"]),
                                   "second_splits": sorted(sources[second]["splits"])})
                groups.union(first, second)

    components = defaultdict(list)
    for stem in stems:
        components[groups.find(stem)].append(stem)
    return components, near_pairs


def component_split(stems, sources):
    old_splits = set().union(*(sources[stem]["splits"] for stem in stems))
    if "test" in old_splits:
        return "test", old_splits
    if "valid" in old_splits:
        return "valid", old_splits
    return "train", old_splits


def choose_eval_files(stems, sources):
    """Use one file per source stem and collapse verified pHash/SSIM duplicates."""
    selected = []
    dropped = []
    for stem in sorted(stems):
        item = min(sources[stem]["files"], key=lambda value: value["image"].name)
        duplicate = None
        for previous in selected:
            distance = (item["phash"] ^ previous["phash"]).bit_count()
            if distance == 0 and structural_similarity(item["image"], previous["image"]) >= 0.90:
                duplicate = previous
                break
        if duplicate is None:
            selected.append(item)
        else:
            dropped.append({"image": item["image"].relative_to(DATA).as_posix(),
                            "duplicate_of": duplicate["image"].relative_to(DATA).as_posix(),
                            "reason": "same perceptual hash and SSIM >= 0.90"})
    return selected, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "grouped_v2")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output = output.resolve()
    data_root = DATA.resolve()
    if not output.is_relative_to(data_root):
        parser.error("Le dossier de sortie doit rester sous data/detection.")
    if output.exists():
        parser.error(f"Le dossier de sortie existe déjà : {output}")

    sources = read_sources()
    components, near_pairs = build_groups(sources)
    assignment = {}
    report_groups = []
    for stems in components.values():
        target, old_splits = component_split(stems, sources)
        group_id = hashlib.sha1("\n".join(sorted(stems)).encode("utf-8")).hexdigest()[:12]
        for stem in stems:
            assignment[stem] = (target, group_id)
        report_groups.append({"group_id": group_id, "assigned_split": target,
                              "original_splits": sorted(old_splits),
                              "source_stem_count": len(stems),
                              "source_stems": sorted(stems)})

    split_rows = []
    dropped = []
    counts = {split: Counter() for split in SPLITS}
    with tempfile.TemporaryDirectory(prefix="grouped_detection_", dir=DATA) as temporary:
        staging = Path(temporary) / "dataset"
        for split in SPLITS:
            for subdir in ("images", "labels"):
                (staging / split / subdir).mkdir(parents=True, exist_ok=True)

        for stems in components.values():
            target, old_splits = component_split(stems, sources)
            if target == "train":
                selected = [item for stem in stems for item in sources[stem]["files"]]
                removed = []
            else:
                selected, removed = choose_eval_files(stems, sources)
                dropped.extend(removed)
                selected_ids = {id(item) for item in selected}
                for stem in stems:
                    for item in sources[stem]["files"]:
                        if id(item) not in selected_ids:
                            split_rows.append({"source": item["image"].relative_to(DATA).as_posix(),
                                               "group_id": assignment[stem][1],
                                               "original_split": item["split"],
                                               "grouped_split": target,
                                               "included": "false",
                                               "reason": "one image per source stem in evaluation"})
            for item in selected:
                image_dest = staging / target / "images" / item["image"].name
                label_dest = staging / target / "labels" / item["image"].with_suffix(".txt").name
                if image_dest.exists() or label_dest.exists():
                    raise ValueError(f"Nom de fichier répété dans le nouveau split : {image_dest.name}")
                shutil.copy2(item["image"], image_dest)
                shutil.copy2(item["label"], label_dest)
                counts[target]["images"] += 1
                counts[target]["boxes"] += validate_label(label_dest)
                split_rows.append({"source": item["image"].relative_to(DATA).as_posix(),
                                   "group_id": assignment[source_stem(item["image"])][1],
                                   "original_split": item["split"],
                                   "grouped_split": target,
                                   "included": "true", "reason": "source group"})

        config = {"train": "train/images", "val": "valid/images",
                  "test": "test/images", "nc": 1, "names": ["License-Plate"]}
        (staging / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False),
                                           encoding="utf-8")
        with (staging / "split_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["source", "group_id", "original_split",
                                                        "grouped_split", "included", "reason"])
            writer.writeheader()
            writer.writerows(split_rows)
        for split in SPLITS:
            images = list((staging / split / "images").glob("*.jpg"))
            labels = list((staging / split / "labels").glob("*.txt"))
            if len(images) != len(labels) or len(images) != counts[split]["images"]:
                raise ValueError(f"Appariement images/labels incorrect dans {split}")
        staging.rename(output)

    report = {
        "source_root": DATA.relative_to(ROOT).as_posix(),
        "output": output.relative_to(ROOT).as_posix(),
        "group_rules": ["same normalized source stem", "same video family",
                         f"perceptual hash Hamming distance <= {NEAR_DUPLICATE_DISTANCE}"],
        "original_images": {split: len(list((DATA / split / "images").glob("*.jpg")))
                            for split in SPLITS},
        "grouped_images_and_boxes": {split: dict(counts[split]) for split in SPLITS},
        "component_count": len(components),
        "components_crossing_original_splits": sum(
            len(group["original_splits"]) > 1 for group in report_groups),
        "near_pairs": near_pairs,
        "evaluation_exact_duplicates_dropped": dropped,
        "groups": report_groups,
        "note": ("Groups containing original test examples remain in test; otherwise groups "
                 "containing original validation examples remain in validation. The rest train. "
                 "Evaluation keeps one image per normalized source stem and drops verified "
                 "same-image duplicates."),
    }
    report_path = output / "grouping_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"groups", "near_pairs", "evaluation_exact_duplicates_dropped"}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
