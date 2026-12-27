"""Mesure l'augmentation des champs PP-OCR sur le holdout de bout en bout.

Les transformations ne sont appliquées qu'aux champs pour lesquels PP-OCR
échoue à produire une valeur structurellement valide. Ce script reste un outil
d'évaluation : il ne change pas le comportement de l'application.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .detection import DEFAULT_MODEL, detect
from .evaluate_pipeline import box_from_line, iou
from .prepare_dataset import DATA, ROOT
from .recognition import get_reader, normalize_text, recognize_plate
from .recognition_paddle import (
    ARABIC_LETTERS,
    _clean_arabic_field,
    _predict,
    get_paddle_readers,
    recognize_paddle_fields,
)
from .plate_layout import rectify_plate, split_plate_fields
from .validate_recognition import edit_distance

MANIFEST = ROOT / "results" / "phase5" / "holdout" / "transcriptions.csv"
DEFAULT_OUTPUT = ROOT / "results" / "phase5" / "holdout" / "paddle_variants_yolo.json"


def field_variants(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Construit des vues simples, non apprises, du même champ OCR."""
    variants = [("original", image)]
    enlarged = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    enlarged_3x = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(image)
    clahe_2x = cv2.resize(clahe, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    bordered = cv2.copyMakeBorder(enlarged, 12, 12, 12, 12,
                                  cv2.BORDER_CONSTANT, value=255)
    bordered_clahe = cv2.copyMakeBorder(clahe_2x, 12, 12, 12, 12,
                                        cv2.BORDER_CONSTANT, value=255)
    _, binary = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary_2x = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    variants.extend([
        ("upscale_2x", enlarged),
        ("upscale_3x", enlarged_3x),
        ("clahe", clahe),
        ("clahe_upscale_2x", clahe_2x),
        ("border_upscale_2x", bordered),
        ("border_clahe_upscale_2x", bordered_clahe),
        ("otsu_upscale_2x", binary_2x),
    ])
    return variants


def read_field(readers, image: np.ndarray, field_index: int):
    reader = readers[1] if field_index == 1 else readers[0]
    text, confidence = _predict(reader, image)
    if field_index == 1:
        text = _clean_arabic_field(text)
        valid = len(text) == 1 and text in ARABIC_LETTERS
    else:
        limit = 5 if field_index == 0 else 2
        valid = text.isascii() and text.isdigit() and 1 <= len(text) <= limit
    return text, confidence, valid


def augmented_paddle(plate: np.ndarray, readers) -> tuple[object | None, dict]:
    """Reruns only invalid PP fields and picks the valid read with max confidence."""
    gray = rectify_plate(plate)
    boxes = split_plate_fields(gray)
    if len(boxes) != 3:
        return None, {"reason": "field_split_failed", "attempted_fields": []}

    selected: list[tuple[str, float]] = []
    attempted = []
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        crop = gray[y1:y2, x1:x2]
        if crop.size == 0:
            return None, {"reason": "empty_field", "attempted_fields": attempted}
        base_text, base_confidence, base_valid = read_field(readers, crop, index)
        if base_valid:
            selected.append((base_text, base_confidence))
            continue

        candidates = []
        for name, variant in field_variants(crop)[1:]:
            text, confidence, valid = read_field(readers, variant, index)
            if valid:
                candidates.append((float(confidence), name, text))
        attempted.append(index)
        if not candidates:
            return None, {"reason": "no_valid_variant", "attempted_fields": attempted}
        confidence, name, text = max(candidates)
        selected.append((text, confidence))
        attempted[-1] = {"field": index, "chosen_variant": name,
                         "confidence": confidence, "candidate_count": len(candidates)}

    text = "".join(value for value, _ in selected)
    from .recognition import OCRToken, RecognitionResult
    tokens = [OCRToken(value, confidence, []) for value, confidence in selected]
    result = RecognitionResult(text, text, float(np.mean([c for _, c in selected])),
                               tokens, "paddle_fields_augmented")
    return result, {"reason": "complete", "attempted_fields": attempted}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Checkpoint YOLO à utiliser pour les crops du holdout")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    if not 0 < args.confidence < 1 or not 0 < args.iou <= 1:
        parser.error("Les seuils confidence et iou doivent être dans ]0, 1].")
    if not model_path.is_file():
        parser.error(f"Modèle YOLO absent : {model_path}")

    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["status"] == "verified"]
    if not rows:
        parser.error(f"Aucune référence vérifiée dans {MANIFEST}")

    model = YOLO(str(model_path))
    easy_reader = get_reader(("ar", "en"), gpu=True)
    paddle_readers = get_paddle_readers()
    results = []
    variant_counts = Counter()
    for index, row in enumerate(rows, 1):
        source = DATA / row["source"]
        vehicle = cv2.imread(str(source))
        if vehicle is None:
            raise ValueError(f"Image source illisible : {source}")
        detections = detect(vehicle, model, args.confidence)
        label = source.parent.parent / "labels" / f"{source.stem}.txt"
        truth = [box_from_line(line, vehicle.shape[1], vehicle.shape[0])
                 for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        best = max(((iou((item.x1, item.y1, item.x2, item.y2), box), item)
                    for item in detections for box in truth), default=(0.0, None),
                   key=lambda candidate: candidate[0])
        prediction = augmented = None
        detail = {"reason": "no_matching_detection", "attempted_fields": []}
        if best[1] is not None and best[0] >= args.iou:
            crop = best[1].crop
            base = recognize_paddle_fields(crop)
            if base is None:
                fallback = recognize_plate(crop, reader=easy_reader, gpu=True,
                                           use_paddle=False)
                prediction = fallback
                augmented, detail = augmented_paddle(crop, paddle_readers)
                if augmented is None:
                    augmented = fallback
            else:
                prediction = base
                augmented = base
        reference = normalize_text(row["reference"])
        base_text = normalize_text(prediction.formatted_text) if prediction else ""
        augmented_text = normalize_text(augmented.formatted_text) if augmented else ""
        for item in detail.get("attempted_fields", []):
            if isinstance(item, dict):
                variant_counts[item["chosen_variant"]] += 1
        results.append({
            "source": row["source"], "reference": row["reference"],
            "best_detection_iou": best[0],
            "matched": best[1] is not None and best[0] >= args.iou,
            "baseline": prediction.formatted_text if prediction else "",
            "augmented": augmented.formatted_text if augmented else "",
            "baseline_exact": base_text == reference,
            "augmented_exact": augmented_text == reference,
            "variant_detail": detail,
        })
        print(f"{index}/{len(rows)}", flush=True)

    reference_chars = sum(len(normalize_text(row["reference"])) for row in results)
    matched = sum(row["matched"] for row in results)
    report = {
        "model": model_path.relative_to(ROOT).as_posix(),
        "plates": len(rows), "matched_detections": matched,
        "baseline_exact": sum(row["baseline_exact"] for row in results),
        "augmented_exact": sum(row["augmented_exact"] for row in results),
        "baseline_cer": sum(edit_distance(normalize_text(row["reference"]),
                                          normalize_text(row["baseline"]))
                            for row in results) / reference_chars if reference_chars else None,
        "augmented_cer": sum(edit_distance(normalize_text(row["reference"]),
                                            normalize_text(row["augmented"]))
                              for row in results) / reference_chars if reference_chars else None,
        "variant_selections": dict(variant_counts),
        "note": ("Holdout de 13 plaques du split valid, évalué sur le crop YOLO. "
                 "Le holdout est petit et ses références ont été relues une seule fois. "
                 "Cette expérience n'intègre aucune transformation dans l'application."),
        "results": results,
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
