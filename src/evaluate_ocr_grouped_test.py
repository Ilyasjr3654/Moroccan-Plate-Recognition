"""Evaluate the complete ALPR pipeline on newly transcribed grouped test images.

The CSV is prepared by visual reading only. Run this evaluator once after model
selection; using its errors to tune the model would turn this test into validation.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from .detection import DEFAULT_MODEL, detect
from .evaluate_ocr_corpus import edit_distance
from .recognition import get_reader, normalize_text, recognize_plate
from .recognition_yolo_chars import DEFAULT_MODEL as DEFAULT_CHARACTER_MODEL

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/recognition/grouped_test/transcriptions.csv"
DEFAULT_OUTPUT = ROOT / "results/phase6/grouped_test_ocr.json"


def box_iou(left: list[int], right: list[int]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    area_left = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    area_right = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    union = area_left + area_right - overlap
    return overlap / union if union else 0.0


def metrics(rows: list[dict]) -> dict:
    total_chars = sum(len(normalize_text(row["reference"])) for row in rows)
    errors = sum(edit_distance(normalize_text(row["reference"]),
                               normalize_text(row["prediction"])) for row in rows)
    exact = sum(normalize_text(row["reference"]) == normalize_text(row["prediction"])
                for row in rows)
    return {
        "exact": exact,
        "total": len(rows),
        "exact_match": exact / len(rows) if rows else None,
        "character_error_rate": errors / total_chars if total_chars else None,
        "matched_detection": sum(row["matched_detection"] for row in rows),
        "needs_review": sum(row["needs_review"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--easyocr", action="store_true")
    parser.add_argument("--yolo-characters", action="store_true")
    parser.add_argument("--character-model", type=Path,
                        help="Checkpoint used with --yolo-characters")
    parser.add_argument("--secondary-character-model", type=Path,
                        help="Secondary checkpoint used only when the primary reading is incomplete")
    args = parser.parse_args()
    manifest = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if not manifest.is_file() or not model_path.is_file():
        parser.error("Le manifeste OCR et le checkpoint de détection sont requis")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        annotations = list(csv.DictReader(stream))
    verified = [row for row in annotations if row["status"] == "verified"]
    if not verified:
        parser.error("Aucune transcription vérifiée dans le manifeste")

    detector = YOLO(str(model_path))
    character_model = None
    if args.character_model:
        if not args.yolo_characters:
            parser.error("--character-model exige --yolo-characters")
        character_path = (args.character_model if args.character_model.is_absolute()
                          else ROOT / args.character_model)
        if not character_path.is_file():
            parser.error(f"Checkpoint de caractères absent : {character_path}")
        character_model = YOLO(str(character_path))
    if args.secondary_character_model:
        if not args.yolo_characters:
            parser.error("--secondary-character-model exige --yolo-characters")
        secondary_path = (args.secondary_character_model
                          if args.secondary_character_model.is_absolute()
                          else ROOT / args.secondary_character_model)
        if not secondary_path.is_file():
            parser.error(f"Checkpoint secondaire absent : {secondary_path}")
        character_model = (character_model, YOLO(str(secondary_path)))
    gpu = torch.cuda.is_available()
    reader = get_reader(("ar", "en"), gpu=gpu)
    results = []
    for index, row in enumerate(verified, 1):
        image_path = ROOT / row["source"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Image source illisible : {image_path}")
        expected = json.loads(row["annotation_xyxy"])
        if len(expected) != 4 or not all(isinstance(value, int) for value in expected):
            raise ValueError(f"Boîte invalide : {row['annotation_xyxy']}")
        detections = detect(image, detector, confidence=args.confidence)
        selected = max(detections,
                       key=lambda item: box_iou(expected,
                                                [item.x1, item.y1, item.x2, item.y2]),
                       default=None)
        overlap = (box_iou(expected, [selected.x1, selected.y1, selected.x2, selected.y2])
                   if selected is not None else 0.0)
        matched = selected is not None and overlap >= args.iou
        reading = (recognize_plate(selected.crop, reader=reader, gpu=gpu,
                                   use_paddle=not args.easyocr,
                                   use_yolo_chars=args.yolo_characters,
                                   character_model=character_model)
                   if matched else None)
        results.append({
            "source": row["source"],
            "crop": row["crop"],
            "reference": row["reference"],
            "prediction": reading.formatted_text if reading else "",
            "raw_prediction": reading.normalized_text if reading else "",
            "matched_detection": matched,
            "detection_iou": overlap,
            "detection_confidence": selected.confidence if selected else 0.0,
            "ocr_confidence": reading.confidence if reading else 0.0,
            "ocr_variant": reading.variant if reading else "none",
            "needs_review": reading.needs_review if reading else False,
            "group_id": row.get("group_id", ""),
        })
        print(f"{index}/{len(verified)}", flush=True)

    report = {
        "model": str(model_path.relative_to(ROOT)),
        "manifest": str(manifest.relative_to(ROOT)),
        "ocr_backend": ("paddle_yolo_chars_easyocr" if args.yolo_characters and not args.easyocr
                        else "yolo_chars_easyocr" if args.yolo_characters
                        else "easyocr" if args.easyocr else "paddle_with_easyocr_fallback"),
        "character_model": (str(args.character_model) if args.character_model else
                            DEFAULT_CHARACTER_MODEL.relative_to(ROOT).as_posix()
                            if args.yolo_characters else None),
        "secondary_character_model": (str(args.secondary_character_model)
                                      if args.secondary_character_model else None),
        "confidence": args.confidence,
        "iou_threshold": args.iou,
        "verified": len(verified),
        "unreadable": sum(row["status"] == "unreadable" for row in annotations),
        "metrics": metrics(results),
        "annotation_note": "Références visuellement relues une seule fois, sans seconde annotation indépendante.",
        "evaluation_note": ("Test issu du split groupé test. La réutilisation de ce contrôle "
                            "pour comparer des variantes retire son caractère aveugle; "
                            "ne pas présenter ce score comme une estimation indépendante."),
        "external_training_note": ("Le jeu d'entraînement du checkpoint Siinlab n'a pas pu être audité; "
                                   "un recouvrement avec ces images reste possible."
                                   if args.yolo_characters else None),
        "rows": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
