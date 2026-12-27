"""Evaluate a detector on grouped splits and the available OCR references."""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from . import evaluate_pipeline as pipeline
from .prepare_dataset import ROOT
from .recognition import get_reader
from .recognition_yolo_chars import DEFAULT_MODEL as DEFAULT_CHARACTER_MODEL

DEFAULT_MODEL = ROOT / "models" / "plate_yolov8n_grouped_v2.pt"
DEFAULT_DATA = ROOT / "data" / "detection" / "grouped_v2"
DEFAULT_OUTPUT = ROOT / "results" / "phase6" / "grouped_v2_evaluation.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--easyocr", action="store_true",
                        help="Compare with EasyOCR only, without PP-OCRv5")
    parser.add_argument("--yolo-characters", action="store_true",
                        help="Evaluate the experimental Siinlab character detector fallback")
    parser.add_argument("--character-model", type=Path,
                        help="Character checkpoint to use with --yolo-characters")
    parser.add_argument("--secondary-character-model", type=Path,
                        help="Secondary checkpoint used only when the primary reading is incomplete")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    data_path = args.data if args.data.is_absolute() else ROOT / args.data
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    if not model_path.is_file():
        parser.error(f"Checkpoint absent : {model_path}")
    if not (data_path / "data.yaml").is_file():
        parser.error(f"Dataset absent : {data_path / 'data.yaml'}")
    if not 0 < args.confidence < 1 or not 0 < args.iou <= 1:
        parser.error("Les seuils confidence et IoU doivent être dans ]0, 1].")

    pipeline.DATA = data_path
    pipeline.OUT = output_path.parent
    model = YOLO(str(model_path))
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
    detection = pipeline.evaluate_detection(model, args.confidence, save_errors=False)
    reader = get_reader(("ar", "en"), gpu=True)
    ocr = pipeline.evaluate_ocr(model, reader, args.confidence, args.iou,
                                use_paddle=not args.easyocr,
                                use_yolo_chars=args.yolo_characters,
                                character_model=character_model)
    report = {
        "model": model_path.relative_to(ROOT).as_posix(),
        "dataset": data_path.relative_to(ROOT).as_posix(),
        "confidence": args.confidence,
        "iou_threshold": args.iou,
        "ocr_backend": ("paddle_yolo_chars_easyocr" if args.yolo_characters and not args.easyocr
                        else "yolo_chars_easyocr" if args.yolo_characters
                        else "easyocr" if args.easyocr else "paddle_with_easyocr_fallback"),
        "character_model": (str(args.character_model) if args.character_model else
                            DEFAULT_CHARACTER_MODEL.relative_to(ROOT).as_posix()
                            if args.yolo_characters else None),
        "secondary_character_model": (str(args.secondary_character_model)
                                      if args.secondary_character_model else None),
        "detection": detection,
        "ocr_pipeline": ocr,
        "note": ("YOLO est évalué sur les splits groupés. Les 13 transcriptions OCR "
                 "appartiennent au split valid, donc elles vérifient la chaîne sur "
                 "validation, pas un test OCR totalement indépendant."),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {key: value for key, value in report.items() if key not in {"detection", "ocr_pipeline"}}
    summary["detection"] = {key: value for key, value in detection.items() if key != "rows"}
    summary["ocr_pipeline"] = {key: value for key, value in ocr.items() if key != "rows"}
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
