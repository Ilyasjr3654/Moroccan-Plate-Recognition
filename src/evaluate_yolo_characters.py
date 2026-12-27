"""Evaluate a character detector on visually transcribed plate crops."""

import argparse
import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from .evaluate_ocr_corpus import score
from .recognition_yolo_chars import DEFAULT_MODEL, PUBLIC_MODEL, get_character_model, recognize_yolo_characters

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/recognition/annotation_queue.csv"
DEFAULT_CROPS = ROOT / "data/recognition/annotation_crops"
DEFAULT_OUTPUT = ROOT / "results/phase5/siinlab_yolo_chars_dev.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--crops", type=Path, default=DEFAULT_CROPS)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--split", choices=("train", "val"),
                        help="Filter a generated character fine-tuning manifest")
    args = parser.parse_args()
    manifest = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    crops = args.crops if args.crops.is_absolute() else ROOT / args.crops
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if not manifest.is_file() or not model_path.is_file():
        parser.error("Le manifeste et le checkpoint de caractères sont requis")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        annotations = list(csv.DictReader(stream))
    if not annotations:
        parser.error("Manifeste vide")
    if args.split and "split" not in annotations[0]:
        parser.error("Ce manifeste ne contient pas de colonne split")
    reviewed = [row for row in annotations
                if row.get("status", "verified") == "verified"
                and (not args.split or row["split"] == args.split)]
    if "crop" in annotations[0]:
        image_and_reference = [
            ((ROOT / row["image"]) if row.get("image") else
             (ROOT / row["crop"]) if "/" in row["crop"] else crops / row["crop"],
             row["reference"])
            for row in reviewed
        ]
    else:
        image_and_reference = [(ROOT / row["image"], row["text"]) for row in reviewed]
    if not image_and_reference:
        parser.error("Aucune transcription vérifiée")

    model = get_character_model() if model_path == DEFAULT_MODEL else YOLO(str(model_path))
    rows = []
    for index, (path, reference) in enumerate(image_and_reference, 1):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Image illisible : {path}")
        result = recognize_yolo_characters(image, model=model,
                                           confidence=args.confidence, imgsz=args.imgsz)
        rows.append({
            "image": path.relative_to(ROOT).as_posix(),
            "reference": reference,
            "prediction": result.formatted_text,
            "raw_prediction": result.normalized_text,
            "confidence": result.confidence,
            "format_complete": result.format_complete,
            "characters": [{"text": token.text, "confidence": token.confidence,
                            "box": token.box} for token in result.tokens],
        })
        if index % 25 == 0 or index == len(image_and_reference):
            print(f"{index}/{len(image_and_reference)}", flush=True)
    report = {
        "model": str(model_path.relative_to(ROOT)),
        "manifest": str(manifest.relative_to(ROOT)),
        "confidence": args.confidence,
        "imgsz": args.imgsz,
        "metrics": score(rows, "prediction"),
        "complete_format": sum(row["format_complete"] for row in rows),
        "note": ("Checkpoint public Siinlab." if model_path == PUBLIC_MODEL else
                 "Checkpoint du projet affiné depuis Siinlab.") +
                " Transcription selon le mapping publié; évaluation distincte du pipeline Streamlit.",
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
