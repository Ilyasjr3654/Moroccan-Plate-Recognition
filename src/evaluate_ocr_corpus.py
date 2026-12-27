"""Compare les lecteurs OCR sur les transcriptions relues de la file locale."""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

from .recognition import get_reader, normalize_text, recognize_variants, select_best_result
from .recognition_fields import recognize_fields, recognize_rectified
from .recognition_paddle import recognize_paddle_fields

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data" / "recognition" / "annotation_queue.csv"
DEFAULT_OUTPUT = ROOT / "results" / "phase5" / "reviewed_corpus_engines.json"


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def score(rows: list[dict], key: str) -> dict:
    pairs = [(normalize_text(row["reference"]), normalize_text(row[key])) for row in rows]
    if not pairs:
        return {"correct": 0, "total": 0, "exact_match": None,
                "character_error_rate": None, "coverage": None}
    errors = sum(edit_distance(reference, prediction) for reference, prediction in pairs)
    characters = sum(len(reference) for reference, _ in pairs)
    return {
        "correct": sum(reference == prediction for reference, prediction in pairs),
        "total": len(pairs),
        "exact_match": sum(reference == prediction for reference, prediction in pairs) / len(pairs),
        "character_error_rate": errors / characters if characters else None,
        "coverage": sum(bool(prediction) for _, prediction in pairs) / len(pairs),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Use EasyOCR on CPU")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with QUEUE.open(encoding="utf-8-sig", newline="") as stream:
        annotations = list(csv.DictReader(stream))
    reviewed = [row for row in annotations if row["status"] == "verified"]
    if not reviewed:
        parser.error("Aucune transcription verified dans annotation_queue.csv")

    easy_reader = get_reader(("ar", "en"), gpu=not args.cpu)
    results = []
    for index, row in enumerate(reviewed, 1):
        crop_path = ROOT / "data" / "recognition" / "annotation_crops" / row["crop"]
        image = cv2.imread(str(crop_path))
        if image is None:
            raise ValueError(f"Image illisible : {crop_path}")

        paddle = recognize_paddle_fields(image)
        variants = recognize_variants(image, reader=easy_reader, gpu=not args.cpu)
        easy = select_best_result(variants)
        rectified = recognize_rectified(image, arabic=easy_reader, gpu=not args.cpu)
        fields = recognize_fields(image, arabic=easy_reader, gpu=not args.cpu)
        candidates = variants + [rectified]
        if fields is not None:
            candidates.append(fields)
        application = paddle if paddle is not None else select_best_result(candidates)
        results.append({
            "crop": row["crop"],
            "source": row["source"],
            "reference": row["reference"],
            "paddle_prediction": paddle.formatted_text if paddle else "",
            "paddle_confidence": paddle.confidence if paddle else 0.0,
            "easyocr_prediction": easy.formatted_text,
            "easyocr_confidence": easy.confidence,
            "application_prediction": application.formatted_text,
            "application_confidence": application.confidence,
            "application_backend": "pp_ocrv5_fields" if paddle is not None else "easyocr_fallback",
        })
        if index % 10 == 0 or index == len(reviewed):
            print(f"{index}/{len(reviewed)}", flush=True)

    report = {
        "total_queue": len(annotations),
        "verified_annotations": len(reviewed),
        "unreadable_annotations": sum(row["status"] == "unreadable" for row in annotations),
        "pending_annotations": sum(row["status"] == "pending" for row in annotations),
        "metrics": {
            "pp_ocrv5_fields": score(results, "paddle_prediction"),
            "easyocr_best_of_variants": score(results, "easyocr_prediction"),
            "application_default": score(results, "application_prediction"),
        },
        "annotation_note": (
            "Transcriptions visuellement relues par une seule personne; pas de double annotation. "
            "Ces chiffres sont exploratoires et ne remplacent pas le holdout separe."
        ),
        "results": results,
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), **{k: v for k, v in report.items()
                                             if k != "results"}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
