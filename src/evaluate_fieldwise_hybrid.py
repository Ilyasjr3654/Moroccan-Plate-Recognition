"""Compare PP-OCR field reads with the existing complete EasyOCR fallback.

Thresholds are selected on the 213 development crops and then evaluated on
the 13 held-out vehicle images using YOLO-predicted plate crops. Nothing here
changes the application behavior.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from .detection import DEFAULT_MODEL, detect
from .evaluate_pipeline import box_from_line, iou
from .evaluate_paddle_field_variants import read_field
from .prepare_dataset import DATA, ROOT
from .recognition import get_reader, normalize_text, recognize_plate
from .recognition_paddle import get_paddle_readers, recognize_paddle_fields
from .plate_layout import rectify_plate, split_plate_fields
from .validate_recognition import edit_distance

DEVELOPMENT_REPORT = ROOT / "results" / "phase5" / "reviewed_corpus_engines.json"
HOLDOUT_MANIFEST = ROOT / "results" / "phase5" / "holdout" / "transcriptions.csv"
DEFAULT_OUTPUT = ROOT / "results" / "phase5" / "fieldwise_hybrid_experiment.json"
THRESHOLDS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def parse_fields(text: str) -> tuple[str, str, str] | None:
    """Read a canonical display string as serial, Arabic letter and region."""
    if "|" not in text:
        return None
    fields = tuple(normalize_text(part) for part in text.split("|"))
    if len(fields) != 3:
        return None
    serial, letter, region = fields
    if not (serial.isascii() and serial.isdigit() and 1 <= len(serial) <= 5):
        return None
    if len(letter) != 1 or not ("\u0621" <= letter <= "\u063a" or "\u0641" <= letter <= "\u064a"):
        return None
    if not (region.isascii() and region.isdigit() and 1 <= len(region) <= 2):
        return None
    return serial, letter, region


def read_raw_paddle_fields(plate, readers):
    gray = rectify_plate(plate)
    boxes = split_plate_fields(gray)
    if len(boxes) != 3:
        return None
    outputs = []
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        if x2 <= x1 or y2 <= y1:
            return None
        outputs.append(read_field(readers, gray[y1:y2, x1:x2], index))
    return outputs


def merge_fields(fallback, pp_fields, threshold):
    parsed = parse_fields(fallback)
    if parsed is None or pp_fields is None:
        return fallback, []
    merged = list(parsed)
    used = []
    for index, (text, confidence, valid) in enumerate(pp_fields):
        if valid and confidence >= threshold:
            merged[index] = text
            used.append(index)
    return " | ".join(merged), used


def metrics(rows, prediction_key):
    chars = sum(len(normalize_text(row["reference"])) for row in rows)
    errors = sum(edit_distance(normalize_text(row["reference"]),
                               normalize_text(row[prediction_key])) for row in rows)
    exact = sum(normalize_text(row["reference"]) == normalize_text(row[prediction_key])
                for row in rows)
    return {"exact": exact, "total": len(rows), "exact_match": exact / len(rows) if rows else None,
            "character_error_rate": errors / chars if chars else None}


def load_development(readers):
    source = json.loads(DEVELOPMENT_REPORT.read_text(encoding="utf-8"))
    output = []
    for row in source["results"]:
        image_path = ROOT / "data" / "recognition" / "annotation_crops" / row["crop"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Crop OCR illisible : {image_path}")
        pp = read_raw_paddle_fields(image, readers)
        predictions = {}
        selected = {}
        for threshold in THRESHOLDS:
            merged, used = merge_fields(row["application_prediction"], pp, threshold)
            predictions[str(threshold)] = merged
            selected[str(threshold)] = used
        output.append({"reference": row["reference"],
                       "baseline": row["application_prediction"],
                       "predictions": predictions, "selected_fields": selected})
    return output


def choose_threshold(development):
    scored = []
    for threshold in THRESHOLDS:
        rows = [{"reference": item["reference"],
                 "prediction": item["predictions"][str(threshold)]}
                for item in development]
        measured = metrics(rows, "prediction")
        scored.append({"threshold": threshold, **measured})
    # Prefer exact plates, then lower character error, then the stricter gate.
    selected = max(scored, key=lambda row: (row["exact_match"],
                                             -row["character_error_rate"],
                                             row["threshold"]))
    return selected["threshold"], scored


def evaluate_holdout(threshold, model, easy_reader, paddle_readers):
    with HOLDOUT_MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        references = [row for row in csv.DictReader(stream) if row["status"] == "verified"]
    results = []
    for index, row in enumerate(references, 1):
        source = DATA / row["source"]
        vehicle = cv2.imread(str(source))
        if vehicle is None:
            raise ValueError(f"Image source illisible : {source}")
        detections = detect(vehicle, model, 0.25)
        labels = source.parent.parent / "labels" / f"{source.stem}.txt"
        truth = [box_from_line(line, vehicle.shape[1], vehicle.shape[0])
                 for line in labels.read_text(encoding="utf-8").splitlines() if line.strip()]
        overlap, detection = max(((iou((item.x1, item.y1, item.x2, item.y2), box), item)
                                 for item in detections for box in truth),
                                default=(0.0, None), key=lambda item: item[0])
        base = hybrid = None
        used_fields = []
        if detection is not None and overlap >= 0.5:
            pp_complete = recognize_paddle_fields(detection.crop)
            if pp_complete is not None:
                base = pp_complete.formatted_text
                hybrid = base
            else:
                fallback = recognize_plate(detection.crop, reader=easy_reader, gpu=True,
                                           use_paddle=False)
                base = fallback.formatted_text
                pp_fields = read_raw_paddle_fields(detection.crop, paddle_readers)
                hybrid, used_fields = merge_fields(base, pp_fields, threshold)
        results.append({"source": row["source"], "reference": row["reference"],
                        "detection_iou": overlap,
                        "baseline": base or "", "hybrid": hybrid or "",
                        "used_pp_fields": used_fields})
        print(f"holdout {index}/{len(references)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Checkpoint YOLO à utiliser pour les crops du holdout")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    if not DEVELOPMENT_REPORT.is_file() or not HOLDOUT_MANIFEST.is_file():
        parser.error("Rapports OCR de developpement ou holdout absents.")
    if not model_path.is_file():
        parser.error(f"Modele YOLO absent : {model_path}")

    paddle_readers = get_paddle_readers()
    development = load_development(paddle_readers)
    threshold, threshold_scores = choose_threshold(development)
    dev_rows = [{"reference": item["reference"], "prediction": item["baseline"]}
                for item in development]
    dev_hybrid = [{"reference": item["reference"],
                   "prediction": item["predictions"][str(threshold)]}
                  for item in development]

    model = YOLO(str(model_path))
    easy_reader = get_reader(("ar", "en"), gpu=True)
    holdout = evaluate_holdout(threshold, model, easy_reader, paddle_readers)
    report = {
        "model": model_path.relative_to(ROOT).as_posix(),
        "development_plates": len(development),
        "selected_confidence_threshold": threshold,
        "development_baseline": metrics(dev_rows, "prediction"),
        "development_hybrid": metrics(dev_hybrid, "prediction"),
        "threshold_sweep": threshold_scores,
        "holdout_baseline": metrics(holdout, "baseline"),
        "holdout_hybrid": metrics(holdout, "hybrid"),
        "holdout_detection_recall": sum(row["detection_iou"] >= 0.5 for row in holdout) / len(holdout),
        "holdout_rows": holdout,
        "note": ("Seuil choisi uniquement sur 213 crops de developpement, puis applique "
                 "aux 13 images holdout via les crops YOLO. La reference holdout a ete "
                 "revue une fois. Resultat exploratoire; l'application n'est pas modifiee."),
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "holdout_rows"},
                     ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
