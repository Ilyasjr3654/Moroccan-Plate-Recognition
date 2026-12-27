"""Détection des plaques dans une image avec les poids entraînés."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "plate_yolov8n_grouped_v2.pt"


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    crop: np.ndarray


def detect(image: np.ndarray, model: YOLO, confidence: float = 0.25) -> list[Detection]:
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Une image OpenCV BGR est attendue")
    height, width = image.shape[:2]
    results = model.predict(source=image, imgsz=640, conf=confidence, verbose=False)
    found = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
        x1, y1 = max(0, round(x1)), max(0, round(y1))
        x2, y2 = min(width, round(x2)), min(height, round(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        found.append(Detection(x1, y1, x2, y2, float(box.conf.item()),
                               image[y1:y2, x1:x2].copy()))
    return sorted(found, key=lambda d: d.confidence, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "phase2" / "prediction.jpg")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Image illisible : {args.image}")
    if not args.model.is_file():
        parser.error(f"Poids absents : {args.model}")
    model = YOLO(str(args.model))
    detections = detect(image, model, args.confidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(detections, 1):
        cv2.rectangle(image, (item.x1, item.y1), (item.x2, item.y2), (0, 210, 255), 2)
        cv2.putText(image, f"Plaque {item.confidence:.2f}", (item.x1, max(20, item.y1-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 210, 255), 2)
        cv2.imwrite(str(args.output.with_name(f"{args.output.stem}_crop_{i}.jpg")), item.crop)
        print(i, item.confidence, (item.x1, item.y1, item.x2, item.y2))
    cv2.imwrite(str(args.output), image)
    print(f"{len(detections)} plaque(s) ; image : {args.output}")


if __name__ == "__main__":
    main()
