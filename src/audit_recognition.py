"""Échantillonne EasyOCR sur des plaques du test sans inventer d'exactitude."""

import argparse
import json

import cv2
import numpy as np

from .prepare_dataset import DATA, ROOT
from .recognition import get_reader, recognize_plate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit doit être positif")
    reader = get_reader(("ar", "en"), gpu=not args.cpu)
    rows = []
    for path in sorted((DATA / "test" / "images").glob("*.jpg"))[:args.limit]:
        image = cv2.imread(str(path))
        label = DATA / "test" / "labels" / f"{path.stem}.txt"
        for index, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            _, xc, yc, w, h = map(float, line.split())
            ih, iw = image.shape[:2]
            x1, x2 = max(0, round((xc-w/2)*iw)), min(iw, round((xc+w/2)*iw))
            y1, y2 = max(0, round((yc-h/2)*ih)), min(ih, round((yc+h/2)*ih))
            result = recognize_plate(image[y1:y2, x1:x2], reader=reader, gpu=not args.cpu)
            rows.append({"image": path.name, "plate_index": index,
                         "raw_text": result.raw_text,
                         "normalized_text": result.normalized_text,
                         "confidence": result.confidence, "variant": result.variant})
    confidence = [row["confidence"] for row in rows]
    summary = {
        "plates": len(rows),
        "nonempty_outputs": sum(bool(row["normalized_text"]) for row in rows),
        "empty_outputs": sum(not row["normalized_text"] for row in rows),
        "mean_ocr_confidence": float(np.mean(confidence)) if confidence else 0.0,
        "median_ocr_confidence": float(np.median(confidence)) if confidence else 0.0,
        "results": rows,
        "note": "Confiance EasyOCR uniquement. Aucune accuracy de transcription sans labels de texte.",
    }
    output = ROOT / "results" / "phase5"
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
