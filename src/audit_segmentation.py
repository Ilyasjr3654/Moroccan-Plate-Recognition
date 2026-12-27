"""Teste l'extraction sur toutes les plaques annotées du test."""

import json
from collections import Counter

import cv2
import numpy as np

from .prepare_dataset import DATA, ROOT
from .preprocessing import preprocess_plate
from .segmentation import segment_characters


def main() -> None:
    folder = DATA / "test"
    counts = []
    examples = []
    for path in sorted((folder / "images").glob("*.jpg")):
        image = cv2.imread(str(path))
        ih, iw = image.shape[:2]
        for row in (folder / "labels" / (path.stem + ".txt")).read_text().splitlines():
            _, xc, yc, w, h = map(float, row.split())
            x1, x2 = max(0, round((xc-w/2)*iw)), min(iw, round((xc+w/2)*iw))
            y1, y2 = max(0, round((yc-h/2)*ih)), min(ih, round((yc+h/2)*ih))
            result = segment_characters(preprocess_plate(image[y1:y2, x1:x2]).binary)
            number = len(result.candidates)
            counts.append(number)
            examples.append({"image": path.name, "candidates": number})
    summary = {
        "plates": len(counts),
        "candidate_counts": dict(sorted(Counter(counts).items())),
        "plates_without_candidate": int(np.sum(np.array(counts) == 0)),
        "median_candidates": float(np.median(counts)),
        "note": "Nombre de candidats géométriques, sans vérité terrain des caractères.",
    }
    output = ROOT / "results" / "phase4"
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    (output / "audit_examples.json").write_text(
        json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
