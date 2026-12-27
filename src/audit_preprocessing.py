"""Vérifie le prétraitement de toutes les plaques annotées du test."""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .prepare_dataset import DATA, ROOT
from .preprocessing import preprocess_plate


def main() -> None:
    folder = DATA / "test"
    records = []
    for path in sorted((folder / "images").glob("*.jpg")):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Image illisible : {path}")
        ih, iw = image.shape[:2]
        for index, line in enumerate((folder / "labels" / (path.stem + ".txt"))
                                     .read_text(encoding="utf-8").splitlines(), 1):
            category, xc, yc, w, h = map(float, line.split())
            if category != 0:
                raise ValueError(f"Classe inattendue : {path}")
            x1, x2 = max(0, round((xc-w/2)*iw)), min(iw, round((xc+w/2)*iw))
            y1, y2 = max(0, round((yc-h/2)*ih)), min(ih, round((yc+h/2)*ih))
            if x2-x1 < 8 or y2-y1 < 8:
                raise ValueError(f"Recadrage trop petit : {path}")
            result = preprocess_plate(image[y1:y2, x1:x2])
            if result.binary.size == 0 or set(np.unique(result.binary)) - {0, 255}:
                raise ValueError(f"Binarisation invalide : {path}")
            records.append({"image": path.name, "index": index, "angle_deg": result.angle_deg,
                            "threshold": result.threshold})
    angles = np.array([abs(item["angle_deg"]) for item in records])
    summary = {
        "images": len(list((folder / "images").glob("*.jpg"))),
        "plates": len(records),
        "methods": dict(Counter(item["threshold"] for item in records)),
        "rotations_over_0_5deg": int(np.sum(angles >= 0.5)),
        "absolute_angle_median_deg": float(np.median(angles)),
        "absolute_angle_max_deg": float(np.max(angles)),
        "note": "Statistiques de traitement, sans mesure de précision de lecture ou d'orientation.",
    }
    out = ROOT / "results" / "phase3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
