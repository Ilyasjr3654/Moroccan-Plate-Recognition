"""Planche de contrôle qualitatif de la segmentation sur des plaques réelles."""

import json

import cv2
import numpy as np
from matplotlib.figure import Figure

from .prepare_dataset import DATA, ROOT
from .preprocessing import preprocess_plate
from .segmentation import segment_characters

OUT = ROOT / "results" / "phase4"


def main() -> None:
    examples = json.loads((ROOT / "results" / "phase3" / "examples.json")
                          .read_text(encoding="utf-8"))
    fig = Figure(figsize=(13, 11), layout="constrained")
    fig.suptitle("Phase 4 · Candidats caractères extraits des plaques", fontsize=16, weight="bold")
    axes = fig.subplots(len(examples), 3)
    details = []
    for row, example in enumerate(examples):
        image = cv2.imread(str(DATA / example["image"]))
        x1, y1, x2, y2 = example["crop_xyxy"]
        crop = image[y1:y2, x1:x2]
        binary = preprocess_plate(crop).binary
        result = segment_characters(binary)
        preview = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        for candidate in result.candidates:
            cv2.rectangle(preview, (candidate.x1, candidate.y1),
                          (candidate.x2, candidate.y2), (255, 170, 0), 2)
        symbols = np.full((48, max(1, len(result.candidates))*38), 255, np.uint8)
        for index, candidate in enumerate(result.candidates):
            symbols[:, index*38:index*38+32] = candidate.image
        for ax, picture, title in zip(
                axes[row],
                [cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), preview, symbols],
                ["Plaque", f"{len(result.candidates)} candidats", "Symboles normalisés"]):
            ax.imshow(picture, cmap="gray" if picture.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        details.append({"image": example["image"], "candidates": len(result.candidates),
                        "boxes": [[c.x1, c.y1, c.x2, c.y2] for c in result.candidates]})
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "comparison.png", dpi=150)
    (OUT / "examples.json").write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    print([(x["image"].split("/")[0], x["candidates"]) for x in details])


if __name__ == "__main__":
    main()
