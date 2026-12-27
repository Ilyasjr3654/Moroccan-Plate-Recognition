"""Compare les étapes de prétraitement sur des plaques annotées réelles."""

import json
from pathlib import Path

import cv2
from matplotlib.figure import Figure

from .prepare_dataset import DATA, ROOT
from .preprocessing import preprocess_plate

OUT = ROOT / "results" / "phase3"


def main() -> None:
    examples = json.loads((ROOT / "results" / "phase1" / "summary.json").read_text(
        encoding="utf-8"))["gallery"]
    examples = [examples[i] for i in (0, 1, 3, 4)]
    examples.append("test/images/IMG-20200725-WA0039_jpg.rf.56be7a86976a591e6d94ece3dfb0229d.jpg")
    fig = Figure(figsize=(12, 12), layout="constrained")
    fig.suptitle("Phase 3 · Prétraitement des plaques annotées", fontsize=16, weight="bold")
    axes = fig.subplots(len(examples), 4)
    report = []
    for row, relative in enumerate(examples):
        path = DATA / relative
        image = cv2.imread(str(path))
        label = path.parent.parent / "labels" / (path.stem + ".txt")
        _, xc, yc, w, h = map(float, label.read_text().splitlines()[0].split())
        ih, iw = image.shape[:2]
        x1, x2 = max(0, round((xc-w/2)*iw)), min(iw, round((xc+w/2)*iw))
        y1, y2 = max(0, round((yc-h/2)*ih)), min(ih, round((yc+h/2)*ih))
        crop = image[y1:y2, x1:x2]
        result = preprocess_plate(crop)
        stages = [
            (cv2.cvtColor(result.original, cv2.COLOR_BGR2RGB), "Plaque"),
            (result.denoised, "Gris + débruitage"),
            (result.deskewed, f"CLAHE + rotation {result.angle_deg:+.1f}°"),
            (result.binary, f"Binaire {result.threshold}"),
        ]
        for ax, (picture, title) in zip(axes[row], stages):
            ax.imshow(picture, cmap="gray" if picture.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        report.append({"image": relative, "crop_xyxy": [x1, y1, x2, y2],
                       "angle_deg": round(result.angle_deg, 3),
                       "threshold": result.threshold, "scale": round(result.scale, 3)})
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "comparison.png", dpi=170)
    (OUT / "examples.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
