"""Audit exhaustif de l'export v1 et visualisation de sa vérité terrain."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

if __package__:
    from .prepare_dataset import DATA, RAW, ROOT, SPLITS, paired_images, read_config, read_polygons
else:  # Bouton « Exécuter le fichier Python » de VS Code
    from prepare_dataset import DATA, RAW, ROOT, SPLITS, paired_images, read_config, read_polygons

OUT = ROOT / "results" / "phase1"
TITLES = {"train": "Entraînement", "valid": "Validation", "test": "Test"}
COLORS = ["#116466", "#3180b9", "#e08336"]


def check_image(path: Path) -> dict:
    split = path.parent.parent.name
    original = RAW / split
    content = path.read_bytes()
    if content != (original / "images" / path.name).read_bytes():
        raise ValueError(f"Image modifiée : {path}")
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (640, 640):
        raise ValueError(f"Décodage ou dimensions inattendues : {path}")
    label = Path("labels") / path.with_suffix(".txt").name
    points = read_polygons(original / label)
    rows = (DATA / split / label).read_text(encoding="utf-8").splitlines()
    if len(rows) != len(points) or len(set(rows)) != len(rows):
        raise ValueError(f"Annotations manquantes ou dupliquées : {label}")
    boxes = []
    for row, contour in zip(rows, points, strict=True):
        category, *coords = row.split()
        if category != "0" or len(coords) != 4:
            raise ValueError(f"Format YOLO détection invalide : {label}")
        x, y, w, h = map(float, coords)
        # Contrôle inverse indépendant, des centres YOLO aux coins du contour.
        corners = [[x - w/2, y - h/2], [x + w/2, y + h/2]]
        expected = [np.min(contour, axis=0), np.max(contour, axis=0)]
        if w <= 0 or h <= 0 or not np.allclose(corners, expected, atol=1e-9, rtol=0):
            raise ValueError(f"Boîte incohérente : {label}")
        boxes.append((x, y, w, h))
    return dict(split=split, image=path.name, source=path.stem.split(".rf.")[0],
                sha256=hashlib.sha256(content).hexdigest(), boxes=boxes)


def audit() -> list[dict]:
    config = read_config(DATA / "data.yaml")
    paths = []
    for key, split in SPLITS.items():
        if config.get("path") or config.get(key) != f"{split}/images":
            raise ValueError(f"Chemin incorrect dans data.yaml : {key}")
        images = paired_images(DATA / split)
        if [p.name for p in images] != [p.name for p in paired_images(RAW / split)]:
            raise ValueError(f"Liste des images modifiée dans {split}")
        paths.extend(images)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(check_image, paths))


def summarize(records: list[dict]) -> dict:
    boxes = np.array([box for r in records for box in r["boxes"]])
    widths, heights = boxes[:, 2], boxes[:, 3]
    stats = {
        "images": len(records), "boxes": len(boxes),
        "boxes_per_image": dict(sorted(Counter(len(r["boxes"]) for r in records).items())),
        "variants_per_source": dict(Counter(Counter(r["source"] for r in records).values())),
        "height_below_32px": int(np.sum(heights * 640 < 32)),
    }
    for name, values in (("width_px", widths * 640), ("height_px", heights * 640),
                         ("area_percent", widths * heights * 100)):
        stats[name] = dict(zip(["min", "p10", "median", "p90", "max"],
                               np.percentile(values, [0, 10, 50, 90, 100]).round(4).tolist()))
    return stats


def distribution(records: list[dict], summary: dict) -> None:
    fig = Figure(figsize=(11, 7), layout="constrained")
    fig.suptitle("Plaques marocaines   /   Distribution des annotations", fontsize=17, weight="bold")
    (counts, area), (sizes, centers) = fig.subplots(2, 2)
    labels = list(TITLES.values())
    counts.barh(labels, [summary[s]["images"] for s in TITLES], color=COLORS, height=.55)
    counts.invert_yaxis()
    counts.set_title("Images par ensemble")
    counts.margins(x=.22)
    counts.bar_label(counts.containers[0], padding=5)
    boxes = np.array([box for r in records for box in r["boxes"]])
    x, y, w, h = boxes.T
    area.hist(100 * w * h, bins=36, color=COLORS[0], edgecolor="white")
    area.set(title="Surface des rectangles", xlabel="Part de l’image (%)", ylabel="Nombre de plaques")
    for split, color in zip(TITLES, COLORS):
        rows = np.array([b for r in records if r["split"] == split for b in r["boxes"]])
        sizes.scatter(rows[:, 2] * 640, rows[:, 3] * 640, s=9, alpha=.45,
                      color=color, label=TITLES[split], edgecolors="none")
    sizes.set(title="Dimensions des rectangles", xlabel="Largeur (px)", ylabel="Hauteur (px)")
    sizes.legend(frameon=False, loc="upper left")
    heat = centers.hist2d(x, y, bins=35, range=((0, 1), (0, 1)), cmap="Blues")
    centers.set(title="Centres des rectangles", xlabel="x normalisé", ylabel="y normalisé")
    centers.invert_yaxis()
    centers.set_aspect("equal")
    fig.colorbar(heat[3], ax=centers, label="Plaques par cellule")
    for ax in (counts, area, sizes, centers):
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "distribution.png", dpi=150)


def gallery(records: list[dict]) -> list[str]:
    """Exemples reproductibles, répartis par taille, sans puiser dans le test."""
    fig = Figure(figsize=(12, 8.8), layout="constrained")
    fig.suptitle("Annotations Roboflow    /    Contour en cyan · Rectangle YOLO en jaune",
                 weight="bold", fontsize=16)
    axes = fig.subplots(2, 3)
    names = []
    for row, split in enumerate(("train", "valid")):
        group = [r for r in records if r["split"] == split]
        singles = [r for r in group if len(r["boxes"]) == 1]
        singles.sort(key=lambda r: np.prod(r["boxes"][0][2:]))
        selection = [singles[int(len(singles) * q)] for q in (.1, .75)]
        selection.append(max(group, key=lambda r: len(r["boxes"])))
        for ax, item in zip(axes[row], selection):
            path = DATA / split / "images" / item["image"]
            names.append(path.relative_to(DATA).as_posix())
            ax.imshow(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
            contours = read_polygons(RAW / split / "labels" / f"{path.stem}.txt")
            for contour, box in zip(contours, item["boxes"]):
                ax.add_patch(Polygon(np.array(contour)*640, fill=False, ec="#04faff", lw=1.4))
                x, y, w, h = np.array(box)*640
                ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, fill=False, ec="#ffda16", lw=1.7))
            detail = f"{w:.0f} × {h:.0f} px" if len(contours) == 1 else f"{len(contours)} plaques"
            ax.set_title(f"{TITLES[split]}  ·  {detail}", fontsize=12)
            ax.axis("off")
    fig.savefig(OUT / "annotations.png", dpi=160)
    return names


def main() -> None:
    records = audit()
    summary = {s: summarize([r for r in records if r["split"] == s]) for s in TITLES}
    summary["total"] = summarize(records)
    for key in ("sha256", "source"):
        groups = defaultdict(set)
        for record in records:
            groups[record[key]].add(record["split"])
        summary[key] = {"unique": len(groups), "shared_between_splits": sum(
            len(splits) > 1 for splits in groups.values())}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "boxes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "image", "source", "class_id", "xc", "yc", "width", "height"])
        for r in records:
            for box in r["boxes"]:
                writer.writerow([r["split"], r["image"], r["source"], 0, *box])
    distribution(records, summary)
    summary["gallery"] = gallery(records)
    report = json.dumps(summary, indent=2, ensure_ascii=False)
    (OUT / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
