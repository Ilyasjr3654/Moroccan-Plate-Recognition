"""Recherche indicative de scènes similaires entre les lots Roboflow."""

import csv
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml
from matplotlib.figure import Figure

if __package__:
    from .prepare_dataset import DATA, ROOT, SPLITS, paired_images, read_config
else:
    from prepare_dataset import DATA, ROOT, SPLITS, paired_images, read_config

OUT = ROOT / "results" / "phase1"
MAX_DISTANCE = 6


def scene(path: Path) -> str:
    """Regroupe les variantes d'une photo et les trames d'une vidéo présumée."""
    match = re.match(r"^(VID-\d+-WA\d+)-", path.name)
    return match[1] if match else path.name.split(".rf.")[0]


def filtered_lists(groups: dict, pairs: list) -> None:
    """Variante sans déplacer les fichiers. Priorité au test puis à la validation."""
    config = read_config(DATA / "data.yaml")
    excluded = []
    for key, split in SPLITS.items():
        if split == "test":
            continue
        later = ["test", "valid"] if split == "train" else ["test"]
        blocked = {scene(p) for s in later for p in groups[s]}
        # L'ordre de comparaison est toujours train, valid, test.
        blocked.update(scene(a) for _, a, b in pairs
                       if a.parents[1].name == split and b.parents[1].name in later)
        keep = []
        for path in groups[split]:
            relative = "./" + path.relative_to(DATA).as_posix()
            if scene(path) in blocked:
                excluded.append(relative)
            else:
                keep.append(relative)
        config[key] = f"{split}_filtered.txt"
        (DATA / config[key]).write_text("\n".join(keep) + "\n", encoding="utf-8")
        print(f"{split} : {len(keep)} images conservées sur {len(groups[split])}")
    (OUT / "excluded.txt").write_text("\n".join(excluded), encoding="utf-8")
    (DATA / "filtered.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def fingerprint(path: Path) -> int:
    """Empreinte perceptuelle de 63 bits basée sur les basses fréquences."""
    gray = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    # Le premier coefficient représente la luminosité moyenne. On l'ignore.
    coeff = cv2.dct(small.astype(np.float32))[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(coeff > np.median(coeff)))


def compare(groups: dict) -> list:
    pairs = []
    for left, right in combinations(groups.values(), 2):
        for a, ha in left.items():
            for b, hb in right.items():
                distance = (ha ^ hb).bit_count()
                if distance <= MAX_DISTANCE:
                    pairs.append((distance, a, b))
    return sorted(pairs)


def preview(pairs: list) -> None:
    # Une ligne par paire de noms sources, même en présence d'augmentations.
    unique = {}
    for distance, a, b in pairs:
        names = (a.name.split(".rf.")[0], b.name.split(".rf.")[0])
        unique.setdefault(names, (distance, a, b))
    rows = (len(unique) + 1) // 2
    fig = Figure(figsize=(12, 3.25 * rows + .5), layout="constrained")
    fig.suptitle("Scènes à examiner par paire   /   Distance de Hamming sur 63 bits", weight="bold")
    axes = fig.subplots(rows, 2, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, (distance, a, b)) in enumerate(zip(axes.flat, unique.values()), 1):
        pair = np.hstack([cv2.imread(str(path)) for path in (a, b)])
        ax.imshow(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{i:02d}     {a.parents[1].name}  /  {b.parents[1].name}     ·     d = {distance}")
    fig.savefig(OUT / "similar_pairs.jpg", dpi=110)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    videos = defaultdict(set)
    groups = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for split in SPLITS.values():
            paths = paired_images(DATA / split)
            groups[split] = dict(zip(paths, pool.map(fingerprint, paths)))
            for path in paths:
                if path.name.startswith("VID-"):
                    videos[scene(path)].add(split)
    shared = {v: sorted(s) for v, s in videos.items() if len(s) > 1}
    pairs = compare(groups)
    filtered_lists(groups, pairs)
    with (OUT / "similar_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["hamming_63", "image_a", "image_b"])
        for distance, a, b in pairs:
            writer.writerow([distance, a.relative_to(DATA).as_posix(), b.relative_to(DATA).as_posix()])
    if pairs:
        preview(pairs)
    print(f"{len(pairs)} paires candidates, {len(shared)}/{len(videos)} préfixes vidéo partagés")
    (OUT / "shared_videos.json").write_text(json.dumps(shared, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
