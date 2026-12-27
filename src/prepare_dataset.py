"""Prépare une copie YOLO détection sans modifier l'export Roboflow v1."""

import argparse
import hashlib
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "detection"
RAW = DATA / "roboflow"
SPLITS = {"train": "train", "val": "valid", "test": "test"}
CLASS = "License-Plate"
ZIP_SHA256 = "48db7c8d7844f7a33e9d6cb74047cacf64ec01c0e3b41e173e43e0a862e98e4f"


def unpack(archive: Path) -> None:
    """Accepte uniquement l'archive v1 vérifiée, y compris lors d'une relance."""
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ZIP_SHA256:
            raise ValueError("Le SHA-256 du ZIP diffère de celui de l'export étudié.")
    DATA.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zipped:
        if RAW.exists():
            for entry in zipped.infolist():
                if not entry.is_dir() and (RAW / entry.filename).read_bytes() != zipped.read(entry):
                    raise ValueError(f"Fichier différent du ZIP : {entry.filename}")
        else:
            with TemporaryDirectory(dir=DATA) as folder:
                zipped.extractall(folder)
                Path(folder).rename(RAW)


def read_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("names") != [CLASS] or config.get("nc") != 1:
        raise ValueError(f"{path} : une classe attendue, {CLASS}")
    return config


def polygon(line: str) -> list[tuple[float, float]]:
    fields = line.split()
    if len(fields) < 7 or len(fields) % 2 != 1 or fields[0] != "0":
        raise ValueError("Classe 0 et au moins trois couples (x, y) attendus")
    values = [float(v) for v in fields[1:]]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Coordonnée non finie ou hors de [0, 1]")
    points = list(zip(values[::2], values[1::2]))
    # Formule du lacet pour écarter les contours sans surface.
    area2 = sum(points[i - 1][0] * y - x * points[i - 1][1]
                for i, (x, y) in enumerate(points))
    if abs(area2) < 1e-12:
        raise ValueError("Polygone d'aire nulle")
    return points


def read_polygons(path: Path) -> list:
    objects = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                objects.append(polygon(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{i} - {exc}") from exc
    return objects


def yolo_box(points: list[tuple[float, float]]) -> tuple[float, ...]:
    """Rectangle horizontal minimal contenant tous les sommets normalisés."""
    xs, ys = zip(*points)
    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    return (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def paired_images(folder: Path) -> list[Path]:
    files = sorted(f for f in (folder / "images").iterdir() if f.is_file())
    names = {f.stem for f in files}
    labels = {f.stem for f in (folder / "labels").glob("*.txt")}
    if not files or len(names) != len(files) or any(f.suffix.lower() != ".jpg" for f in files):
        raise ValueError(f"{folder} : images JPG absentes, ambiguës ou inattendues")
    if names != labels:
        raise ValueError(f"{folder} : {len(names-labels)} labels manquants, "
                         f"{len(labels-names)} orphelins. Exemples : {sorted(names ^ labels)[:3]}")
    return files


def prepare() -> None:
    config = read_config(RAW / "data.yaml")
    config.pop("path", None)  # Ultralytics prendra le dossier du nouveau YAML comme racine.
    for key, split in SPLITS.items():
        relative = f"{split}/images"
        if config.get(key) not in (relative, f"../{relative}"):
            raise ValueError(f"Chemin Roboflow inattendu pour {key}")
        config[key] = relative
        dest = DATA / split
        for subdir in ("images", "labels"):
            (dest / subdir).mkdir(parents=True, exist_ok=True)

        images = paired_images(RAW / split)
        count = 0
        for image in images:
            label = image.with_suffix(".txt").name
            polygons = read_polygons(RAW / split / "labels" / label)
            rows = ["0 " + " ".join(f"{v:.10f}" for v in yolo_box(p)) + "\n"
                    for p in polygons]
            if len(set(rows)) != len(rows):
                raise ValueError(f"Boîte en double dans {label}")
            target = dest / "images" / image.name
            if not target.exists() or image.read_bytes() != target.read_bytes():
                shutil.copyfile(image, target)
            (dest / "labels" / label).write_text("".join(rows), encoding="utf-8")
            count += len(rows)
        if len(paired_images(dest)) != len(images):
            raise ValueError(f"Fichiers supplémentaires dans {dest}")
        print(f"{split} : {len(images)} images, {count} boîtes")
    (DATA / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="Archive originale si nécessaire")
    args = parser.parse_args()
    if args.zip:
        unpack(args.zip)
    prepare()
