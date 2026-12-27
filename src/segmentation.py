"""Extrait des candidats caractères à partir d'une plaque prétraitée."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .preprocessing import preprocess_plate

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CharacterCandidate:
    index: int
    x1: int
    y1: int
    x2: int
    y2: int
    image: np.ndarray


@dataclass
class SegmentationResult:
    candidates: list[CharacterCandidate]
    roi: tuple[int, int, int, int]
    mask: np.ndarray


def normalize_character(mask: np.ndarray, size: tuple[int, int] = (32, 48)) -> np.ndarray:
    """Centre un symbole binaire avec une marge de 3 px, sans l'étirer."""
    if mask.ndim != 2 or mask.dtype != np.uint8 or mask.size == 0:
        raise ValueError("Masque de caractère uint8 attendu")
    width, height = size
    output = np.full((height, width), 255, np.uint8)
    ys, xs = np.where(mask == 0)
    if not len(xs):
        return output
    symbol = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
    scale = min((width-6)/symbol.shape[1], (height-6)/symbol.shape[0])
    new_size = (max(1, round(symbol.shape[1]*scale)),
                max(1, round(symbol.shape[0]*scale)))
    resized = cv2.resize(symbol, new_size, interpolation=cv2.INTER_NEAREST)
    x = (width-new_size[0])//2
    y = (height-new_size[1])//2
    output[y:y+new_size[1], x:x+new_size[0]] = resized
    return output


def segment_characters(binary: np.ndarray) -> SegmentationResult:
    """Supprime les bordures, extrait les composantes et les trie de gauche à droite."""
    if not isinstance(binary, np.ndarray) or binary.dtype != np.uint8 or binary.ndim != 2:
        raise ValueError("Image binaire uint8 à un canal attendue")
    if binary.shape[0] < 24 or binary.shape[1] < 40:
        raise ValueError("Plaque trop petite pour la segmentation")
    if set(np.unique(binary)) - {0, 255}:
        raise ValueError("L'image doit contenir uniquement 0 et 255")
    height, width = binary.shape
    x0, x3 = round(.025*width), round(.975*width)
    y0, y3 = round(.10*height), round(.90*height)
    cropped = binary[y0:y3, x0:x3]
    ink = cv2.bitwise_not(cropped)
    # Les traits horizontaux du cadre peuvent relier tous les caractères.
    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, round(.25*ink.shape[1])), 1)))
    ink = cv2.subtract(ink, horizontal)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cleaned = np.full_like(binary, 255)
    cleaned[y0:y3, x0:x3] = cv2.bitwise_not(ink)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    roi_h, roi_w = ink.shape
    boxes = []
    for label_id in range(1, count):
        x, y, w, h, area = map(int, stats[label_id])
        # Ces limites géométriques écartent bruit, traits du cadre et grandes ombres.
        # Certaines lettres arabes sont basses et plus larges que les chiffres.
        short_wide_letter = h >= .15*roi_h and w >= .07*roi_w
        if not (h >= .23*roi_h or short_wide_letter) or h > .92*roi_h:
            continue
        if not (max(2, .006*roi_w) <= w <= .24*roi_w):
            continue
        if area < max(5, .0005*roi_h*roi_w):
            continue
        if area / (w*h) > .85:
            continue
        if x <= 1 or x+w >= roi_w-1 or y <= 1 or y+h >= roi_h-1:
            continue
        boxes.append((x+x0, y+y0, x+x0+w, y+y0+h))
    boxes.sort(key=lambda b: (b[0], b[1]))
    candidates = []
    for index, (x1, y1, x2, y2) in enumerate(boxes, 1):
        symbol = cleaned[y1:y2, x1:x2]
        candidates.append(CharacterCandidate(index, x1, y1, x2, y2,
                                              normalize_character(symbol)))
    return SegmentationResult(candidates, (x0, y0, x3, y3), cleaned)


def save_result(binary: np.ndarray, result: SegmentationResult, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    preview = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    for candidate in result.candidates:
        cv2.rectangle(preview, (candidate.x1, candidate.y1),
                      (candidate.x2, candidate.y2), (0, 200, 255), 2)
        cv2.putText(preview, str(candidate.index),
                    (candidate.x1, max(12, candidate.y1-3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 120, 230), 1)
        cv2.imwrite(str(folder / f"char_{candidate.index:02d}.png"), candidate.image)
    cv2.imwrite(str(folder / "candidates.png"), preview)
    details = {"count": len(result.candidates), "roi": list(result.roi),
               "boxes": [[c.x1, c.y1, c.x2, c.y2] for c in result.candidates],
               "note": "Candidats géométriques, sans vérité terrain par caractère."}
    (folder / "segmentation.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Plaque recadrée ou image de véhicule")
    parser.add_argument("--vehicle", action="store_true", help="Détection préalable par YOLOv8")
    parser.add_argument("--binary", action="store_true", help="L'entrée est déjà une plaque binaire")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "phase4" / "example")
    args = parser.parse_args()
    if args.binary and args.vehicle:
        parser.error("--binary et --vehicle sont incompatibles")
    image = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE if args.binary else cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Image illisible : {args.image}")
    if args.vehicle:
        from .detection import DEFAULT_MODEL, detect
        from ultralytics import YOLO
        if not DEFAULT_MODEL.is_file():
            parser.error(f"Modèle absent : {DEFAULT_MODEL}")
        plates = [d.crop for d in detect(image, YOLO(str(DEFAULT_MODEL)))]
    else:
        plates = [image]
    for index, plate in enumerate(plates, 1):
        binary = plate if args.binary else preprocess_plate(plate).binary
        result = segment_characters(binary)
        folder = args.output / f"plate_{index:02d}"
        save_result(binary, result, folder)
        print(f"{folder} : {len(result.candidates)} candidat(s)")
    print(f"{len(plates)} plaque(s) traitée(s)")


if __name__ == "__main__":
    main()
