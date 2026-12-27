"""Prétraitement reproductible des recadrages de plaques pour la segmentation."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PreprocessingResult:
    original: np.ndarray
    gray: np.ndarray
    denoised: np.ndarray
    enhanced: np.ndarray
    deskewed: np.ndarray
    binary: np.ndarray
    angle_deg: float
    threshold: str
    scale: float


def validate_plate(plate: np.ndarray) -> None:
    if not isinstance(plate, np.ndarray) or plate.dtype != np.uint8:
        raise ValueError("La plaque doit être un tableau uint8")
    if plate.ndim != 3 or plate.shape[2] != 3 or min(plate.shape[:2]) < 8:
        raise ValueError("Une plaque BGR d'au moins 8 × 8 pixels est attendue")


def estimate_skew(gray: np.ndarray, max_angle: float = 20.0) -> float:
    """Médiane pondérée des segments horizontaux longs détectés par Hough."""
    h, w = gray.shape
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180,
                            threshold=max(15, w // 10),
                            minLineLength=max(12, w // 5),
                            maxLineGap=max(8, w // 20))
    if lines is None:
        return 0.0
    candidates = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = int(x2) - int(x1), int(y2) - int(y1)
        if dx == 0:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        length = float(np.hypot(dx, dy))
        if abs(angle) <= max_angle and length >= w / 5:
            candidates.append((angle, length))
    if not candidates:
        return 0.0
    candidates.sort(key=lambda item: item[0])
    total = sum(length for _, length in candidates)
    running = 0.0
    for angle, length in candidates:
        running += length
        if running >= total / 2:
            return angle
    return 0.0


def rotate_expanded(gray: np.ndarray, angle: float) -> np.ndarray:
    """Tourne sans couper les coins. Les marges nouvelles sont blanches."""
    if abs(angle) < 0.5:
        return gray.copy()
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(np.ceil(w * cosine + h * sine)), int(np.ceil(h * cosine + w * sine))
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(gray, matrix, (new_w, new_h),
                          flags=cv2.INTER_LINEAR, borderValue=255)


def threshold_plate(gray: np.ndarray) -> tuple[np.ndarray, str]:
    """Choisit Otsu ou un seuil local d'après la variation d'éclairage."""
    h, w = gray.shape
    tiles = [gray[y0:y1, x0:x1] for y0, y1 in ((0, h//2), (h//2, h))
             for x0, x1 in ((0, w//2), (w//2, w))]
    illumination_range = max(float(np.median(t)) for t in tiles) - min(
        float(np.median(t)) for t in tiles)
    if illumination_range > 35 and min(h, w) >= 31:
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 31, 9)
        method = "adaptive"
    else:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        method = "otsu"
    # Les caractères sont sombres et le fond clair pour l'étape suivante.
    if np.mean(binary == 255) < 0.5:
        binary = cv2.bitwise_not(binary)
    return binary, method


def preprocess_plate(plate: np.ndarray, target_height: int = 96) -> PreprocessingResult:
    validate_plate(plate)
    if target_height < 8:
        raise ValueError("target_height doit être au moins 8")
    h, w = plate.shape[:2]
    scale = min(4.0, max(1.0, target_height / h))
    size = (max(8, round(w * scale)), max(8, round(h * scale)))
    enlarged = cv2.resize(plate, size, interpolation=cv2.INTER_CUBIC) if scale > 1 else plate.copy()
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
    angle = estimate_skew(enhanced)
    deskewed = rotate_expanded(enhanced, angle)
    binary, method = threshold_plate(deskewed)
    return PreprocessingResult(plate.copy(), gray, denoised, enhanced, deskewed,
                               binary, angle, method, scale)


def save_stages(result: PreprocessingResult, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in ("original", "gray", "denoised", "enhanced", "deskewed", "binary"):
        if not cv2.imwrite(str(output / f"{name}.png"), getattr(result, name)):
            raise OSError(f"Impossible d'écrire {name}.png")
    (output / "metadata.txt").write_text(
        f"angle_deg={result.angle_deg:.3f}\nthreshold={result.threshold}\n"
        f"scale={result.scale:.3f}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Plaque recadrée ou image de véhicule")
    parser.add_argument("--vehicle", action="store_true", help="Détecter et recadrer les plaques")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "phase3" / "example")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Image illisible : {args.image}")
    if args.vehicle:
        from .detection import DEFAULT_MODEL, detect
        from ultralytics import YOLO
        if not DEFAULT_MODEL.is_file():
            parser.error(f"Modèle absent : {DEFAULT_MODEL}")
        plates = [item.crop for item in detect(image, YOLO(str(DEFAULT_MODEL)))]
    else:
        plates = [image]
    for index, plate in enumerate(plates, 1):
        result = preprocess_plate(plate)
        folder = args.output / f"plate_{index:02d}"
        save_stages(result, folder)
        print(f"{folder} : angle={result.angle_deg:.2f}°, binarisation={result.threshold}")
    print(f"{len(plates)} plaque(s) traitée(s)")


if __name__ == "__main__":
    main()
