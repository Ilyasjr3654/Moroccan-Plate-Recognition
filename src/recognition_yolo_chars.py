"""Character detector for cropped Moroccan plates.

The application uses a locally fine-tuned Siinlab checkpoint; the unmodified
public checkpoint remains available for reproducible comparisons.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .recognition import COMPLETE_PLATE_PATTERN, OCRToken, RecognitionResult, normalize_text

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_MODEL = ROOT / "models/siinlab_ocr_candidate.pt"
DEFAULT_MODEL = ROOT / "models/plate_chars_finetune_v1.pt"
SECONDARY_MODEL = ROOT / "models/plate_chars_finetune_v2.pt"

# Published in Siinlab's src/utils.py. Names are read from the checkpoint,
# so class IDs cannot silently change the transcription.
CHARACTER_MAP = {
    **{str(digit): str(digit) for digit in range(10)},
    "a": "أ", "b": "ب", "c": "و", "d": "د", "e": "ه", "w": "ض", "f": "W",
}


@lru_cache(maxsize=3)
def get_character_model(model_path: Path = DEFAULT_MODEL) -> YOLO:
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint de caractères absent : {model_path}")
    model = YOLO(str(model_path))
    unknown = set(model.names.values()) - CHARACTER_MAP.keys()
    if unknown:
        raise ValueError(f"Classes de caractères inconnues : {sorted(unknown)}")
    return model


def remove_extra_character(tokens: list[OCRToken]) -> tuple[list[OCRToken], bool]:
    """Remove one clearly weaker false detection if it restores plate syntax."""
    raw = "".join(token.text for token in tokens)
    if COMPLETE_PLATE_PATTERN.fullmatch(raw):
        return tokens, False
    candidates = []
    for index, token in enumerate(tokens):
        without = raw[:index] + raw[index + 1:]
        if COMPLETE_PLATE_PATTERN.fullmatch(without):
            candidates.append((token.confidence, index))
    if not candidates:
        return tokens, False
    candidates.sort()
    weakest, index = candidates[0]
    if weakest > 0.8 or (len(candidates) > 1 and candidates[1][0] - weakest < 0.1):
        return tokens, False
    return tokens[:index] + tokens[index + 1:], True


def recognize_yolo_characters(plate: np.ndarray, model: YOLO | None = None,
                              confidence: float = 0.15, imgsz: int = 640,
                              repair_extra: bool = False) -> RecognitionResult:
    """Detect characters and read them from left to right in image coordinates."""
    if not isinstance(plate, np.ndarray) or plate.ndim != 3 or plate.shape[2] != 3 or not plate.size:
        raise ValueError("Une plaque BGR non vide est attendue")
    if not 0 < confidence < 1:
        raise ValueError("Le seuil doit être compris entre 0 et 1")
    model = model if model is not None else get_character_model()
    result = model.predict(source=plate, imgsz=imgsz, conf=confidence, verbose=False)[0]
    boxes = sorted(result.boxes,
                   key=lambda box: float((box.xyxy[0][0] + box.xyxy[0][2]) / 2))
    tokens = []
    for box in boxes:
        class_id = int(box.cls.item())
        label = model.names[class_id]
        char = CHARACTER_MAP.get(label)
        if char is None:
            continue
        x1, y1, x2, y2 = [int(round(float(value))) for value in box.xyxy[0]]
        tokens.append(OCRToken(char, float(box.conf.item()), [[x1, y1], [x2, y2]]))
    repaired = False
    if repair_extra:
        tokens, repaired = remove_extra_character(tokens)
    raw = "".join(token.text for token in tokens)
    score = float(np.mean([token.confidence for token in tokens])) if tokens else 0.0
    variant = "yolo_characters_repaired" if repaired else "yolo_characters"
    return RecognitionResult(raw, normalize_text(raw), score, tokens, variant)
