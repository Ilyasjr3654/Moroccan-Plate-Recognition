"""Lecteur de champs de plaques avec les reconnaisseurs PP-OCRv5 préentraînés."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import cv2

from .plate_layout import rectify_plate, split_plate_fields
from .recognition import OCRToken, RecognitionResult, normalize_text

ARABIC_LETTERS = 'ءآأؤإئابتثجحخدذرزسشصضطظعغفقكلمنهوي'
LOCAL_MODELS = Path(__file__).resolve().parents[1] / 'models' / 'paddleocr'


def _local_model_option(name: str) -> dict[str, str]:
    folder = LOCAL_MODELS / name
    required = ('inference.yml', 'inference.json', 'inference.pdiparams')
    return {'model_dir': str(folder)} if all((folder / part).is_file() for part in required) else {}


@lru_cache(maxsize=1)
def get_paddle_readers():
    """Charge les modèles spécialisés une seule fois, sur CPU."""
    from paddleocr import TextRecognition

    return (
        TextRecognition(model_name='en_PP-OCRv5_mobile_rec', device='cpu',
                        **_local_model_option('en_PP-OCRv5_mobile_rec')),
        TextRecognition(model_name='arabic_PP-OCRv5_mobile_rec', device='cpu',
                        **_local_model_option('arabic_PP-OCRv5_mobile_rec')),
    )


def _predict(reader, image: np.ndarray) -> tuple[str, float]:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    outputs = reader.predict(input=image, batch_size=1)
    if not outputs:
        return '', 0.0
    result = outputs[0].json['res']
    return normalize_text(result.get('rec_text', '')), float(result.get('rec_score', 0.0))


def _clean_arabic_field(text: str) -> str:
    """Retire les artefacts latins qu'un OCR arabe ajoute parfois aux lettres."""
    return ''.join(char for char in normalize_text(text) if char in ARABIC_LETTERS)


def recognize_paddle_fields(plate: np.ndarray) -> RecognitionResult | None:
    """Reconnaît séparément numéro, lettre arabe et région, ou renvoie None."""
    if not isinstance(plate, np.ndarray) or plate.size == 0:
        return None
    try:
        english, arabic = get_paddle_readers()
    except ImportError:
        return None

    gray = rectify_plate(plate)
    boxes = split_plate_fields(gray)
    if len(boxes) != 3:
        return None

    tokens = []
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        if x2 <= x1 or y2 <= y1:
            return None
        text, confidence = _predict(arabic if index == 1 else english,
                                    gray[y1:y2, x1:x2])
        if index == 1:
            text = _clean_arabic_field(text)
            valid = len(text) == 1 and text in ARABIC_LETTERS
        else:
            valid = text.isascii() and text.isdigit() and 1 <= len(text) <= (5 if index == 0 else 2)
        if not valid:
            return None
        tokens.append(OCRToken(text, confidence, [[x1, y1], [x2, y2]]))

    text = ''.join(token.text for token in tokens)
    return RecognitionResult(text, text,
                             float(np.mean([token.confidence for token in tokens])),
                             tokens, 'paddle_fields')
