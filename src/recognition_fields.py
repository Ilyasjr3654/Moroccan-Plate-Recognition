"""Lit séparément les champs d'une plaque avec les modèles anglais et arabe."""

import cv2
import numpy as np

from .plate_layout import rectify_plate, split_plate_fields
from .recognition import (OCRToken, RecognitionResult, get_reader, normalize_text,
                          _tokens, select_best_result)

ARABIC_LETTERS = 'ءآأؤإئابتثجحخدذرزسشصضطظعغفقكلمنهوي'


def recognize_rectified(plate, arabic=None, gpu=True):
    gray = rectify_plate(plate)
    arabic = arabic if arabic is not None else get_reader(('ar', 'en'), gpu)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    candidates = []
    for name, image in [('rectified_gray', gray), ('rectified_enhanced', enhanced)]:
        tokens = _tokens(arabic, image, standard_detection=True)
        if tokens:
            text = ''.join(token.text for token in tokens)
            candidates.append(RecognitionResult(text, text, float(np.mean([t.confidence for t in tokens])),
                                                tokens, name))
    return select_best_result(candidates)


def recognize_fields(plate, english=None, arabic=None, gpu=True):
    gray = rectify_plate(plate)
    boxes = split_plate_fields(gray)
    if not boxes:
        return None
    english = english if english is not None else get_reader(('en',), gpu)
    arabic = arabic if arabic is not None else get_reader(('ar', 'en'), gpu)
    tokens = []
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        if x2 <= x1 or y2 <= y1:
            return None
        crop = gray[y1:y2, x1:x2]
        reader = arabic if index == 1 else english
        allowed = None if index == 1 else '0123456789'
        variants = [crop, cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(crop)]
        candidates = []
        for image in variants:
            padded = cv2.copyMakeBorder(image, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
            readings = reader.readtext(image, detail=1, allowlist=allowed)
            readings += reader.recognize(padded if index == 1 else image,
                                         detail=1, allowlist=allowed)
            for _, text, confidence in readings:
                value = normalize_text(text)
                valid = len(value) == 1 and value in ARABIC_LETTERS if index == 1 else (
                    value.isascii() and value.isdigit() and 1 <= len(value) <= (5 if index == 0 else 2))
                if valid:
                    candidates.append((float(confidence), value))
        if not candidates:
            return None
        confidence, value = max(candidates, key=lambda item: item[0])
        tokens.append(OCRToken(value, confidence, [[x1, y1], [x2, y2]]))
    text = ''.join(token.text for token in tokens)
    return RecognitionResult(text, text, float(np.mean([t.confidence for t in tokens])),
                             tokens, 'separate_fields')
