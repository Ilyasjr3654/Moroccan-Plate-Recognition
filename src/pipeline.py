"""Analyse d'une image de véhicule, de la détection à la transcription."""

from .detection import detect
from .recognition import recognize_plate


def analyze_vehicle(image, detector, reader, gpu, threshold, ocr_backend='paddle',
                    character_models=None):
    if ocr_backend not in {'easyocr', 'paddle', 'hybrid'}:
        raise ValueError("ocr_backend doit valoir 'easyocr', 'paddle' ou 'hybrid'")
    plates = detect(image, detector, confidence=threshold)
    readings = []
    for plate in plates:
        if min(plate.crop.shape[:2]) < 8:
            from .recognition import RecognitionResult
            readings.append(RecognitionResult("", "", 0.0, [], "none"))
        else:
            readings.append(recognize_plate(plate.crop, reader=reader, gpu=gpu,
                                            use_paddle=ocr_backend != 'easyocr',
                                            use_yolo_chars=ocr_backend == 'hybrid',
                                            character_model=character_models))
    return plates, readings
