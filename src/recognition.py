"""Reconnaissance OCR des plaques prétraitées avec EasyOCR arabe + anglais."""

import argparse
import json
import logging
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .preprocessing import preprocess_plate

ROOT = Path(__file__).resolve().parents[1]
PLATE_PATTERN = re.compile(r"([0-9]{1,5})([ء-ي])([0-9]{1,5})")
COMPLETE_PLATE_PATTERN = re.compile(r"[0-9]{1,5}[ء-غف-ي][0-9]{1,2}")
SERIES_ALIF_VARIANTS = frozenset("اآإ")
PLATE_CHARACTERS = "0123456789٠١٢٣٤٥٦٧٨٩ءآأؤإئابتثجحخدذرزسشصضطظعغفقكلمنهوي"
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ALLOWED = re.compile(r"[0-9A-Za-z؀-ۿ]")


@dataclass
class OCRToken:
    text: str
    confidence: float
    box: list[list[int]]


@dataclass
class RecognitionResult:
    raw_text: str
    normalized_text: str
    confidence: float
    tokens: list[OCRToken]
    variant: str
    needs_review: bool = False

    @property
    def formatted_text(self) -> str:
        return format_plate_number(self.normalized_text)

    @property
    def format_complete(self) -> bool:
        """Vérifie la structure attendue, sans garantir les caractères lus."""
        return COMPLETE_PLATE_PATTERN.fullmatch(normalize_text(self.formatted_text)) is not None


def normalize_text(text: str) -> str:
    """Nettoie l'OCR sans modifier les lettres arabes reconnues."""
    text = unicodedata.normalize("NFKC", text).translate(ARABIC_DIGITS)
    return "".join(char for char in text if ALLOWED.fullmatch(char))


def canonicalize_series_alif(text: str) -> str:
    """Apply the project's أ transcription convention to a simple plate."""
    match = PLATE_PATTERN.fullmatch(text)
    if match is None:
        return text
    left, letter, right = match.groups()
    if letter in SERIES_ALIF_VARIANTS:
        letter = "أ"
    return f"{left}{letter}{right}"


def format_plate_number(text: str) -> str:
    """Présente une lecture compatible sous la forme numéro | lettre | région.

    Une région a au plus deux chiffres. L'ordre n'est inversé que lorsque
    la longueur des groupes permet de distinguer le numéro de la région.
    """
    # Preserve normalized_text as the raw OCR output; canonicalize only the
    # displayed ordinary-plate transcription.
    text = canonicalize_series_alif(text)
    match = PLATE_PATTERN.fullmatch(text)
    if match is None:
        return text
    left, letter, right = match.groups()
    # Some OCR variants read the plate from right to left and keep the
    # registration number padded (for example, 073أ22215). Treat a short
    # zero-padded left field as the region and restore the canonical order.
    left_without_padding = left.lstrip("0") or "0"
    if len(left_without_padding) <= 2 and len(right) > 2:
        return f"{right} | {letter} | {left_without_padding}"
    if len(left) > 2 and len(right) <= 2:
        return f"{left} | {letter} | {right}"
    if len(right) > 2 and len(left) <= 2:
        return f"{right} | {letter} | {left}"
    return f"{left}{letter}{right}"


@lru_cache(maxsize=2)
def get_reader(languages: tuple[str, ...] = ("ar", "en"), gpu: bool = True):
    try:
        import easyocr
    except ImportError as exc:
        raise RuntimeError("EasyOCR est absent. Installer easyocr dans .venv.") from exc
    storage = ROOT / "models" / "easyocr"
    storage.mkdir(parents=True, exist_ok=True)
    return easyocr.Reader(list(languages), gpu=gpu, verbose=False,
                          model_storage_directory=str(storage),
                          user_network_directory=str(storage))


def _tokens(reader, image: np.ndarray, allowlist: str | None = None,
            whole_plate: bool = False, standard_detection: bool = False) -> list[OCRToken]:
    if whole_plate:
        results = reader.recognize(image, detail=1, paragraph=False, allowlist=allowlist)
    elif standard_detection:
        results = reader.readtext(image, detail=1, paragraph=False, allowlist=allowlist)
    else:
        results = reader.readtext(image, detail=1, paragraph=False, min_size=8,
                                  mag_ratio=2.0, text_threshold=0.35,
                                  low_text=0.2, link_threshold=0.2, allowlist=allowlist)
    tokens = []
    for box, text, confidence in results:
        points = [[int(round(x)), int(round(y))] for x, y in box]
        value = normalize_text(text)
        if value:
            tokens.append(OCRToken(value, float(confidence), points))
    return sorted(tokens, key=lambda token: min(point[0] for point in token.box))


def recognize_variants(plate: np.ndarray, reader=None, gpu: bool = True,
                       allowlist: str | None = None,
                       whole_plate: bool = False) -> list[RecognitionResult]:
    if not isinstance(plate, np.ndarray) or plate.size == 0:
        raise ValueError("Une image de plaque non vide est attendue")
    prepared = preprocess_plate(plate)
    if reader is None:
        reader = get_reader(("ar", "en"), gpu)
    variants = [
        ("deskewed_gray", prepared.deskewed),
        ("enhanced_gray", prepared.enhanced),
        ("binary", prepared.binary),
        ("plain_gray", prepared.gray),
    ]
    candidates = []
    for name, image in variants:
        tokens = _tokens(reader, image, allowlist=allowlist, whole_plate=whole_plate)
        text = "".join(token.text for token in tokens)
        if text:
            confidence = float(np.mean([token.confidence for token in tokens]))
            candidates.append(RecognitionResult(text, normalize_text(text), confidence,
                                                tokens, name))
    return candidates


def select_best_result(candidates: list[RecognitionResult]) -> RecognitionResult:
    """Privilégie une structure complète, puis la confiance EasyOCR."""
    if not candidates:
        return RecognitionResult("", "", 0.0, [], "none")
    def score(result: RecognitionResult):
        structured = result.variant in ('separate_fields', 'rectified_gray', 'rectified_enhanced')
        return result.format_complete, structured, result.confidence

    return max(candidates, key=score)


def recognize_plate(plate: np.ndarray, reader=None, gpu: bool = True,
                    advanced: bool = True, use_paddle: bool = True,
                    use_yolo_chars: bool = False,
                    character_model=None) -> RecognitionResult:
    candidates = recognize_variants(plate, reader=reader, gpu=gpu)
    if advanced:
        from .recognition_fields import recognize_fields, recognize_rectified
        reader = reader if reader is not None else get_reader(('ar', 'en'), gpu)
        candidates.append(recognize_rectified(plate, arabic=reader, gpu=gpu))
        fields = recognize_fields(plate, arabic=reader, gpu=gpu)
        if fields is not None:
            candidates.append(fields)
    paddle_result = None
    if advanced and use_paddle:
        try:
            from .recognition_paddle import recognize_paddle_fields
            paddle_result = recognize_paddle_fields(plate)
            if paddle_result is not None:
                candidates.append(paddle_result)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "PP-OCRv5 indisponible; repli EasyOCR (%s)", exc
            )
    yolo_results = []
    if advanced and use_yolo_chars:
        from .recognition_yolo_chars import recognize_yolo_characters

        models = (character_model if isinstance(character_model, (tuple, list))
                  else (character_model,))
        for model in models:
            try:
                yolo_results.append(recognize_yolo_characters(
                    plate, model=model, repair_extra=True))
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "YOLO caractères indisponible; repli OCR existant (%s)", exc
                )
    # The primary checkpoint keeps priority. The secondary model can rescue a
    # plate only when the primary output has an incomplete plate structure.
    yolo_result = next((result for result in yolo_results if result.format_complete),
                       yolo_results[0] if yolo_results else None)
    fallback = select_best_result(candidates)
    # This priority was fixed on the development crops: a valid Paddle field
    # read first, then a complete character sequence, then EasyOCR.
    selected = (paddle_result if paddle_result is not None else
                yolo_result if yolo_result is not None and yolo_result.format_complete else
                fallback)
    complete_reads = {
        normalize_text(candidate.formatted_text)
        for candidate in candidates + yolo_results
        if candidate.format_complete and candidate.formatted_text
    }
    # Confidence belongs to an individual OCR run; it is not a calibrated
    # probability. Disagreement between valid complete reads must therefore
    # trigger human review even when one run reports a high score.
    selected.needs_review = len(complete_reads) > 1
    return selected


def recognize_characters(candidates, reader=None, gpu: bool = True) -> list[OCRToken]:
    """OCR optionnel de chaque candidat issu de la phase 4."""
    if reader is None:
        reader = get_reader(("ar", "en"), gpu)
    output = []
    for candidate in candidates:
        tokens = _tokens(reader, candidate.image)
        if tokens:
            best = max(tokens, key=lambda token: token.confidence)
            output.append(OCRToken(best.text, best.confidence, [[candidate.x1, candidate.y1],
                                                                 [candidate.x2, candidate.y2]]))
        else:
            output.append(OCRToken("", 0.0, [[candidate.x1, candidate.y1],
                                             [candidate.x2, candidate.y2]]))
    return output


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Plaque recadrée ou image de véhicule")
    parser.add_argument("--vehicle", action="store_true", help="Détecter la plaque par YOLOv8")
    parser.add_argument("--cpu", action="store_true", help="Forcer EasyOCR sur le CPU")
    parser.add_argument("--basic", action="store_true", help="Comparer avec la lecture précédente à quatre variantes")
    parser.add_argument("--easyocr", action="store_true",
                        help="Utiliser EasyOCR au lieu de PP-OCRv5")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "phase5" / "recognition.json")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Image illisible : {args.image}")
    plates = [image]
    if args.vehicle:
        from .detection import DEFAULT_MODEL, detect
        from ultralytics import YOLO
        if not DEFAULT_MODEL.is_file():
            parser.error(f"Modèle absent : {DEFAULT_MODEL}")
        plates = [item.crop for item in detect(image, YOLO(str(DEFAULT_MODEL)))]
    reader = get_reader(("ar", "en"), gpu=not args.cpu)
    results = [recognize_plate(plate, reader=reader, gpu=not args.cpu,
                               advanced=not args.basic,
                               use_paddle=not args.easyocr) for plate in plates]
    payload = [{"raw_text": item.raw_text, "normalized_text": item.normalized_text,
                "formatted_text": item.formatted_text,
                "format_complete": item.format_complete,
                "needs_review": item.needs_review,
                "confidence": item.confidence, "variant": item.variant,
                "tokens": [asdict(token) for token in item.tokens],
                "note": "Confiance EasyOCR, sans transcription de référence."}
               for item in results]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    for index, item in enumerate(results, 1):
        review = " À VÉRIFIER (désaccord entre variantes)" if item.needs_review else ""
        print(f"plaque {index}: {item.formatted_text or '(aucun texte)'} "
              f"confiance_ocr={item.confidence:.3f} variante={item.variant} "
              f"format_complet={item.format_complete}{review}")
    print(args.output)


if __name__ == "__main__":
    main()
