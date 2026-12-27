"""Évalue YOLO sur test et le pipeline complet sur les transcriptions disponibles."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .detection import DEFAULT_MODEL, detect
from .prepare_dataset import DATA, ROOT
from .recognition import get_reader, normalize_text, recognize_plate
from .validate_recognition import edit_distance

OUT = ROOT / 'results' / 'phase6'


def iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, first[2]-first[0]) * max(0, first[3]-first[1])
    area_b = max(0, second[2]-second[0]) * max(0, second[3]-second[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def box_from_line(line, width, height):
    _, xc, yc, w, h = map(float, line.split())
    return (round((xc-w/2)*width), round((yc-h/2)*height),
            round((xc+w/2)*width), round((yc+h/2)*height))


def evaluate_detection(model, confidence, save_errors=False):
    rows = []
    for path in sorted((DATA / 'test' / 'images').glob('*.jpg')):
        image = cv2.imread(str(path))
        label = DATA / 'test' / 'labels' / f'{path.stem}.txt'
        truth = [box_from_line(line, image.shape[1], image.shape[0])
                 for line in label.read_text(encoding='utf-8').splitlines() if line.strip()]
        predicted = detect(image, model, confidence)
        scores = [[iou((item.x1, item.y1, item.x2, item.y2), box) for box in truth]
                  for item in predicted]
        matched_predictions, matched_truth = set(), set()
        matches = []
        while scores:
            best = max(((scores[i][j], i, j) for i in range(len(scores))
                        for j in range(len(truth)) if i not in matched_predictions
                        and j not in matched_truth), default=None)
            if best is None or best[0] < .5:
                break
            overlap, pred_index, truth_index = best
            matched_predictions.add(pred_index)
            matched_truth.add(truth_index)
            matches.append(dict(prediction=pred_index, truth=truth_index,
                                iou=overlap, confidence=predicted[pred_index].confidence))
        rows.append(dict(image=path.name, ground_truth=len(truth), detections=len(predicted),
                         matches=matches, missed=len(truth)-len(matched_truth),
                         false_positives=len(predicted)-len(matched_predictions),
                         truth_boxes=[list(box) for box in truth],
                         prediction_boxes=[dict(box=[p.x1, p.y1, p.x2, p.y2],
                                                confidence=p.confidence)
                                           for p in predicted]))
        if save_errors and (len(truth) != len(matched_truth) or len(predicted) != len(matched_predictions)):
            preview = image.copy()
            for index, box in enumerate(truth):
                color = (0, 180, 0) if index in matched_truth else (0, 0, 255)
                cv2.rectangle(preview, box[:2], box[2:], color, 2)
            for index, item in enumerate(predicted):
                color = (255, 120, 0) if index not in matched_predictions else (0, 180, 0)
                cv2.rectangle(preview, (item.x1, item.y1), (item.x2, item.y2), color, 1)
            cv2.imwrite(str(OUT / f"detection_error_{path.stem}.jpg"), preview)
    truth_count = sum(row['ground_truth'] for row in rows)
    detection_count = sum(row['detections'] for row in rows)
    matched = sum(len(row['matches']) for row in rows)
    return dict(images=len(rows), ground_truth=truth_count, detections=detection_count,
                matched_iou_50=matched, recall=matched/truth_count if truth_count else 0,
                precision=matched/detection_count if detection_count else 0,
                missed=truth_count-matched, false_positives=detection_count-matched,
                rows=rows)


def evaluate_ocr(model, reader, confidence, iou_threshold, use_paddle=False,
                 use_yolo_chars=False, character_model=None):
    manifest = ROOT / 'results' / 'phase5' / 'holdout' / 'transcriptions.csv'
    crops_dir = manifest.parent / 'crops'
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    reviewed = [row for row in rows if row['status'] == 'verified']
    results = []
    for row in reviewed:
        image = cv2.imread(str(crops_dir / row['crop']))
        source = DATA / row['source']
        vehicle = cv2.imread(str(source))
        detections = detect(vehicle, model, confidence)
        height, width = vehicle.shape[:2]
        # Holdout references are from valid, so recover their YOLO ground truth.
        label = source.parent.parent / 'labels' / f'{source.stem}.txt'
        truth = [box_from_line(line, width, height)
                 for line in label.read_text(encoding='utf-8').splitlines() if line.strip()]
        best = max(((iou((item.x1, item.y1, item.x2, item.y2), box), index, item)
                    for index, item in enumerate(detections)
                    for box in truth), default=(0.0, -1, None), key=lambda item: item[0])
        oracle = recognize_plate(image, reader=reader, gpu=True, use_paddle=use_paddle,
                                 use_yolo_chars=use_yolo_chars,
                                 character_model=character_model)
        predicted = recognize_plate(best[2].crop, reader=reader, gpu=True,
                                    use_paddle=use_paddle,
                                    use_yolo_chars=use_yolo_chars,
                                    character_model=character_model) if best[2] is not None and best[0] >= iou_threshold else None
        reference = normalize_text(row['reference'])
        output = normalize_text(predicted.formatted_text) if predicted else ''
        results.append(dict(image=row['source'], reference=row['reference'],
                            detection_count=len(detections), best_iou=best[0],
                            matched=best[0] >= iou_threshold,
                            oracle=oracle.formatted_text, pipeline=predicted.formatted_text if predicted else '',
                            needs_review=predicted.needs_review if predicted else True,
                            ocr_variant=predicted.variant if predicted else 'no_detection',
                            oracle_exact=normalize_text(oracle.formatted_text) == reference,
                            pipeline_exact=output == reference))
        print(f'{len(results)} / {len(reviewed)}', flush=True)
    total_chars = sum(len(normalize_text(row['reference'])) for row in results)
    report = dict(plates=len(results), matches_at_iou=iou_threshold,
                  matched=sum(row['matched'] for row in results),
                  detection_recall=sum(row['matched'] for row in results)/len(results) if results else 0,
                  oracle_exact=sum(row['oracle_exact'] for row in results),
                  pipeline_exact=sum(row['pipeline_exact'] for row in results),
                  needs_review=sum(row['needs_review'] for row in results),
                  character_error_rate=sum(edit_distance(normalize_text(row['reference']),
                                                        normalize_text(row['pipeline']))
                                           for row in results)/total_chars if total_chars else 0,
                  rows=results)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--iou', type=float, default=.5)
    parser.add_argument('--easyocr', action='store_true',
                        help='Évalue EasyOCR au lieu de PP-OCRv5')
    args = parser.parse_args()
    if not 0 < args.confidence < 1 or not 0 < args.iou <= 1:
        parser.error('les seuils doivent être dans ]0, 1]')
    if not DEFAULT_MODEL.is_file():
        parser.error(f'Modèle absent : {DEFAULT_MODEL}')
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(DEFAULT_MODEL))
    reader = get_reader(('ar', 'en'), gpu=True)
    detection = evaluate_detection(model, args.confidence, save_errors=True)
    threshold_sweep = []
    for threshold in (.10, .25, .50):
        result = detection if threshold == args.confidence else evaluate_detection(model, threshold)
        threshold_sweep.append(dict(confidence=threshold,
                                    precision=result['precision'], recall=result['recall'],
                                    false_positives=result['false_positives'],
                                    missed=result['missed']))
    ocr = evaluate_ocr(model, reader, args.confidence, args.iou,
                       use_paddle=not args.easyocr)
    report = dict(model=str(DEFAULT_MODEL.relative_to(ROOT)), confidence=args.confidence,
                  ocr_backend='easyocr' if args.easyocr else 'paddle',
                  detection=detection, threshold_sweep=threshold_sweep, pipeline=ocr,
                  note='La transcription de caractères est évaluée sur 13 références visuelles du split valid. Les 156 images test évaluent uniquement YOLO.')
    path = OUT / ('easyocr_baseline.json' if args.easyocr else 'evaluation.json')
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'detection'} |
                     {'detection_summary': {k: v for k, v in detection.items() if k != 'rows'}},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
