"""Évalue la lecture séparée des champs sur les recadrages de validation."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import cv2

from .recognition import (RecognitionResult, get_reader, normalize_text, select_best_result,
                          recognize_variants)
from .recognition_fields import recognize_fields, recognize_rectified
from .validate_recognition import OUT, edit_distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--directory', type=Path, default=OUT)
    args = parser.parse_args()
    english = get_reader(('en',), gpu=not args.cpu)
    arabic = get_reader(('ar', 'en'), gpu=not args.cpu)
    directory = args.directory
    prediction_path = directory / 'predictions.json'
    baseline = {row['crop']: row for row in json.loads(
        prediction_path.read_text(encoding='utf-8'))} if prediction_path.exists() else {}
    with (directory / 'transcriptions.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    results = []
    for row in rows:
        image = cv2.imread(str(directory / 'crops' / row['crop']))
        result = recognize_fields(image, english=english, arabic=arabic)
        rectified = recognize_rectified(image, arabic=arabic)
        if row['crop'] in baseline:
            previous = select_best_result([RecognitionResult(**v) for v in baseline[row['crop']]['variants']])
        else:
            previous = select_best_result(recognize_variants(image, reader=arabic))
        candidates = [previous, rectified]
        if result is not None:
            candidates.append(result)
        best = select_best_result(candidates)
        old = previous.formatted_text
        results.append(dict(crop=row['crop'], reference=row['reference'], status=row['status'],
                            baseline=old, prediction=result.formatted_text if result else old,
                            rectified=rectified.formatted_text, hybrid=best.formatted_text,
                            rectified_result=asdict(rectified), selected_variant=best.variant,
                            fields=asdict(result) if result else None))
        print(f'{len(results)} / {len(rows)}', flush=True)
    metrics = {}
    for method in ('baseline', 'prediction', 'rectified', 'hybrid'):
        pairs = [(normalize_text(row['reference']), normalize_text(row[method]))
                 for row in results if row['status'] == 'verified']
        metrics[method] = dict(correct=sum(a == b for a, b in pairs), total=len(pairs),
                              character_error_rate=sum(edit_distance(a, b) for a, b in pairs)
                              / sum(len(a) for a, _ in pairs)) if pairs else None
    report = dict(metrics=metrics, results=results)
    (directory / 'fields_experiment.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
