"""Compare l'ajout d'une variante grise simple aux sorties OCR enregistrées."""

import argparse
import json
from dataclasses import asdict

import cv2
import numpy as np

from .preprocessing import preprocess_plate
from .recognition import RecognitionResult, _tokens, get_reader, normalize_text
from .validate_recognition import OUT, edit_distance, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    baseline_path = OUT / 'predictions_three_variants.json'
    if not baseline_path.exists():
        baseline_path = OUT / 'predictions.json'
    baseline = {row['crop']: row for row in json.loads(
        baseline_path.read_text(encoding='utf-8'))}
    reader = get_reader(gpu=not args.cpu)
    results = []
    for row in read_rows():
        image = cv2.imread(str(OUT / 'crops' / row['crop']))
        gray = preprocess_plate(image).gray
        tokens = _tokens(reader, gray)
        candidates = [RecognitionResult(**value) for value in baseline[row['crop']]['variants']]
        if tokens:
            text = ''.join(token.text for token in tokens)
            candidates.append(RecognitionResult(
                text, normalize_text(text), float(np.mean([token.confidence for token in tokens])),
                tokens, 'plain_gray'))
        best = max(candidates, key=lambda item: item.confidence) if candidates else None
        results.append(dict(crop=row['crop'], status=row['status'], reference=row['reference'],
                            baseline=baseline[row['crop']]['predictions']['confidence_first'],
                            prediction=best.formatted_text if best else '',
                            selected_variant=best.variant if best else 'none',
                            variants=[asdict(candidate) for candidate in candidates]))
        print(f'{len(results)} / 50', flush=True)
    reviewed = [row for row in results if row['status'] == 'verified']
    metrics = {}
    for strategy in ('baseline', 'prediction'):
        pairs = [(normalize_text(row['reference']), normalize_text(row[strategy]))
                 for row in reviewed]
        metrics[strategy] = dict(
            correct=sum(a == b for a, b in pairs), total=len(pairs),
            character_error_rate=sum(edit_distance(a, b) for a, b in pairs)
            / sum(len(a) for a, _ in pairs)) if pairs else None
    report = dict(metrics=metrics, results=results)
    (OUT / 'gray_experiment.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
