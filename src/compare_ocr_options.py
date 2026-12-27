"""Compare un alphabet limité ou une lecture directe du recadrage avec EasyOCR."""

import argparse
import json
from dataclasses import asdict

import cv2

from .recognition import (PLATE_CHARACTERS, RecognitionResult, get_reader,
                          normalize_text, recognize_variants, select_best_result)
from .validate_recognition import OUT, edit_distance, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--mode', choices=['alphabet', 'full-plate'], default='alphabet')
    args = parser.parse_args()
    baseline = {row['crop']: row for row in json.loads(
        (OUT / 'predictions.json').read_text(encoding='utf-8'))}
    reader = get_reader(gpu=not args.cpu)
    rows = read_rows()
    results = []
    for row in rows:
        image = cv2.imread(str(OUT / 'crops' / row['crop']))
        experimental = recognize_variants(
            image, reader=reader,
            allowlist=PLATE_CHARACTERS if args.mode == 'alphabet' else None,
            whole_plate=args.mode == 'full-plate')
        for candidate in experimental:
            candidate.variant += '_' + args.mode.replace('-', '_')
        original = [RecognitionResult(**item) for item in baseline[row['crop']]['variants']]
        results.append(dict(
            crop=row['crop'], reference=row['reference'], status=row['status'],
            baseline=select_best_result(original).formatted_text,
            experimental=select_best_result(experimental).formatted_text,
            combined=select_best_result(original + experimental).formatted_text,
            variants=[asdict(item) for item in experimental]))
        print(f'{len(results)} / {len(rows)}', flush=True)
    reviewed = [row for row in results if row['status'] == 'verified']
    metrics = {}
    for strategy in ('baseline', 'experimental', 'combined'):
        pairs = [(normalize_text(row['reference']), normalize_text(row[strategy]))
                 for row in reviewed]
        metrics[strategy] = dict(
            correct=sum(a == b for a, b in pairs), total=len(pairs),
            character_error_rate=sum(edit_distance(a, b) for a, b in pairs)
            / sum(len(a) for a, _ in pairs)) if pairs else None
    report = dict(mode=args.mode, alphabet=PLATE_CHARACTERS if args.mode == 'alphabet' else None,
                  metrics=metrics, results=results)
    (OUT / (args.mode.replace('-', '_') + '_experiment.json')).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
