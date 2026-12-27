"""Prépare 50 plaques de validation et compare deux règles de sélection OCR."""

import argparse
import csv
import json
import random
from html import escape
from dataclasses import asdict
from pathlib import Path

import cv2

from .prepare_dataset import DATA, ROOT
from .recognition import (RecognitionResult, get_reader, normalize_text,
                          recognize_variants, select_best_result)
from .recognition_fields import recognize_fields, recognize_rectified

OUT = ROOT / 'results' / 'phase5' / 'validation'


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def prepare(limit):
    manifest = OUT / 'transcriptions.csv'
    if manifest.exists():
        raise FileExistsError(f'Transcriptions existantes à conserver : {manifest}')
    paths = sorted((DATA / 'valid' / 'images').glob('*'))
    random.Random(42).shuffle(paths)
    rows = []
    (OUT / 'crops').mkdir(parents=True, exist_ok=True)
    for path in paths:
        label = path.parent.parent / 'labels' / (path.stem + '.txt')
        if not label.exists():
            continue
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Image illisible : {path}')
        height, width = image.shape[:2]
        for index, line in enumerate(label.read_text().splitlines(), 1):
            _, xc, yc, w, h = map(float, line.split())
            x1, x2 = max(0, round((xc-w/2)*width)), min(width, round((xc+w/2)*width))
            y1, y2 = max(0, round((yc-h/2)*height)), min(height, round((yc+h/2)*height))
            name = f'{path.stem}_{index}.png'
            if not cv2.imwrite(str(OUT / 'crops' / name), image[y1:y2, x1:x2]):
                raise OSError(name)
            rows.append(dict(crop=name, source=str(path.relative_to(DATA)),
                             reference='', status='pending'))
            if len(rows) == limit:
                break
        if len(rows) == limit:
            break
    if not rows:
        raise ValueError('Aucune plaque de validation trouvée')
    with manifest.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} plaques préparées dans {manifest}')


def read_rows():
    with (OUT / 'transcriptions.csv').open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def gallery():
    cards = []
    for index, row in enumerate(read_rows(), 1):
        name = escape(row['crop'], quote=True)
        cards.append(f'<article><h2>Plaque {index}</h2><img src="crops/{name}">'
                     f'<p>{name}</p></article>')
    (OUT / 'gallery.html').write_text(
        '<!doctype html><html lang="fr"><meta charset="utf-8">'
        '<title>Transcription des plaques</title><style>'
        'body{font:16px Arial;margin:32px}article{padding:20px;border-bottom:1px solid #ccc}'
        'img{width:500px;max-width:100%;height:auto}p{overflow-wrap:anywhere}'
        '</style><h1>50 plaques à transcrire</h1>'
        '<p>Reporter chaque lecture dans transcriptions.csv, dans l’ordre physique '
        'gauche à droite. Utiliser le format numéro | lettre | région. '
        'Mettre le statut verified après vérification, ou unreadable si la plaque '
        'est illisible. Les prédictions OCR sont dans predictions.json.</p>'
        + ''.join(cards) + '</html>', encoding='utf-8')


def run(cpu):
    reader = get_reader(gpu=not cpu)
    results = []
    for row in read_rows():
        image = cv2.imread(str(OUT / 'crops' / row['crop']))
        variants = recognize_variants(image, reader=reader)
        predictions = {'length_first': '', 'confidence_first': '', 'structure_first': ''}
        if variants:
            predictions['length_first'] = max(
                variants, key=lambda item: (len(item.normalized_text), item.confidence)).formatted_text
            predictions['confidence_first'] = max(
                variants, key=lambda item: item.confidence).formatted_text
        predictions['structure_first'] = select_best_result(variants).formatted_text
        additional = [recognize_rectified(image, arabic=reader, gpu=not cpu)]
        fields = recognize_fields(image, arabic=reader, gpu=not cpu)
        if fields is not None:
            additional.append(fields)
        predictions['advanced'] = select_best_result(variants + additional).formatted_text
        results.append(dict(crop=row['crop'], predictions=predictions,
                            variants=[asdict(item) for item in variants],
                            advanced_variants=[asdict(item) for item in additional]))
        (OUT / 'predictions.json').write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'{len(results)} plaques traitées', flush=True)


def rescore():
    """Compare la nouvelle sélection sur les variantes déjà calculées."""
    path = OUT / 'predictions.json'
    rows = json.loads(path.read_text(encoding='utf-8'))
    for row in rows:
        candidates = [RecognitionResult(**item) for item in row['variants']]
        row['predictions']['structure_first'] = select_best_result(candidates).formatted_text
        if 'advanced_variants' in row:
            additional = [RecognitionResult(**item) for item in row['advanced_variants']]
            row['predictions']['advanced'] = select_best_result(candidates + additional).formatted_text
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')


def evaluate():
    rows = read_rows()
    if any(row['status'] not in ('pending', 'verified', 'unreadable') for row in rows):
        raise ValueError('Statut attendu : pending, verified ou unreadable')
    predictions = {row['crop']: row['predictions'] for row in json.loads(
        (OUT / 'predictions.json').read_text(encoding='utf-8'))}
    reviewed = [row for row in rows if row['status'] == 'verified']
    if any(not normalize_text(row['reference']) for row in reviewed):
        raise ValueError('Une transcription vérifiée est vide')
    if any(row['crop'] not in predictions for row in reviewed):
        raise ValueError('Prédiction absente pour une plaque vérifiée')
    current_method = 'advanced' if all('advanced' in value for value in predictions.values()) else 'structure_first'
    report = dict(total=len(rows), verified=len(reviewed), current_method=current_method,
                  unreadable=sum(row['status'] == 'unreadable' for row in rows),
                  pending=sum(row['status'] == 'pending' for row in rows), metrics=None)
    if reviewed:
        report['metrics'] = {}
        strategies = ['length_first', 'confidence_first', 'structure_first']
        if current_method == 'advanced':
            strategies.append('advanced')
        for strategy in strategies:
            pairs = [(normalize_text(row['reference']),
                      normalize_text(predictions[row['crop']][strategy])) for row in reviewed]
            report['metrics'][strategy] = dict(
                exact_match=sum(a == b for a, b in pairs) / len(pairs),
                character_error_rate=sum(edit_distance(a, b) for a, b in pairs)
                / sum(len(a) for a, _ in pairs))
    errors = []
    for row in reviewed:
        reference = normalize_text(row['reference'])
        predicted = predictions[row['crop']][current_method]
        if normalize_text(predicted) != reference:
            errors.append(dict(crop=row['crop'], reference=row['reference'],
                               prediction=predicted,
                               character_errors=edit_distance(reference, normalize_text(predicted))))
    (OUT / 'errors.json').write_text(
        json.dumps(errors, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'evaluation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'gallery', 'run', 'rescore', 'evaluate'])
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit doit être positif')
    if args.action == 'prepare':
        prepare(args.limit)
        gallery()
    elif args.action == 'gallery':
        gallery()
    elif args.action == 'run':
        run(args.cpu)
    elif args.action == 'rescore':
        rescore()
    else:
        rescore()
        evaluate()


if __name__ == '__main__':
    main()
