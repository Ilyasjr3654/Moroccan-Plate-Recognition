"""Prépare 20 recadrages supplémentaires pour vérifier la généralisation OCR."""

import csv
import random

import cv2

from .prepare_dataset import DATA, ROOT
from .validate_recognition import read_rows


def main():
    directory = ROOT / 'results' / 'phase5' / 'holdout'
    manifest = directory / 'transcriptions.csv'
    if manifest.exists():
        raise FileExistsError(manifest)
    excluded = {row['source'].replace('\\', '/') for row in read_rows()}
    paths = [p for p in sorted((DATA / 'valid' / 'images').glob('*'))
             if p.relative_to(DATA).as_posix() not in excluded]
    random.Random(20261221).shuffle(paths)
    (directory / 'crops').mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        label = path.parent.parent / 'labels' / (path.stem + '.txt')
        if not label.exists():
            continue
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        for index, line in enumerate(label.read_text().splitlines(), 1):
            _, xc, yc, w, h = map(float, line.split())
            x1, x2 = max(0, round((xc-w/2)*width)), min(width, round((xc+w/2)*width))
            y1, y2 = max(0, round((yc-h/2)*height)), min(height, round((yc+h/2)*height))
            name = f'{path.stem}_{index}.png'
            if not cv2.imwrite(str(directory / 'crops' / name), image[y1:y2, x1:x2]):
                raise OSError(name)
            rows.append(dict(crop=name, source=path.relative_to(DATA).as_posix(),
                             reference='', status='pending'))
            if len(rows) == 20:
                break
        if len(rows) == 20:
            break
    with manifest.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['crop', 'source', 'reference', 'status'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} plaques supplémentaires préparées')


if __name__ == '__main__':
    main()
