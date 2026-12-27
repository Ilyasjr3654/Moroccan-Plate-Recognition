"""Prépare une file de transcription de plaques du split train uniquement."""

import argparse
import csv
import random
import re
from pathlib import Path

import cv2

from .prepare_dataset import DATA, ROOT

OUT = ROOT / 'data' / 'recognition'
SOURCE_KEY = re.compile(r'^(.*?)(?:_jpg\.rf\.|\.jpg\.rf\.)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=250)
    parser.add_argument('--seed', type=int, default=20261221)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit doit être positif')
    manifest = OUT / 'annotation_queue.csv'
    if manifest.exists():
        raise FileExistsError(f'File existante, conservée : {manifest}')
    folders = DATA / 'train'
    paths = sorted((folders / 'images').glob('*.jpg'))
    random.Random(args.seed).shuffle(paths)
    unique = {}
    for path in paths:
        match = SOURCE_KEY.match(path.name)
        key = match.group(1) if match else path.stem
        unique.setdefault(key, path)
    rows = []
    crops = OUT / 'annotation_crops'
    crops.mkdir(parents=True, exist_ok=True)
    for path in unique.values():
        label = folders / 'labels' / f'{path.stem}.txt'
        image = cv2.imread(str(path))
        if image is None or not label.is_file():
            continue
        height, width = image.shape[:2]
        for index, line in enumerate(label.read_text(encoding='utf-8').splitlines(), 1):
            _, xc, yc, box_w, box_h = map(float, line.split())
            x1, x2 = max(0, round((xc-box_w/2)*width)), min(width, round((xc+box_w/2)*width))
            y1, y2 = max(0, round((yc-box_h/2)*height)), min(height, round((yc+box_h/2)*height))
            name = f'{path.stem}_{index}.jpg'
            if not cv2.imwrite(str(crops/name), image[y1:y2, x1:x2]):
                raise OSError(name)
            rows.append(dict(crop=name, source=path.name, reference='', status='pending'))
            if len(rows) >= args.limit:
                break
        if len(rows) >= args.limit:
            break
    with manifest.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['crop', 'source', 'reference', 'status'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} recadrages préparés depuis {len(unique)} sources distinctes.')
    print(manifest)


if __name__ == '__main__':
    main()
