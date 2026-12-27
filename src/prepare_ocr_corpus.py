"""Assemble les transcriptions de plaques disponibles en corpus supervisé."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    sources = [
        (ROOT / 'results/phase5/validation/transcriptions.csv',
         ROOT / 'results/phase5/validation/crops', 'train', {'verified'}),
        (ROOT / 'results/phase5/holdout/transcriptions.csv',
         ROOT / 'results/phase5/holdout/crops', 'test', {'verified'}),
        (ROOT / 'data/recognition/annotation_queue.csv',
         ROOT / 'data/recognition/annotation_crops', 'train', {'verified'}),
    ]
    output = ROOT / 'data/recognition'
    output.mkdir(parents=True, exist_ok=True)
    records_by_split = {'train': {}, 'test': {}}
    for manifest, images, split, statuses in sources:
        with manifest.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row['status'] not in statuses or not row['reference'].strip():
                continue
            image = images / row['crop']
            if not image.is_file():
                raise FileNotFoundError(image)
            label = ''.join(row['reference'].split()).replace('|', '')
            record = dict(image=image.relative_to(ROOT).as_posix(), text=label,
                          source=row['source'], status=row['status'])
            records_by_split[split][record['image']] = record

    for split, by_image in records_by_split.items():
        records = list(by_image.values())
        destination = output / f'{split}.csv'
        with destination.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['image', 'text', 'source', 'status'])
            writer.writeheader()
            writer.writerows(records)
        print(f'{split}: {len(records)} plaques')


if __name__ == '__main__':
    main()
