"""Entraîne un OCR CRNN expérimental sur les plaques transcrites du projet."""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .recognition import normalize_text
from .validate_recognition import edit_distance

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'data' / 'recognition'
MODEL_PATH = ROOT / 'models' / 'plate_crnn.pt'
CHARS = '0123456789ءآأؤإئابتثجحخدذرزسشصضطظعغفقكلمنهوي'
CHAR_TO_ID = {char: index + 1 for index, char in enumerate(CHARS)}
ID_TO_CHAR = {value: key for key, value in CHAR_TO_ID.items()}
HEIGHT, WIDTH = 48, 320


class PlateCRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d((2, 1)), nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d((2, 1)))
        self.sequence = nn.LSTM(128, 128, num_layers=2, bidirectional=True,
                                dropout=.15, batch_first=True)
        self.output = nn.Linear(256, len(CHARS) + 1)

    def forward(self, image):
        features = self.cnn(image).mean(dim=2).permute(0, 2, 1)
        sequence, _ = self.sequence(features)
        return self.output(sequence).log_softmax(2)


def read_rows(split):
    with (CORPUS / f'{split}.csv').open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_image(path, augment=False):
    image = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Image illisible : {path}')
    height, width = image.shape
    scaled_width = min(WIDTH, max(1, round(width * HEIGHT / height)))
    image = cv2.resize(image, (scaled_width, HEIGHT), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((HEIGHT, WIDTH), 255, np.uint8)
    canvas[:, :scaled_width] = image
    if augment:
        if random.random() < .5:
            canvas = cv2.convertScaleAbs(canvas, alpha=random.uniform(.8, 1.2),
                                         beta=random.randint(-18, 18))
        if random.random() < .3:
            noise = np.random.normal(0, random.uniform(1, 5), canvas.shape)
            canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if random.random() < .3:
            canvas = cv2.GaussianBlur(canvas, (3, 3), random.uniform(.1, .8))
    return torch.from_numpy(canvas.astype(np.float32)[None] / 127.5 - 1)


def encode(text):
    if not text or any(char not in CHAR_TO_ID for char in text):
        raise ValueError(f'Caractère inconnu dans {text!r}')
    return torch.tensor([CHAR_TO_ID[char] for char in text], dtype=torch.long)


def decode(logits):
    path = logits.argmax(1).tolist()
    output, previous = [], 0
    for value in path:
        if value and value != previous:
            output.append(ID_TO_CHAR[value])
        previous = value
    return ''.join(output)


def evaluate(model, rows, device):
    model.eval()
    output, exact, errors, chars = [], 0, 0, 0
    with torch.no_grad():
        for row in rows:
            prediction = decode(model(load_image(row['image']).unsqueeze(0).to(device))[0])
            reference = row['text']
            exact += prediction == reference
            errors += edit_distance(reference, prediction)
            chars += len(reference)
            output.append(dict(image=row['image'], reference=reference, prediction=prediction,
                               exact=prediction == reference))
    return dict(total=len(rows), exact=exact, exact_match=exact/len(rows) if rows else 0,
                character_error_rate=errors/chars if chars else 0, rows=output)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=160)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model-path', type=Path, default=MODEL_PATH)
    parser.add_argument('--report-path', type=Path,
                        default=ROOT / 'results' / 'phase5' / 'recognition_training.json')
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    train, test = read_rows('train'), read_rows('test')
    if not train or not test:
        parser.error('Les fichiers data/recognition/train.csv et test.csv doivent être remplis.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PlateCRNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train)
        model.train()
        losses = []
        for row in train:
            image = load_image(row['image'], augment=True).unsqueeze(0).to(device)
            target = encode(row['text']).to(device)
            prediction = model(image)
            input_lengths = torch.tensor([prediction.shape[1]], device=device)
            target_lengths = torch.tensor([target.numel()], device=device)
            loss = criterion(prediction.permute(1, 0, 2), target, input_lengths, target_lengths)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            history.append(dict(epoch=epoch, loss=float(np.mean(losses))))
            print(f"epoch {epoch}/{args.epochs} loss={history[-1]['loss']:.4f}", flush=True)
    result = evaluate(model, test, device)
    model_path = args.model_path if args.model_path.is_absolute() else ROOT / args.model_path
    report_path = args.report_path if args.report_path.is_absolute() else ROOT / args.report_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.cpu().state_dict(), characters=CHARS,
                    height=HEIGHT, width=WIDTH, seed=args.seed, epochs=args.epochs), model_path)
    model_reference = (str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT)
                       else str(model_path))
    report = dict(model=model_reference, device=str(device),
                  train_plates=len(train), test_plates=len(test), seed=args.seed,
                  epochs=args.epochs, history=history, evaluation=result,
                  note='Corpus encore réduit. Le holdout est séparé des images d’entraînement; les transcriptions sont visuellement relues, sans double annotation indépendante.')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'history'},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
