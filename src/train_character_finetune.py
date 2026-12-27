"""Fine-tune the public character detector on conservative project labels."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from .recognition_yolo_chars import PUBLIC_MODEL

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/recognition/character_finetune_v1/data.yaml"
RUNS = ROOT / "results/phase5/character_finetune_runs"
CHECKPOINT = ROOT / "models/plate_chars_finetune_v1.pt"
REPORT = ROOT / "results/phase5/character_finetune_training.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--initial-model", type=Path, default=PUBLIC_MODEL)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--project", type=Path, default=RUNS)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=0.0005)
    parser.add_argument("--name", default="v1")
    args = parser.parse_args()
    data = args.data if args.data.is_absolute() else ROOT / args.data
    initial_model = (args.initial_model if args.initial_model.is_absolute()
                     else ROOT / args.initial_model)
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    report_path = args.report if args.report.is_absolute() else ROOT / args.report
    project = args.project if args.project.is_absolute() else ROOT / args.project
    if not data.is_file() or not initial_model.is_file():
        parser.error("Générer les pseudo-annotations et vérifier le checkpoint initial")
    device = (0 if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    model = YOLO(str(initial_model))
    model.train(
        data=str(data), epochs=args.epochs, patience=8, imgsz=args.imgsz,
        batch=args.batch, workers=0, device=device, seed=42, deterministic=True,
        optimizer="AdamW", lr0=args.lr0, lrf=0.1, weight_decay=0.01,
        degrees=4, translate=0.03, scale=0.12, shear=1,
        perspective=0.0003, hsv_h=0.01, hsv_s=0.12, hsv_v=0.18,
        fliplr=0, flipud=0, mosaic=0, mixup=0, copy_paste=0,
        rect=True, amp=True, plots=False, cache=False,
        project=str(project), name=args.name, exist_ok=True,
        verbose=False,
    )
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights/best.pt"
    if not best.is_file():
        raise FileNotFoundError(best)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, checkpoint)
    with (run_dir / "results.csv").open(encoding="utf-8", newline="") as stream:
        epoch_rows = list(csv.DictReader(stream))
    highest_map_row = max(epoch_rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    report = {
        "initial_model": initial_model.relative_to(ROOT).as_posix(),
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "data": data.relative_to(ROOT).as_posix(),
        "run_dir": run_dir.relative_to(ROOT).as_posix(),
        "device": str(device), "epochs_requested": args.epochs,
        "epochs_completed": len(epoch_rows),
        "highest_pseudo_val_map50_95_epoch": int(highest_map_row["epoch"]),
        "highest_pseudo_val_map50_95": float(highest_map_row["metrics/mAP50-95(B)"]),
        "batch": args.batch, "imgsz": args.imgsz, "lr0": args.lr0,
        "best_model_bytes": checkpoint.stat().st_size,
        "note": "Fine-tuning on pseudo character boxes aligned to visually verified plate strings. Pseudo-label mAP is not an independent OCR metric; evaluate complete plates separately.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
