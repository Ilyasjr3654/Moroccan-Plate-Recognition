"""Entraîne YOLOv8n sur les plaques et évalue le meilleur checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "detection" / "grouped_v2"
RUN = ROOT / "results" / "phase2" / "train"
MODEL = ROOT / "models" / "plate_yolov8n_grouped_v2.pt"


def device_name() -> str:
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def evaluate(model: YOLO, yaml_path: Path, split: str, device: str,
             name: str | None = None) -> dict:
    result = model.val(data=str(yaml_path), split=split, imgsz=640, batch=8,
                       device=device, workers=0, project=str(ROOT / "results" / "phase2"),
                       name=name or f"evaluation_{split}", exist_ok=True, plots=True)
    return {
        "split": split,
        "precision": float(result.box.mp),
        "recall": float(result.box.mr),
        "map50": float(result.box.map50),
        "map75": float(result.box.map75),
        "map50_95": float(result.box.map),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--data", type=Path, default=DATA / "data.yaml")
    parser.add_argument("--device", default=device_name())
    parser.add_argument("--run-name", default="grouped_v2",
                        help="Nom distinct du dossier d'entraînement Ultralytics")
    parser.add_argument("--output-model", type=Path, default=MODEL,
                        help="Checkpoint de sortie à utiliser comme modèle actif")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs et batch doivent être positifs")
    if not args.data.is_file():
        parser.error(f"Dataset absent : {args.data}")
    run_dir = (RUN.parent / args.run_name).resolve()
    if not run_dir.is_relative_to(RUN.parent.resolve()):
        parser.error("Le nom d'exécution doit rester dans results/phase2.")
    output_model = args.output_model if args.output_model.is_absolute() else ROOT / args.output_model
    output_model = output_model.resolve()
    if not output_model.is_relative_to(ROOT):
        parser.error("Le checkpoint de sortie doit rester dans le projet.")
    RUN.parent.mkdir(parents=True, exist_ok=True)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    detector = YOLO(args.model)
    detector.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=640,
                   batch=args.batch, device=args.device, workers=0, seed=42,
                   deterministic=True, patience=6, project=str(RUN.parent),
                   name=args.run_name, exist_ok=True, plots=True)
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(best)
    shutil.copy2(best, output_model)
    model = YOLO(str(output_model))
    results = {
        "checkpoint": str(output_model.relative_to(ROOT)),
        "source_model": args.model,
        "data": str(args.data.resolve().relative_to(ROOT)),
        "device": args.device,
        "run_name": args.run_name,
        "requested_epochs": args.epochs,
        "batch": args.batch,
        "validation": evaluate(model, args.data, "val", args.device,
                                name=f"evaluation_{args.run_name}_val"),
        "test": evaluate(model, args.data, "test", args.device,
                         name=f"evaluation_{args.run_name}_test"),
    }
    report_name = "metrics.json" if args.run_name == "train" else f"{args.run_name}_metrics.json"
    path = RUN.parent / report_name
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
