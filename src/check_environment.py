"""Teste la pile de calcul et la lecture des deux YAML sans lancer d'entraînement."""

import os
import platform
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_VERBOSE", "false")

import cv2
import matplotlib
import numpy as np
import streamlit
import torch
import torchvision
import ultralytics
import yaml
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset

DATA = Path(__file__).resolve().parents[1] / "data" / "detection"


def check_device() -> None:
    print("Python", platform.python_version())
    for library in (torch, torchvision, cv2, np, matplotlib, yaml, ultralytics, streamlit):
        print(library.__name__, library.__version__)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"
        props = torch.cuda.get_device_properties(0)
        print(props.name, round(props.total_memory / 2**30, 2), "Gio, CUDA", torch.version.cuda)
    elif torch.backends.mps.is_available():
        device = "mps"
    matrix = torch.ones((128, 128), device=device)
    torch.testing.assert_close(matrix @ matrix, matrix * 128)
    # La NMS supprime les rectangles redondants d'une même prédiction.
    boxes = torch.tensor([[0., 0., 4., 4.], [0., 0., 4., 4.]], device=device)
    scores = torch.tensor([.9, .8], device=device)
    if torchvision.ops.nms(boxes, scores, .5).tolist() != [0]:
        raise RuntimeError("Échec du test NMS")
    print("Produit matriciel et NMS OK sur", device)


def check_dataset(path: Path) -> None:
    config = check_det_dataset(str(path), autodownload=False)
    for split in ("train", "val", "test"):
        source = Path(config[split])
        expected = (len(source.read_text(encoding="utf-8").splitlines()) if source.is_file()
                    else len(list(source.glob("*.jpg"))))
        dataset = YOLODataset(img_path=str(source), data=config, task="detect",
                              augment=False, imgsz=640, cache=False)
        count = sum(len(r["bboxes"]) for r in dataset.labels)
        if len(dataset) != expected or any(len(r["bboxes"]) == 0 for r in dataset.labels):
            raise ValueError(f"Images ou annotations perdues dans {split}")
        print(path.name, split, len(dataset), "images,", count, "boîtes")


if __name__ == "__main__":
    check_device()
    for filename in ("data.yaml", "filtered.yaml"):
        check_dataset(DATA / filename)
