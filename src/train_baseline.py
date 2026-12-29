import json
import os
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_YAML = os.path.join(BASE_DIR, "Dataset", "data.yaml")
PROJECT_DIR = os.path.join(BASE_DIR, "runs", "detect")
RUN_NAME = "baseline"

HYPERPARAMS = {
    "model": "yolov8n.pt",
    "data": DATA_YAML,
    "epochs": 25,
    "imgsz": 640,
    "batch": 8,
    "device": "cpu",
    "workers": 2,
    "seed": 42,
    "patience": 10,
    "optimizer": "auto",
    "lr0": 0.01,
    "pretrained": True,
    "project": PROJECT_DIR,
    "name": RUN_NAME,
    "exist_ok": True,
}


def main():
    os.makedirs(os.path.join(PROJECT_DIR, RUN_NAME), exist_ok=True)
    hp_path = os.path.join(PROJECT_DIR, RUN_NAME, "hyperparameters.json")
    with open(hp_path, "w", encoding="utf-8") as f:
        json.dump(HYPERPARAMS, f, indent=2)
    print(f"Saved hyperparameters to {hp_path}")

    model = YOLO(HYPERPARAMS["model"])
    train_kwargs = {k: v for k, v in HYPERPARAMS.items() if k != "model"}
    model.train(**train_kwargs)


if __name__ == "__main__":
    main()

