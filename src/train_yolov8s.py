"""Higher-capacity training run: YOLOv8s (11.2M params) for 50 epochs at native imgsz=640 on CPU."""

import json
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_YAML = BASE_DIR / "Dataset" / "data.yaml"
PROJECT_DIR = BASE_DIR / "runs" / "detect"
RUN_NAME = "exp_yolov8s_50ep"

HYPERPARAMS = {
    "model": "yolov8s.pt",
    "data": str(DATA_YAML),
    "epochs": 50,
    "imgsz": 640,
    "batch": 8,
    "device": "cpu",
    "workers": 2,
    "seed": 42,
    "patience": 15,
    "cos_lr": True,
    "optimizer": "auto",
    "pretrained": True,
    "project": str(PROJECT_DIR),
    "name": RUN_NAME,
    "exist_ok": True,
}


class StrongerModelTrainer:
    """Trains a higher-capacity YOLO model while preserving previous baseline runs."""

    def __init__(self, hyperparams: dict):
        self.hyperparams = dict(hyperparams)
        self.run_dir = Path(self.hyperparams["project"]) / self.hyperparams["name"]

    def save_config(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        hp_path = self.run_dir / "hyperparameters.json"
        hp_path.write_text(json.dumps(self.hyperparams, indent=2), encoding="utf-8")
        return hp_path

    def train(self):
        hp_path = self.save_config()
        print(f"Saved hyperparameters to: {hp_path}")
        print(
            f"Starting {self.hyperparams['model']} training "
            f"({self.hyperparams['epochs']} epochs, imgsz={self.hyperparams['imgsz']}, cpu)..."
        )
        model = YOLO(self.hyperparams["model"])
        train_kwargs = {k: v for k, v in self.hyperparams.items() if k != "model"}
        model.train(**train_kwargs)


def main():
    trainer = StrongerModelTrainer(HYPERPARAMS)
    trainer.train()


if __name__ == "__main__":
    main()
