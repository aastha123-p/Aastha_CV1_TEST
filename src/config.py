"""Centralized project paths and default pipeline configuration."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable paths and defaults shared across training, eval, and inference."""

    base_dir: Path = BASE_DIR
    dataset_dir: Path = BASE_DIR / "Dataset"
    data_yaml: Path = BASE_DIR / "Dataset" / "data.yaml"
    models_dir: Path = BASE_DIR / "models"
    baseline_weights: Path = BASE_DIR / "models" / "baseline" / "best.pt"
    baseline_onnx: Path = BASE_DIR / "models" / "baseline" / "best.onnx"
    improved_weights: Path = BASE_DIR / "models" / "improved" / "best.pt"
    results_dir: Path = BASE_DIR / "results"
    runs_dir: Path = BASE_DIR / "runs" / "detect"
    reports_dir: Path = BASE_DIR / "reports"
    default_test_images: Path = BASE_DIR / "test_images"

    # Pipeline defaults
    seed: int = 42
    default_imgsz: int = 640
    default_conf: float = 0.25
    default_iou: float = 0.50
    default_device: str = "cpu"


CONFIG = ProjectConfig()
