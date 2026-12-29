"""Standalone OOP YOLO inference script that exports detections to CSV."""

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = BASE_DIR / "runs" / "detect" / "baseline" / "weights" / "best.pt"
DEFAULT_SOURCE = BASE_DIR / "test_images"
DEFAULT_OUTPUT = BASE_DIR / "results" / "inference" / "predictions.csv"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class DetectorInference:
    """Runs trained YOLO model inference on a folder of images and writes a CSV."""

    def __init__(
        self,
        weights_path: Path,
        conf: float = 0.25,
        imgsz: int = 640,
        device: str = "cpu",
    ):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {self.weights_path}")
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.model = YOLO(str(self.weights_path))
        self.names = self.model.names

    def run_on_folder(
        self, source_dir: Path, out_csv: Path, save_vis: bool = False
    ) -> Dict[str, int]:
        source_dir = Path(source_dir)
        out_csv = Path(out_csv)
        if not source_dir.exists():
            raise FileNotFoundError(
                f"Source directory not found: {source_dir}. "
                "Pass --source <path_to_images> if your images are elsewhere."
            )

        image_files = sorted(
            p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not image_files:
            raise ValueError(f"No supported images found in {source_dir}")

        out_csv.parent.mkdir(parents=True, exist_ok=True)
        vis_dir = out_csv.parent / "visualizations"
        if save_vis:
            vis_dir.mkdir(parents=True, exist_ok=True)

        rows: List[Dict] = []
        empty_images = 0
        unreadable_images = 0

        for img_path in image_files:
            # Verify image is readable before running prediction
            if cv2.imread(str(img_path)) is None:
                unreadable_images += 1
                print(f"[WARN] Skipping unreadable image: {img_path.name}")
                continue

            results = self.model.predict(
                source=str(img_path),
                conf=self.conf,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            res = results[0]
            boxes = res.boxes

            if boxes is None or len(boxes) == 0:
                empty_images += 1
            else:
                for box in boxes:
                    cls_id = int(box.cls.item())
                    cls_name = self.names.get(cls_id, str(cls_id))
                    conf = round(float(box.conf.item()), 4)
                    x_min, y_min, x_max, y_max = [
                        round(float(v), 2) for v in box.xyxy[0].tolist()
                    ]
                    rows.append(
                        {
                            "image_name": img_path.name,
                            "class": cls_name,
                            "confidence": conf,
                            "x_min": x_min,
                            "y_min": y_min,
                            "x_max": x_max,
                            "y_max": y_max,
                        }
                    )

            if save_vis:
                res.save(filename=str(vis_dir / img_path.name))

        fieldnames = [
            "image_name",
            "class",
            "confidence",
            "x_min",
            "y_min",
            "x_max",
            "y_max",
        ]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        return {
            "processed_images": len(image_files) - unreadable_images,
            "unreadable_images": unreadable_images,
            "empty_images": empty_images,
            "total_detections": len(rows),
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLO inference on unseen images and export detections to CSV."
    )
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--source", type=str, default=str(DEFAULT_SOURCE))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save-vis", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    runner = DetectorInference(
        weights_path=Path(args.weights),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )
    summary = runner.run_on_folder(
        source_dir=Path(args.source),
        out_csv=Path(args.out),
        save_vis=args.save_vis,
    )
    print(f"Processed images: {summary['processed_images']}")
    print(f"Unreadable images skipped: {summary['unreadable_images']}")
    print(f"Images with 0 detections: {summary['empty_images']}")
    print(f"Total detections saved: {summary['total_detections']}")
    print(f"CSV saved to: {args.out}")


if __name__ == "__main__":
    main()
