"""Export baseline YOLOv8 model to ONNX and benchmark CPU inference latency vs PyTorch."""

import json
import statistics
import time
from pathlib import Path
from typing import Dict, List

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PT = BASE_DIR / "models" / "baseline" / "best.pt"
TEST_IMG_DIR = BASE_DIR / "Dataset" / "images" / "test"
OUT_JSON = BASE_DIR / "results" / "metrics" / "onnx_latency_benchmark.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class OnnxBenchmark:
    """Exports a YOLO .pt model to ONNX and compares CPU latency against PyTorch."""

    def __init__(self, weights_path: Path, imgsz: int = 640, num_images: int = 20):
        self.weights_path = Path(weights_path)
        self.imgsz = imgsz
        self.num_images = num_images
        self.onnx_path = self.weights_path.with_suffix(".onnx")

    def export(self) -> Path:
        model = YOLO(str(self.weights_path))
        exported = model.export(format="onnx", imgsz=self.imgsz, dynamic=False, simplify=False)
        self.onnx_path = Path(exported)
        print(f"Exported ONNX model to: {self.onnx_path}")
        return self.onnx_path

    def _sample_images(self) -> List[Path]:
        imgs = sorted(
            p for p in TEST_IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        return imgs[: self.num_images]

    def _benchmark_model(self, model_path: Path, images: List[Path]) -> Dict[str, float]:
        model = YOLO(str(model_path), task="detect")
        # Warmup (excluded from timing)
        for _ in range(3):
            model.predict(source=str(images[0]), imgsz=self.imgsz, device="cpu", verbose=False)

        timings_ms = []
        for img_path in images:
            t0 = time.perf_counter()
            model.predict(source=str(img_path), imgsz=self.imgsz, device="cpu", verbose=False)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = statistics.mean(timings_ms)
        return {
            "num_images": len(images),
            "avg_ms": round(avg_ms, 2),
            "median_ms": round(statistics.median(timings_ms), 2),
            "min_ms": round(min(timings_ms), 2),
            "max_ms": round(max(timings_ms), 2),
            "fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        }

    def run(self) -> Dict:
        if not self.onnx_path.exists():
            self.export()
        images = self._sample_images()
        if not images:
            raise ValueError(f"No images found in {TEST_IMG_DIR}")

        print(f"Benchmarking PyTorch ({self.weights_path.name}) on {len(images)} CPU images...")
        pt_stats = self._benchmark_model(self.weights_path, images)

        print(f"Benchmarking ONNX ({self.onnx_path.name}) on {len(images)} CPU images...")
        onnx_stats = self._benchmark_model(self.onnx_path, images)

        speedup = pt_stats["avg_ms"] / onnx_stats["avg_ms"] if onnx_stats["avg_ms"] > 0 else 0.0
        report = {
            "device": "cpu",
            "imgsz": self.imgsz,
            "pytorch_weights": str(self.weights_path),
            "onnx_weights": str(self.onnx_path),
            "pytorch_size_mb": round(self.weights_path.stat().st_size / (1024 * 1024), 2),
            "onnx_size_mb": round(self.onnx_path.stat().st_size / (1024 * 1024), 2),
            "pytorch": pt_stats,
            "onnx": onnx_stats,
            "speedup_onnx_vs_pytorch": round(speedup, 2),
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def main():
    report = OnnxBenchmark(DEFAULT_PT, imgsz=640, num_images=20).run()
    print("\n=== PyTorch vs ONNX CPU Latency Benchmark ===")
    print(f"  PyTorch: avg={report['pytorch']['avg_ms']} ms | median={report['pytorch']['median_ms']} ms | FPS={report['pytorch']['fps']}")
    print(f"  ONNX:    avg={report['onnx']['avg_ms']} ms | median={report['onnx']['median_ms']} ms | FPS={report['onnx']['fps']}")
    print(f"  Speedup (PyTorch / ONNX): {report['speedup_onnx_vs_pytorch']}x")
    print(f"  Saved to: {OUT_JSON}")


if __name__ == "__main__":
    main()
