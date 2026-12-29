"""Diagnostic report comparing raw vs unlabeled-excluded FP counts (never modifies Dataset/)."""

import json
from pathlib import Path
from typing import Dict, List

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS = BASE_DIR / "models" / "baseline" / "best.pt"
TEST_IMG_DIR = BASE_DIR / "Dataset" / "images" / "test"
TEST_LBL_DIR = BASE_DIR / "Dataset" / "labels" / "test"
OUT_JSON = BASE_DIR / "results" / "error_analysis" / "clean_diagnostic.json"

UNLABELED_IMAGES = {
    "site_image_154.jpg",
    "site_image_094.jpg",
    "site_image_283.jpg",
}
CONF_THRESH = 0.25
IOU_THRESH = 0.50
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iou_xyxy(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter)


class DiagnosticEvaluator:
    """Computes raw vs diagnostic P/R/F1 without touching any ground-truth files."""

    def __init__(self, weights_path: Path):
        self.model = YOLO(str(weights_path))

    def _load_gt(self, lbl_path: Path, w: int, h: int):
        boxes = []
        if not lbl_path.exists():
            return boxes
        for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            boxes.append(
                (cls_id, [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
            )
        return boxes

    def _score_counts(self, tp: int, fp: int, fn: int) -> Dict[str, float]:
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }

    def run(self) -> Dict:
        raw_tp = raw_fp = raw_fn = 0
        diag_tp = diag_fp = diag_fn = 0

        for img_path in sorted(TEST_IMG_DIR.iterdir()):
            if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS):
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            gt = self._load_gt(TEST_LBL_DIR / f"{img_path.stem}.txt", w, h)

            res = self.model.predict(
                source=str(img_path), conf=CONF_THRESH, imgsz=640, device="cpu", verbose=False
            )[0]
            preds = []
            if res.boxes is not None:
                for b in res.boxes:
                    preds.append((int(b.cls.item()), b.xyxy[0].tolist()))

            matched = set()
            tp = fp = 0
            for p_cls, p_box in preds:
                best_iou, best_idx = 0.0, -1
                for idx, (g_cls, g_box) in enumerate(gt):
                    if idx in matched or g_cls != p_cls:
                        continue
                    score = iou_xyxy(p_box, g_box)
                    if score > best_iou:
                        best_iou, best_idx = score, idx
                if best_iou >= IOU_THRESH and best_idx != -1:
                    matched.add(best_idx)
                    tp += 1
                else:
                    fp += 1
            fn = len(gt) - len(matched)

            raw_tp += tp
            raw_fp += fp
            raw_fn += fn
            if img_path.name not in UNLABELED_IMAGES:
                diag_tp += tp
                diag_fp += fp
                diag_fn += fn

        report = {
            "note": (
                "Diagnostic only — Dataset/ ground truth was NOT modified. "
                "Excludes 3 visually verified unlabeled/partially labeled test images."
            ),
            "excluded_images": sorted(UNLABELED_IMAGES),
            "conf_threshold": CONF_THRESH,
            "iou_threshold": IOU_THRESH,
            "raw_test_split": self._score_counts(raw_tp, raw_fp, raw_fn),
            "diagnostic_excl_3_unlabeled": self._score_counts(diag_tp, diag_fp, diag_fn),
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def main():
    report = DiagnosticEvaluator(WEIGHTS).run()
    print("=== Raw vs Diagnostic (Excluding 3 Unlabeled Test Images) ===")
    print("RAW:       ", report["raw_test_split"])
    print("DIAGNOSTIC:", report["diagnostic_excl_3_unlabeled"])
    print(f"Saved to: {OUT_JSON}")


if __name__ == "__main__":
    main()
