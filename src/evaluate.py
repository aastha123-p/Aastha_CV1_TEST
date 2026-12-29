import argparse
import csv
import json
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = BASE_DIR / "runs" / "detect" / "baseline" / "weights" / "best.pt"
DEFAULT_DATA = BASE_DIR / "Dataset" / "data.yaml"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained YOLO detector on the test split and save per-class metrics."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(DEFAULT_WEIGHTS),
        help="Path to trained model weights (.pt).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA),
        help="Path to data.yaml.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Dataset split to evaluate on.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Evaluation image size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to evaluate on ('cpu' or '0').",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="baseline_test_eval",
        help="Subfolder name under runs/detect/ for evaluation artifacts.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        plots=True,
        project=str(BASE_DIR / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
    )

    out_dir = BASE_DIR / "runs" / "detect" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    names = model.names
    box = metrics.box

    overall = {
        "split": args.split,
        "weights": str(weights_path),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
    }

    per_class = []
    class_indices = list(box.ap_class_index) if box.ap_class_index is not None else []
    for i, cls_idx in enumerate(class_indices):
        cls_idx = int(cls_idx)
        p, r, ap50, ap = box.class_result(i)
        per_class.append(
            {
                "class_id": cls_idx,
                "class_name": names.get(cls_idx, str(cls_idx)),
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "mAP50": round(float(ap50), 4),
                "mAP50_95": round(float(ap), 4),
            }
        )

    summary = {"overall": overall, "per_class": per_class}
    json_path = out_dir / f"{args.split}_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_path = out_dir / f"{args.split}_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_id", "class_name", "precision", "recall", "mAP50", "mAP50_95"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "class_id": "ALL",
                "class_name": "overall",
                "precision": overall["precision"],
                "recall": overall["recall"],
                "mAP50": overall["mAP50"],
                "mAP50_95": overall["mAP50_95"],
            }
        )
        writer.writerows(per_class)

    print(f"\n=== Evaluation Summary ({args.split} split) ===")
    print(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'mAP50':>10} {'mAP50-95':>10}")
    print("-" * 62)
    print(
        f"{'OVERALL':<18} {overall['precision']:>10.4f} {overall['recall']:>10.4f} "
        f"{overall['mAP50']:>10.4f} {overall['mAP50_95']:>10.4f}"
    )
    for row in per_class:
        print(
            f"{row['class_name']:<18} {row['precision']:>10.4f} {row['recall']:>10.4f} "
            f"{row['mAP50']:>10.4f} {row['mAP50_95']:>10.4f}"
        )

    print(f"\nSaved JSON metrics to: {json_path}")
    print(f"Saved CSV metrics to:  {csv_path}")
    print(f"Confusion matrix & plots saved in: {out_dir}")


if __name__ == "__main__":
    main()
