import json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS = BASE_DIR / "runs" / "detect" / "baseline" / "weights" / "best.pt"
TEST_IMG_DIR = BASE_DIR / "Dataset" / "images" / "test"
TEST_LBL_DIR = BASE_DIR / "Dataset" / "labels" / "test"
OUT_DIR = BASE_DIR / "runs" / "detect" / "baseline_test_eval"
WORST_DIR = OUT_DIR / "worst_10"

CONF_THRESH = 0.25
IOU_THRESH = 0.50
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_gt_boxes(lbl_path: Path, img_w: int, img_h: int):
    boxes = []
    if not lbl_path.exists():
        return boxes
    text = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return boxes
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError:
            continue
        x1 = (xc - w / 2) * img_w
        y1 = (yc - h / 2) * img_h
        x2 = (xc + w / 2) * img_w
        y2 = (yc + h / 2) * img_h
        boxes.append({
            "cls_id": cls_id,
            "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "area_ratio": round(w * h, 5),
        })
    return boxes


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main():
    WORST_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    names = model.names
    num_classes = len(names)
    # Rows = True class (+ background at index num_classes)
    # Cols = Pred class (+ background at index num_classes)
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=int)

    image_files = sorted(
        p for p in TEST_IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    per_image_reports = []

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = TEST_LBL_DIR / f"{img_path.stem}.txt"
        gt_boxes = load_gt_boxes(lbl_path, w, h)

        results = model.predict(
            source=str(img_path),
            conf=CONF_THRESH,
            imgsz=640,
            device="cpu",
            verbose=False,
        )
        res = results[0]
        pred_boxes = []
        if res.boxes is not None:
            for b in res.boxes:
                cls_id = int(b.cls.item())
                conf = float(b.conf.item())
                xyxy = [round(float(v), 1) for v in b.xyxy[0].tolist()]
                pw = (xyxy[2] - xyxy[0]) / w
                ph = (xyxy[3] - xyxy[1]) / h
                pred_boxes.append({
                    "cls_id": cls_id,
                    "cls_name": names.get(cls_id, str(cls_id)),
                    "conf": round(conf, 4),
                    "xyxy": xyxy,
                    "area_ratio": round(pw * ph, 5),
                })

        # Sort predictions by confidence descending
        pred_boxes.sort(key=lambda x: x["conf"], reverse=True)

        matched_gt = set()
        tp = []
        class_confusions = []
        fp = []

        for pred in pred_boxes:
            best_iou = 0.0
            best_gt_idx = -1
            for gi, gt in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                if gt["cls_id"] >= num_classes:
                    continue
                iou = compute_iou(pred["xyxy"], gt["xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gi

            if best_iou >= IOU_THRESH and best_gt_idx != -1:
                matched_gt.add(best_gt_idx)
                gt = gt_boxes[best_gt_idx]
                cm[gt["cls_id"], pred["cls_id"]] += 1
                if gt["cls_id"] == pred["cls_id"]:
                    tp.append({
                        "cls": names.get(gt["cls_id"], str(gt["cls_id"])),
                        "conf": pred["conf"],
                        "iou": round(best_iou, 3),
                    })
                else:
                    class_confusions.append({
                        "gt_cls": names.get(gt["cls_id"], str(gt["cls_id"])),
                        "pred_cls": pred["cls_name"],
                        "conf": pred["conf"],
                        "iou": round(best_iou, 3),
                        "xyxy": pred["xyxy"],
                    })
            else:
                cm[num_classes, pred["cls_id"]] += 1
                fp.append({
                    "pred_cls": pred["cls_name"],
                    "conf": pred["conf"],
                    "xyxy": pred["xyxy"],
                    "area_ratio": pred["area_ratio"],
                })

        fn = []
        for gi, gt in enumerate(gt_boxes):
            if gt["cls_id"] >= num_classes:
                continue
            if gi not in matched_gt:
                cm[gt["cls_id"], num_classes] += 1
                fn.append({
                    "gt_cls": names.get(gt["cls_id"], str(gt["cls_id"])),
                    "xyxy": gt["xyxy"],
                    "area_ratio": gt["area_ratio"],
                })

        error_score = len(fn) + len(fp) + 1.5 * len(class_confusions)
        per_image_reports.append({
            "image_name": img_path.name,
            "image_path": str(img_path),
            "img_size": [w, h],
            "num_gt": len(gt_boxes),
            "num_pred": len(pred_boxes),
            "tp_count": len(tp),
            "fn_count": len(fn),
            "fp_count": len(fp),
            "confusion_count": len(class_confusions),
            "error_score": round(error_score, 2),
            "fn": fn,
            "fp": fp,
            "class_confusions": class_confusions,
            "gt_boxes": [
                {**g, "cls_name": names.get(g["cls_id"], str(g["cls_id"]))}
                for g in gt_boxes
            ],
            "pred_boxes": pred_boxes,
        })

    # Print and save confusion matrix
    labels = [names[i] for i in range(num_classes)] + ["background"]
    cm_data = {"labels": labels, "matrix_true_rows_pred_cols": cm.tolist()}
    cm_path = OUT_DIR / "confusion_matrix_counts.json"
    cm_path.write_text(json.dumps(cm_data, indent=2), encoding="utf-8")

    # Find top confusion pairs (off-diagonal, excluding background)
    pairs = []
    for r in range(num_classes):
        for c in range(num_classes):
            if r != c and cm[r, c] > 0:
                pairs.append((int(cm[r, c]), names[r], names[c]))
    pairs.sort(reverse=True)
    print("\n=== Top Class-to-Class Confusions (True -> Pred) ===")
    for cnt, t_name, p_name in pairs[:15]:
        print(f"  {t_name:>16} -> {p_name:<16}: {cnt}")

    print("\n=== Top Missed Classes (True -> Background / FN) ===")
    fn_list = sorted(
        [(int(cm[r, num_classes]), names[r], int(cm[r, :].sum())) for r in range(num_classes)],
        reverse=True,
    )
    for cnt, name, total in fn_list:
        rate = (cnt / total * 100) if total > 0 else 0
        print(f"  {name:>16}: {cnt:3d} / {total:3d} missed ({rate:.1f}%)")

    print("\n=== Top Background False Positives (Background -> Pred / FP) ===")
    fp_list = sorted(
        [(int(cm[num_classes, c]), names[c]) for c in range(num_classes)],
        reverse=True,
    )
    for cnt, name in fp_list:
        print(f"  {name:>16}: {cnt:3d} FP")

    # Pick 10 worst images by error_score
    per_image_reports.sort(key=lambda x: (x["error_score"], x["fn_count"], x["fp_count"]), reverse=True)
    worst_10 = per_image_reports[:10]

    # Render annotated images (Green = GT, Red = Pred)
    for rank, rec in enumerate(worst_10, start=1):
        img = cv2.imread(rec["image_path"])
        if img is None:
            continue
        vis = img.copy()

        for g in rec["gt_boxes"]:
            x1, y1, x2, y2 = [int(round(v)) for v in g["xyxy"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = f"GT:{g['cls_name']}"
            cv2.putText(vis, label, (x1, max(16, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)

        for p in rec["pred_boxes"]:
            x1, y1, x2, y2 = [int(round(v)) for v in p["xyxy"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"P:{p['cls_name']} {p['conf']:.2f}"
            cv2.putText(vis, label, (x1, min(vis.shape[0] - 5, y2 + 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Header banner
        banner = np.zeros((34, vis.shape[1], 3), dtype=np.uint8)
        header = (
            f"#{rank} {rec['image_name']} | GT:{rec['num_gt']} Pred:{rec['num_pred']} "
            f"FN:{rec['fn_count']} FP:{rec['fp_count']} Conf:{rec['confusion_count']} "
            f"| GREEN=GT RED=PRED"
        )
        cv2.putText(banner, header[:120], (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        out_img = np.vstack([banner, vis])

        out_name = f"{rank:02d}_{Path(rec['image_name']).stem}_err.jpg"
        cv2.imwrite(str(WORST_DIR / out_name), out_img)
        rec["saved_vis"] = str(WORST_DIR / out_name)

    report_path = OUT_DIR / "worst_10_report.json"
    report_path.write_text(json.dumps(worst_10, indent=2), encoding="utf-8")

    print("\n=== Top 10 Worst Predictions ===")
    for rank, rec in enumerate(worst_10, start=1):
        print(
            f"  {rank:2d}. {rec['image_name']} | score={rec['error_score']} "
            f"(FN={rec['fn_count']}, FP={rec['fp_count']}, Conf={rec['confusion_count']}, GT={rec['num_gt']})"
        )
    print(f"\nSaved confusion counts to: {cm_path}")
    print(f"Saved worst-10 JSON report to: {report_path}")
    print(f"Saved worst-10 annotated images to: {WORST_DIR}")


if __name__ == "__main__":
    main()
