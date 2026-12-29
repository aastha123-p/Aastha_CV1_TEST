"""Dataset verification, statistics, and ground-truth visualization tool."""

import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_simple_yaml(yaml_path: Path) -> Dict:
    """Minimal parser for YOLO data.yaml (no external PyYAML dependency)."""
    data: Dict = {"names": {}}
    in_names = False
    for raw in yaml_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.strip() == "names:":
            in_names = True
            continue
        if in_names and (line.startswith(" ") or line.startswith("\t")):
            key, val = line.strip().split(":", 1)
            data["names"][int(key.strip())] = val.strip().strip("'\"")
        else:
            in_names = False
            if ":" in line:
                key, val = line.split(":", 1)
                data[key.strip()] = val.strip().strip("'\"")
    return data


class DatasetAnalyzer:
    """Inspects a YOLO-format dataset and saves summary stats and GT samples."""

    def __init__(self, data_yaml: Path, output_dir: Path, seed: int = 42):
        self.data_yaml = Path(data_yaml)
        self.output_dir = Path(output_dir)
        self.gt_samples_dir = self.output_dir / "gt_samples"
        self.seed = seed

        self.cfg = load_simple_yaml(self.data_yaml)

        self.root = Path(self.cfg["path"])
        names = self.cfg["names"]
        self.names: Dict[int, str] = (
            {int(k): v for k, v in names.items()}
            if isinstance(names, dict)
            else {i: v for i, v in enumerate(names)}
        )

    def _split_paths(self, split: str) -> Tuple[Path, Path]:
        img_rel = Path(self.cfg[split])
        img_dir = self.root / img_rel
        # Standard YOLO convention: replace 'images' segment with 'labels'
        parts = list(img_rel.parts)
        if "images" in parts:
            parts[parts.index("images")] = "labels"
        lbl_dir = self.root / Path(*parts)
        return img_dir, lbl_dir

    def _validate_label_file(
        self, lbl_path: Path
    ) -> Tuple[List[Tuple[int, float, float, float, float]], List[str]]:
        valid_boxes = []
        issues = []
        if not lbl_path.exists():
            return valid_boxes, ["missing_label"]

        text = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            return valid_boxes, ["empty_label"]

        for line_no, line in enumerate(text.splitlines(), start=1):
            parts = line.strip().split()
            if len(parts) < 5:
                issues.append(f"line_{line_no}:too_few_fields")
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:5])
            except ValueError:
                issues.append(f"line_{line_no}:non_numeric")
                continue

            if cls_id not in self.names:
                issues.append(f"line_{line_no}:invalid_class_id_{cls_id}")
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                issues.append(f"line_{line_no}:out_of_range_box")
                continue
            valid_boxes.append((cls_id, xc, yc, w, h))

        return valid_boxes, issues

    def analyze_split(self, split: str) -> Dict:
        img_dir, lbl_dir = self._split_paths(split)
        img_files = sorted(
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )

        class_counts = Counter()
        widths, heights = [], []
        unreadable = []
        missing_labels = []
        empty_labels = []
        invalid_entries = []
        drawable_samples = []

        for img_path in img_files:
            img = cv2.imread(str(img_path))
            if img is None:
                unreadable.append(img_path.name)
                continue
            h, w = img.shape[:2]
            widths.append(w)
            heights.append(h)

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes, issues = self._validate_label_file(lbl_path)
            if "missing_label" in issues:
                missing_labels.append(img_path.name)
            elif "empty_label" in issues:
                empty_labels.append(img_path.name)
            else:
                other = [i for i in issues if i not in ("missing_label", "empty_label")]
                if other:
                    invalid_entries.append({"image": img_path.name, "issues": other})

            for cls_id, *_ in boxes:
                class_counts[self.names[cls_id]] += 1

            if boxes:
                drawable_samples.append((img_path, boxes))

        total_instances = sum(class_counts.values())
        distribution = {
            name: {
                "count": int(class_counts.get(name, 0)),
                "percent": round(class_counts.get(name, 0) / total_instances * 100, 2)
                if total_instances > 0
                else 0.0,
            }
            for name in self.names.values()
        }

        return {
            "split": split,
            "image_dir": str(img_dir),
            "label_dir": str(lbl_dir),
            "num_images": len(img_files),
            "num_instances": total_instances,
            "dimensions": {
                "min_width": min(widths) if widths else 0,
                "max_width": max(widths) if widths else 0,
                "avg_width": round(sum(widths) / len(widths), 1) if widths else 0,
                "min_height": min(heights) if heights else 0,
                "max_height": max(heights) if heights else 0,
                "avg_height": round(sum(heights) / len(heights), 1) if heights else 0,
            },
            "class_distribution": distribution,
            "unreadable_images": unreadable,
            "missing_labels_count": len(missing_labels),
            "empty_labels_count": len(empty_labels),
            "empty_labels": empty_labels[:20],
            "invalid_entries_count": len(invalid_entries),
            "invalid_entries": invalid_entries[:20],
            "_drawable_samples": drawable_samples,
        }

    def save_gt_visualizations(
        self, samples: List[Tuple[Path, List]], count: int = 20
    ) -> List[str]:
        self.gt_samples_dir.mkdir(parents=True, exist_ok=True)
        rng = random.Random(self.seed)
        chosen = rng.sample(samples, min(count, len(samples)))
        saved = []

        for idx, (img_path, boxes) in enumerate(chosen, start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            for cls_id, xc, yc, bw, bh in boxes:
                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(
                    img,
                    self.names[cls_id],
                    (x1, max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 220, 0),
                    2,
                )
            out_path = self.gt_samples_dir / f"{idx:02d}_{img_path.stem}_gt.jpg"
            cv2.imwrite(str(out_path), img)
            saved.append(out_path.name)
        return saved

    def run(self, num_vis: int = 20) -> Dict:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        summary = {"data_yaml": str(self.data_yaml), "classes": self.names, "splits": {}}
        all_samples = []

        for split in ("train", "val", "test"):
            stats = self.analyze_split(split)
            all_samples.extend(stats.pop("_drawable_samples"))
            summary["splits"][split] = stats

        saved_vis = self.save_gt_visualizations(all_samples, count=num_vis)
        summary["gt_visualizations_saved"] = len(saved_vis)
        summary["gt_visualizations_dir"] = str(self.gt_samples_dir)

        out_json = self.output_dir / "dataset_summary.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def main():
    base_dir = Path(__file__).resolve().parent.parent
    analyzer = DatasetAnalyzer(
        data_yaml=base_dir / "Dataset" / "data.yaml",
        output_dir=base_dir / "results",
        seed=42,
    )
    summary = analyzer.run(num_vis=20)

    print("=== Dataset Summary ===")
    for split, s in summary["splits"].items():
        print(
            f"  {split:>5}: {s['num_images']:3d} images | {s['num_instances']:4d} instances | "
            f"empty={s['empty_labels_count']} | missing={s['missing_labels_count']} | "
            f"invalid={s['invalid_entries_count']} | unreadable={len(s['unreadable_images'])}"
        )
    print(f"Saved {summary['gt_visualizations_saved']} GT visualizations to: {summary['gt_visualizations_dir']}")
    print(f"Saved dataset summary to: {base_dir / 'results' / 'dataset_summary.json'}")


if __name__ == "__main__":
    main()
