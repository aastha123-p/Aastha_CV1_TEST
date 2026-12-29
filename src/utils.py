"""Shared utility functions for YOLO dataset handling and bounding-box geometry."""

from pathlib import Path
from typing import Dict, List, Tuple

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_simple_yaml(yaml_path: Path) -> Dict:
    """Parse a standard YOLO data.yaml without requiring PyYAML."""
    data: Dict = {"names": {}}
    in_names = False
    for raw in Path(yaml_path).read_text(encoding="utf-8").splitlines():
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


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    """Compute IoU between two boxes in [x_min, y_min, x_max, y_max] format."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def load_yolo_gt_boxes(
    lbl_path: Path, img_w: int, img_h: int
) -> List[Tuple[int, List[float]]]:
    """Load YOLO normalized labels and convert to pixel [x_min, y_min, x_max, y_max]."""
    boxes: List[Tuple[int, List[float]]] = []
    lbl_path = Path(lbl_path)
    if not lbl_path.exists():
        return boxes

    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        boxes.append((cls_id, [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]))
    return boxes


def list_images(folder: Path) -> List[Path]:
    """Return sorted list of supported image files inside folder."""
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
