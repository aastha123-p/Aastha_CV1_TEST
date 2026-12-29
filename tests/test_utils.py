"""Lightweight unit tests for core utilities and output CSV integrity."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.config import CONFIG
from src.utils import compute_iou, load_simple_yaml, load_yolo_gt_boxes


class TestProjectUtils(unittest.TestCase):
    def test_compute_iou_identical(self):
        box = [10.0, 20.0, 50.0, 60.0]
        self.assertAlmostEqual(compute_iou(box, box), 1.0, places=5)

    def test_compute_iou_disjoint(self):
        a = [0.0, 0.0, 10.0, 10.0]
        b = [20.0, 20.0, 30.0, 30.0]
        self.assertEqual(compute_iou(a, b), 0.0)

    def test_compute_iou_partial(self):
        a = [0.0, 0.0, 10.0, 10.0]
        b = [5.0, 0.0, 15.0, 10.0]
        self.assertAlmostEqual(compute_iou(a, b), 50.0 / 150.0, places=5)

    def test_load_simple_yaml_reads_data_yaml(self):
        self.assertTrue(CONFIG.data_yaml.exists())
        cfg = load_simple_yaml(CONFIG.data_yaml)
        self.assertIn("names", cfg)
        self.assertEqual(len(cfg["names"]), 10)
        self.assertEqual(cfg["names"][0], "person")

    def test_load_yolo_gt_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            lbl = Path(tmp) / "sample.txt"
            lbl.write_text("0 0.5 0.5 0.4 0.2\n", encoding="utf-8")
            boxes = load_yolo_gt_boxes(lbl, img_w=100, img_h=200)
            self.assertEqual(len(boxes), 1)
            cls_id, xyxy = boxes[0]
            self.assertEqual(cls_id, 0)
            self.assertEqual(xyxy, [30.0, 80.0, 70.0, 120.0])

    def test_inference_csv_schema(self):
        csv_path = CONFIG.results_dir / "inference" / "predictions_test.csv"
        if not csv_path.exists():
            self.skipTest("predictions_test.csv not generated yet")
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            expected = ["image_name", "class", "confidence", "x_min", "y_min", "x_max", "y_max"]
            self.assertEqual(reader.fieldnames, expected)
            rows = list(reader)
            self.assertGreater(len(rows), 0)
            first = rows[0]
            self.assertGreaterEqual(float(first["confidence"]), 0.0)
            self.assertLessEqual(float(first["confidence"]), 1.0)


if __name__ == "__main__":
    unittest.main()
