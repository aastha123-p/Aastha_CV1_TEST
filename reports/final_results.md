# Final Results Report — CV-1 Site Safety Object Detection

## 1. Problem Statement
Build a reproducible object detection pipeline for a construction-site safety dataset covering 10 classes (`person`, `hardhat`, `no_hardhat`, `safety_vest`, `no_safety_vest`, `machinery`, `crane`, `excavator`, `truck`, `safety_cone`). Provide honest per-class test-split metrics, a confusion matrix interpretation, a root-cause error analysis of the 10 worst predictions (including spotting annotation errors), one controlled single-variable improvement experiment, and a standalone inference CSV script.

---

## 2. Dataset Overview
Verified with [dataset_analysis.py](../dataset_analysis.py) → [dataset_summary.json](../results/dataset_summary.json) and 20 ground-truth visualizations in `results/gt_samples/`.

| Split | Images | Instances | Avg Size (W × H) | Empty Labels | Missing Labels | Invalid Boxes | Unreadable |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 527 | 2,395 | 649.4 × 655.6 | 15 | 0 | 0 | 0 |
| `val` | 154 | 752 | 636.8 × 625.3 | 3 | 0 | 0 | 0 |
| `test` | 77 | 311 | 637.0 × 653.0 | 4 | 0 | 0 | 0 |

### Class Distribution (Instances / %)
| Class | Train | Val | Test |
|---|---:|---:|---:|
| `person` | 591 (24.68%) | 181 (24.07%) | 73 (23.47%) |
| `hardhat` | 374 (15.62%) | 116 (15.43%) | 46 (14.79%) |
| `no_hardhat` | 179 (7.47%) | 44 (5.85%) | 3 (0.96%) |
| `safety_vest` | 286 (11.94%) | 96 (12.77%) | 27 (8.68%) |
| `no_safety_vest` | 210 (8.77%) | 53 (7.05%) | 11 (3.54%) |
| `machinery` | 79 (3.30%) | 25 (3.32%) | 15 (4.82%) |
| `crane` | 285 (11.90%) | 72 (9.57%) | 43 (13.83%) |
| `excavator` | 227 (9.48%) | 72 (9.57%) | 34 (10.93%) |
| `truck` | 107 (4.47%) | 48 (6.38%) | 38 (12.22%) |
| `safety_cone` | 57 (2.38%) | 45 (5.98%) | 21 (6.75%) |

> Note: Ultralytics reported 27 duplicate labels removed on one training image (`000528_jpg...jpg`). The dataset splits were created with `SEED=42` (70/20/10) with zero train/val/test leakage.

---

## 3. Model Architecture
- **Model:** `yolov8n.pt` (YOLOv8 nano, pretrained on COCO, transfer learning)
- **Fused summary:** 73 layers, 3,134,894 parameters, 8.6 GFLOPs
- **Why suitable:** Lightweight enough to generalize on a small ~527-image training set without severe overfitting and practical to train on CPU (`Intel Core i5-9400F`, 6 cores).

---

## 4. Training Configuration (Baseline)
Recorded in [runs/detect/baseline/hyperparameters.json](../runs/detect/baseline/hyperparameters.json):
- **Environment:** Python 3.11.0, `torch 2.5.1+cpu`, `torchvision 0.20.1+cpu`, `ultralytics 8.4.265`, CPU
- **Epochs:** `25` (completed in `1.138 hours`)
- **Image size:** `640`
- **Batch size:** `8`
- **Optimizer:** `AdamW(lr=0.000714, momentum=0.9)` (`optimizer=auto` ignored `lr0=0.01`)
- **Patience:** `10`
- **Random seed:** `42`
- **Pretrained weights:** `True` (`yolov8n.pt`)
- **Augmentations (Ultralytics defaults):** `mosaic=1.0`, `close_mosaic=10`, `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `erasing=0.4`
- **Weights saved:** `runs/detect/baseline/weights/best.pt` (6.5 MB), `last.pt` (6.5 MB)

---

## 5. Baseline Evaluation Metrics (Overall)
- **Validation Split (`best.pt`, 154 images / 752 instances):**
  - Precision: `0.692` | Recall: `0.600` | mAP@50: `0.618` | mAP@50-95: `0.327`
- **Test Split (`best.pt`, 77 images / 311 instances):**
  - Precision: `0.5108` | Recall: `0.5352` | **mAP@50: `0.5231`** | **mAP@50-95: `0.2454`**

---

## 6. Per-Class Evaluation (Test Split)
From [runs/detect/baseline_test_eval/test_metrics.csv](../runs/detect/baseline_test_eval/test_metrics.csv):

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|---:|
| **OVERALL** | 77 | 311 | **0.5108** | **0.5352** | **0.5231** | **0.2454** |
| `person` | 20 | 73 | 0.5729 | 0.5880 | 0.5479 | 0.3186 |
| `hardhat` | 17 | 46 | 0.5857 | 0.7992 | **0.7350** | **0.3561** |
| `no_hardhat` | 1 | 3 | 0.3758 | 0.3333 | 0.5395 | **0.0923** |
| `safety_vest` | 13 | 27 | 0.3945 | 0.7241 | 0.5295 | 0.2460 |
| `no_safety_vest` | 5 | 11 | 0.4988 | 0.7273 | 0.6266 | 0.2912 |
| `machinery` | 10 | 15 | 0.3420 | 0.2780 | **0.2597** | **0.1251** |
| `crane` | 29 | 43 | 0.5525 | 0.4596 | 0.5274 | 0.2871 |
| `excavator` | 25 | 34 | 0.5765 | 0.5294 | 0.5125 | 0.3029 |
| `truck` | 21 | 38 | 0.3282 | 0.2105 | **0.2432** | **0.1180** |
| `safety_cone` | 4 | 21 | 0.8805 | 0.7021 | **0.7096** | 0.3169 |

- **Strongest classes:** `hardhat` (`mAP50: 0.7350`), `safety_cone` (`0.7096`), `no_safety_vest` (`0.6266`).
- **Weakest classes:** `truck` (`mAP50: 0.2432`, `R: 0.2105`), `machinery` (`0.2597`, `R: 0.2780`), and `no_hardhat` (`mAP50-95: 0.0923`, only 1 test image / 3 instances).

---

## 7. Confusion Matrix Interpretation
From [confusion_matrix_counts.json](../runs/detect/baseline_test_eval/confusion_matrix_counts.json) (`conf=0.25`, `IoU=0.50`) and SVG plots in `runs/detect/baseline_test_eval/`:

- **Class-to-class confusions are rare (9 total out of 311 GT instances):**
  - `truck -> crane` (2), `machinery -> truck/excavator/crane` (1 each), `excavator -> machinery` (1), `person -> safety_vest/no_safety_vest` (1 each), `no_safety_vest -> safety_vest` (1).
- **Highest false negatives (missed objects → background):**
  - `truck`: 27/38 (**71.1%**), `no_hardhat`: 2/3 (**66.7%**), `machinery`: 9/15 (**60.0%**), `crane`: 23/43 (**53.5%**), `excavator`: 18/34 (**52.9%**).
- **Highest false positives (background → prediction):**
  - `person`: 24 FP, `safety_vest`: 20 FP, `hardhat`: 18 FP — largely inflated by **unlabeled workers and PPE** in the test set.

---

## 8 & 9. Analysis of 10 Worst Predictions & Annotation Error Count
Detailed data: [worst_10_report.json](../runs/detect/baseline_test_eval/worst_10_report.json). Annotated images (**Green = GT, Red = Pred**): `runs/detect/baseline_test_eval/worst_10/`.

| # | Image | FN | FP | Conf | GT | Root Cause | Notes |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `site_image_321.jpg` | 23 | 2 | 1 | 36 | Occlusion / Crowd / Small objects | Dark muddy crowded scene; many small distant workers missed |
| 2 | `site_image_154.jpg` | 0 | 19 | 0 | 0 | **Wrong label (missing GT)** | 7+ workers wearing hardhats & vests completely unlabeled |
| 3 | `site_image_094.jpg` | 0 | 18 | 0 | 0 | **Wrong label (missing GT)** | 6+ concrete workers with hardhats & vests completely unlabeled |
| 4 | `0000586_jpg.rf...jpg` | 7 | 5 | 0 | 9 | Missed small object | Wide quarry scene with tiny distant trucks/excavators missed |
| 5 | `site_image_283.jpg` | 0 | 10 | 1 | 4 | **Wrong label (partial GT)** | Excavators labeled, but 4+ workers in vests & white pickup unlabeled |
| 6 | `site_image_190.jpg` | 6 | 3 | 0 | 11 | Occlusion (+ partial GT) | Workers behind scaffolding missed; visible hardhats/vests unlabeled |
| 7 | `site_image_316.jpg` | 4 | 3 | 1 | 8 | Occlusion | 3 crowded workers; overlapping/offset boxes reduce IoU |
| 8 | `0005666_jpg.rf...jpg` | 7 | 0 | 0 | 7 | Missed small object (+ bad GT) | 0 detections on tiny distant pit vehicles; giant `truck` box over concrete boom |
| 9 | `site_image_290.jpg` | 6 | 1 | 0 | 8 | Domain shift (clipart chart) | Vocabulary infographic chart; roller + forklift merged as `machinery` |
| 10 | `site_image_295.jpg` | 4 | 1 | 1 | 6 | Class confusion (+ questionable GT) | Two cranes merged; excavator bottom predicted as `truck`; pickup labeled `machinery` |

- **Clearly wrong/missing annotations:** **3 / 10** (`site_image_154.jpg`, `site_image_094.jpg`, `site_image_283.jpg`) — accounting for **47 "false positives"** in the worst-10 summary that are actually real unlabeled workers/PPE.
- **Partial/questionable annotations:** **3 additional images** (#6, #8, #10).

### Diagnostic Impact (Zero Ground-Truth Modification)
Evaluated with [src/clean_diagnostic.py](../src/clean_diagnostic.py) → [clean_diagnostic.json](../results/error_analysis/clean_diagnostic.json) (`conf=0.25`, `IoU=0.50`):

| Subset | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Raw Test Split (77 images)** | 161 | 107 | 150 | `0.6007` | `0.5177` | `0.5561` |
| **Excl. 3 Unlabeled Images (74 images)** | 158 | **59** | 149 | **`0.7281`** | `0.5147` | **`0.6031`** |

Those 3 images alone account for **48 of 107 total false positives (44.9%)**, pushing effective Precision up by **`+12.7%`** and F1 by **`+4.7%`**. *(Official reported metrics above remain on the untouched 77-image test split.)*

---

## 10 & 11. Controlled Improvement Experiment (Before vs After)
- **Script:** [train_experiment.py](../train_experiment.py)
- **Config:** [runs/detect/exp_imgsz800/hyperparameters.json](../runs/detect/exp_imgsz800/hyperparameters.json)
- **Single variable changed:** `imgsz` **`640` → `800`**
- **Unchanged variables:** `yolov8n.pt`, `epochs=25`, `batch=8`, `device=cpu`, `seed=42`, `patience=10`, `optimizer=auto`, `Dataset/data.yaml`
- **Motivation:** Missed small/distant objects caused the highest baseline error rates (`truck` 71.1%, `machinery` 60.0%, `crane` 53.5%, `excavator` 52.9%). Increasing resolution preserves finer spatial detail.

| Metric (Test Split) | Baseline (`imgsz=640`) | Experiment (`imgsz=800`) | Difference |
|---|---:|---:|---:|
| **mAP@50** | `0.5231` | `0.4495` | **`-0.0736`** |
| **mAP@50-95** | `0.2454` | `0.2276` | **`-0.0178`** |
| **Precision** | `0.5108` | `0.5446` | **`+0.0338`** |
| **Recall** | `0.5352` | `0.4547` | **`-0.0805`** |

- **Inference speed (CPU):** `53.8 ms/image` (`640`) vs `86.9 ms/image` (`800`).
- **Training time (CPU, 25 epochs):** `1.138 hours` (`640`) vs `1.811 hours` (`800`).
- **Noise & Performance Judgement:** This change is **not an improvement**. While Precision rose modestly (`+0.0338`), Recall fell (`-0.0805`), pulling mAP@50 down by `-0.0736` and mAP@50-95 down by `-0.0178`. Note that a large share of the overall mAP@50 drop is amplified by the tiny **`no_hardhat`** test subset (only **1 image / 3 instances**), which swung from `0.5395` to `0.1228` (`-0.4167`). Across the other 9 classes, `imgsz=800` still averaged lower (`0.4858` vs `0.5213`, `-0.0355`). Because the dataset's average native image size is ~`649 × 655`, upscaling to `800` adds compute cost without meaningful new detail for this small dataset and fixed 25-epoch CPU schedule.
- **Final Selected Model:** **Baseline (`models/baseline/best.pt`, `imgsz=640`)** is retained as the final model.

---

## 12. Annotated Failure Examples
All 10 annotated visualizations are stored in `runs/detect/baseline_test_eval/worst_10/` (`01_site_image_321_err.jpg` through `10_site_image_295_err.jpg`).

---

## 13. Limitations — Where NOT to Trust This Model
1. **Small/distant heavy vehicles** (`truck`, `excavator`, `crane`) in wide-angle quarry/pit shots.
2. **Dark, muddy, crowded scenes and heavy scaffolding occlusion**.
3. **`no_hardhat` compliance alerts** (only 1 test image / 3 instances; `mAP50-95: 0.0923`).
4. **Generic `machinery` class** (overlaps visually with specific equipment classes).
5. **Non-photographic inputs** (diagrams, infographics, charts).
6. **Raw evaluation scores understate PPE performance** due to unlabeled workers/PPE in the provided test annotations.

---

## 14. Optional Stretch: ONNX Export & Latency Benchmark
Exported and benchmarked with [src/export_onnx.py](../src/export_onnx.py) → [onnx_latency_benchmark.json](../results/metrics/onnx_latency_benchmark.json) (`onnxruntime==1.20.1`, `CPUExecutionProvider`, 20 test images, 3 warmup runs, `imgsz=640`):

| Runtime | Model File | Size (MB) | Avg Latency (ms) | Median Latency (ms) | FPS |
|---|---|---:|---:|---:|---:|
| **PyTorch** | `models/baseline/best.pt` | `6.19` | `480.79` | `298.95` | `2.08` |
| **ONNX Runtime** | `models/baseline/best.onnx` | `12.19` | **`180.87`** | **`171.65`** | **`5.53`** |

- **Speedup:** ONNX Runtime is **`2.66×` faster** (mean latency) on CPU. *(Measured while `exp_yolov8s_50ep` was sharing CPU cores, so absolute ms will be lower when CPU is idle.)*

---

## 15. Conclusion
The baseline YOLOv8n pipeline runs end-to-end on CPU with verified dataset stats, per-class test-split metrics (`mAP@50: 0.5231`, `mAP@50-95: 0.2454`), confusion matrix analysis, visual error analysis identifying 3 clearly mislabeled images (47 false-positive artifacts), a standalone OOP inference script generating CSV output (`results/inference/predictions_test.csv`), and a completed single-variable controlled experiment (`imgsz: 640 → 800`). Because `imgsz=800` reduced test mAP@50 (`0.5231 → 0.4495`) and Recall (`0.5352 → 0.4547`) while increasing latency, the baseline model (`models/baseline/best.pt`) is retained as the final selected model.
