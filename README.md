# Site Safety Object Detection (CV-1)

End-to-end, reproducible **YOLOv8** object detection pipeline for construction-site safety across 10 classes (`person`, `hardhat`, `no_hardhat`, `safety_vest`, `no_safety_vest`, `machinery`, `crane`, `excavator`, `truck`, `safety_cone`).

Includes dataset verification, 3 completed CPU training runs (baseline + single-variable controlled experiment + higher-capacity `yolov8s` run), full per-class test-split evaluation, written confusion matrix interpretation, visual error analysis of the 10 worst predictions (with annotation error count), diagnostic precision check, standalone OOP inference CSV pipeline, ONNX export & latency benchmark, Streamlit web demo, and unit tests.

---

## Quick Links

- **Final 14-Section Report:** [reports/final_results.md](reports/final_results.md)
- **Confusion Matrix Interpretation:** [reports/confusion_matrix_interpretation.md](reports/confusion_matrix_interpretation.md)
- **Controlled Experiment & Noise Judgement:** [reports/controlled_experiment_noise_judgement.md](reports/controlled_experiment_noise_judgement.md)
- **Full Command Cheat Sheet:** [RUN_GUIDE.md](RUN_GUIDE.md)
- **Repository:** https://github.com/aastha123-p/Aastha_CV1_TEST

---

## 1. Quick Start (Clean Clone)

### Environment Setup (CPU)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
> Tested on **Python 3.11.0**, `torch==2.5.1+cpu`, `torchvision==0.20.1+cpu`, `ultralytics==8.4.265` (Intel Core i5-9400F, 6 CPUs).  
> `requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cpu` so CPU PyTorch installs cleanly.

### Optional Dependencies (ONNX + Streamlit)
```powershell
pip install -r requirements-extras.txt
```
> Pins `onnx==1.24.0`, `onnxruntime==1.20.1` (stable on Windows Python 3.11), and `streamlit==1.69.0`.

### Reproduce the Pipeline
> **Note:** If cloning onto another machine, update `path:` in `Dataset/data.yaml` to match your local `Dataset/` directory.

```powershell
# 1. Split Dataset into train / val / test (70 / 20 / 10, seed=42)
.\venv\Scripts\python.exe src\split_dataset.py

# 2. Verify dataset stats & generate 20 GT visualization images
.\venv\Scripts\python.exe src\dataset_analysis.py

# 3. Train baseline (yolov8n.pt, 25 epochs, imgsz=640, CPU)
.\venv\Scripts\python.exe src\train_baseline.py

# 4. Train single-variable controlled experiment (imgsz: 640 -> 800)
.\venv\Scripts\python.exe src\train_experiment.py

# 5. Train higher-capacity model (yolov8s.pt, 50 epochs, imgsz=640, CPU)
.\venv\Scripts\python.exe src\train_yolov8s.py

# 6. Evaluate final model on the untouched test split
.\venv\Scripts\python.exe src\evaluate.py --weights models\baseline\best.pt --split test --imgsz 640 --name baseline_test_eval

# 7. Run standalone inference on unseen images -> CSV
.\venv\Scripts\python.exe src\inference.py --weights models\baseline\best.pt --source "new_test imgs\test_imgs" --out results\inference\predictions_new_test.csv --save-vis

# 8. Error analysis (confusion matrix counts + 10 worst annotated failure images)
.\venv\Scripts\python.exe src\error_analysis.py

# 9. Diagnostic P/R/F1 check (does NOT modify Dataset/)
.\venv\Scripts\python.exe src\clean_diagnostic.py

# 10. Export ONNX & benchmark PyTorch vs ONNX CPU latency
.\venv\Scripts\python.exe src\export_onnx.py

# 11. Run automated unit tests
.\venv\Scripts\python.exe -m unittest discover -s tests -v

# 12. Launch Streamlit web demo
.\venv\Scripts\streamlit.exe run src\app.py
```

---

## 2. Project Structure

```text
CV_Final/
├── Dataset/                            # Train/val/test images, labels & data.yaml
├── new_test imgs/                      # External unseen test images (test_imgs/: 42 images)
├── src/                                # Clean modular OOP Python package (run from root)
│   ├── __init__.py
│   ├── config.py                       # Centralized ProjectConfig dataclass
│   ├── logger.py                       # Timestamped structured logger
│   ├── utils.py                        # Shared IoU, YAML & YOLO label helpers
│   ├── split_dataset.py                # Reproducible 70/20/10 split (seed=42)
│   ├── dataset_analysis.py             # Dataset summary & 20 GT sample visualizations
│   ├── train_baseline.py               # Baseline yolov8n (25 ep, imgsz=640)
│   ├── train_experiment.py             # Controlled experiment (imgsz: 640 -> 800)
│   ├── train_yolov8s.py                # Higher-capacity yolov8s (50 ep, imgsz=640)
│   ├── evaluate.py                     # Test/val evaluation (overall + per-class)
│   ├── inference.py                    # Standalone CSV inference script
│   ├── error_analysis.py               # Confusion counts & 10 worst failure images
│   ├── clean_diagnostic.py             # Raw vs unlabeled-excluded diagnostic check
│   ├── export_onnx.py                  # ONNX export & PyTorch vs ONNX latency benchmark
│   └── app.py                          # Streamlit web demo UI
├── tests/
│   └── test_utils.py                   # Automated unit tests (6/6 passed)
├── models/
│   ├── baseline/                       # best.pt, last.pt, best.onnx (FINAL SELECTED)
│   ├── improved/                       # exp_imgsz800 (best.pt, last.pt)
│   └── yolov8s_50ep/                   # yolov8s 50-epoch (best.pt)
├── results/
│   ├── metrics/                        # Test metrics CSV/JSON & ONNX latency JSON
│   ├── confusion_matrix/               # confusion_matrix*.svg & counts JSON
│   ├── plots/                          # Training curves & results.csv
│   ├── error_analysis/                 # worst_10_report.json & clean_diagnostic.json
│   ├── annotated_failures/             # 10 worst annotated failure images
│   ├── gt_samples/                     # 20 ground-truth verification images
│   ├── inference/                      # predictions_test.csv, predictions_new_test.csv & vis/
│   └── dataset_summary.json
├── reports/
│   ├── final_results.md                # Full 14-section results report
│   ├── confusion_matrix_interpretation.md
│   └── controlled_experiment_noise_judgement.md
├── runs/detect/                        # Raw Ultralytics configs & logs
├── requirements.txt                    # Core CPU dependencies
├── requirements-extras.txt             # Optional ONNX & Streamlit dependencies
├── RUN_GUIDE.md                        # Step-by-step command cheat sheet
├── .gitignore
└── README.md
```

---

## 3. Dataset Summary

Verified with [src/dataset_analysis.py](src/dataset_analysis.py) → [results/dataset_summary.json](results/dataset_summary.json) (split via `SEED=42`, 70/20/10, zero leakage).

| Split | Usable Images | Instances | Avg Size (W × H) | Empty Labels | Missing Labels | Invalid Boxes | Unreadable |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 527 | 2,395 | 649.4 × 655.6 | 15 | 0 | 0 | 0 |
| `val` | 154 | 752 | 636.8 × 625.3 | 3 | 0 | 0 | 0 |
| `test` | 77 | 311 | 637.0 × 653.0 | 4 | 0 | 0 | 0 |

*(2 unmatched images and 5 unmatched labels were left untouched in the dataset root; 20 ground-truth samples are saved in `results/gt_samples/`.)*

---

## 4. Model Comparison (All 3 Completed CPU Runs)

All models were trained with `seed=42`, `batch=8`, `device=cpu`, `optimizer=auto` (`AdamW`, `lr=0.000714`), `pretrained=True`, and evaluated on the **exact same test split (`77 images / 311 instances`)**.

| Model | Val mAP@50 | Test Precision | Test Recall | Test mAP@50 | Test mAP@50-95 | CPU Latency | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline `yolov8n` (`640`, 25 ep)** ✅ | `0.618` | `0.5108` | **`0.5352`** | **`0.5231`** | `0.2454` | **`53.8 ms`** | `1.138 h` |
| **Exp `yolov8n` (`800`, 25 ep)** | `0.588` | `0.5446` | `0.4547` | `0.4495` | `0.2276` | `86.9 ms` | `1.811 h` |
| **Exp `yolov8s` (`640`, 50 ep)** | **`0.622`** | **`0.6533`** | `0.4250` | `0.4663` | **`0.2480`** | `132.0 ms` | `5.315 h` |

### Selection & Noise Judgement
- **Final Selected Model:** **Baseline (`models/baseline/best.pt`, `yolov8n`, `imgsz=640`)** — best overall test `mAP@50` (`0.5231`), best recall (`0.5352`), and fastest CPU inference (`53.8 ms` PyTorch / `180.87 ms` ONNX under concurrent load).
- **Controlled Experiment (`imgsz: 640 → 800`, single variable changed):** Classified as a **real regression** (`-0.0736` mAP@50, `-0.0805` Recall), with magnitude partially amplified by small-sample noise on `no_hardhat` (`1` test image / `3` instances, `-0.4167` swing). Full reasoning: [reports/controlled_experiment_noise_judgement.md](reports/controlled_experiment_noise_judgement.md).
- **`yolov8s` (`640`, 50 ep):** Boosted Test Precision by **`+14.25%`** (`0.5108 → 0.6533`) and slightly edged `mAP@50-95` (`0.2480` vs `0.2454`) and Val `mAP@50` (`0.622` vs `0.618`), but overfitted slightly on the small 527-image train split, dropping Recall (`0.4250`).

---

## 5. Per-Class Test Split Metrics (Final Baseline Model)

From [results/metrics/test_metrics.csv](results/metrics/test_metrics.csv) (`77 images / 311 instances`):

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

---

## 6. Confusion Matrix & Error Analysis Highlights

- **Full 11 × 11 Confusion Matrix & Written Interpretation:** [reports/confusion_matrix_interpretation.md](reports/confusion_matrix_interpretation.md)
  - Out of **311** test GT instances: **160 TP**, **142 FN (missed)**, and only **9 class-to-class confusions (2.9%)** (`truck → crane`: 2, `machinery` overlap: 3, `excavator → machinery`: 1, nested `person ↔ vest`: 2, `no_safety_vest → safety_vest`: 1).
- **10 Worst Predictions (Visuals + Root Causes):** `results/annotated_failures/` & [results/error_analysis/worst_10_report.json](results/error_analysis/worst_10_report.json)
  - **3 / 10 clearly wrong/missing-annotation images** (`site_image_154.jpg`, `site_image_094.jpg`, `site_image_283.jpg`) — **47 "false positives"** that are actually real unlabeled workers/PPE.
  - **3 additional partial/questionable GT images** (`site_image_190.jpg`, `0005666_...jpg`, `site_image_295.jpg`).
- **Diagnostic Check (Zero GT Modification):** [results/error_analysis/clean_diagnostic.json](results/error_analysis/clean_diagnostic.json) (`conf=0.25`, `IoU=0.50`)

| Subset | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Raw Test Split (77 images)** | 161 | 107 | 150 | `0.6007` | `0.5177` | `0.5561` |
| **Excl. 3 Unlabeled Images (74 images)** | 158 | **59** | 149 | **`0.7281`** | `0.5147` | **`0.6031`** |

---

## 7. Inference CSV Outputs

Standalone OOP script [src/inference.py](src/inference.py) exports exact required schema: `image_name, class, confidence, x_min, y_min, x_max, y_max`.

- **Split test set (`Dataset/images/test`):** `77` images (`0` unreadable, `11` empty), **`268` detections** → [results/inference/predictions_test.csv](results/inference/predictions_test.csv)
- **External unseen images (`new_test imgs/test_imgs/`):** `42` images (`0` unreadable, `0` empty), **`296` detections** → [results/inference/predictions_new_test.csv](results/inference/predictions_new_test.csv)
- **Visualizations:** `results/inference/visualizations/`

---

## 8. Stretch Goals (Completed)

### ONNX Export & CPU Latency Benchmark
[src/export_onnx.py](src/export_onnx.py) → [results/metrics/onnx_latency_benchmark.json](results/metrics/onnx_latency_benchmark.json) (`onnxruntime==1.20.1`, `CPUExecutionProvider`, 20 images, 3 warmup, `imgsz=640`):

| Runtime | Model File | Size | Avg Latency | Median Latency | FPS |
|---|---|---:|---:|---:|---:|
| **PyTorch** | [models/baseline/best.pt](models/baseline/best.pt) | `6.19 MB` | `480.79 ms` | `298.95 ms` | `2.08` |
| **ONNX Runtime** | [models/baseline/best.onnx](models/baseline/best.onnx) | `12.19 MB` | **`180.87 ms`** | **`171.65 ms`** | **`5.53`** |

- **Speedup:** **`2.66×` faster** mean CPU latency (`1.74×` median). *(Measured while `yolov8s` training shared CPU cores; idle CPU latencies will be lower.)*

### Streamlit Web App
Interactive UI ([src/app.py](src/app.py)) with image upload, model selector (`.pt`/`.onnx`), confidence & `imgsz` controls, side-by-side detections, table view, and **Download CSV**:
```powershell
.\venv\Scripts\streamlit.exe run src\app.py
```

---

## 9. Honest Limitations — Where NOT to Trust This Model

1. **Distant / small heavy equipment** (`truck`, `excavator`, `crane`) in wide quarry/pit shots — recall drops to `21–53%`.
2. **Dark, muddy, crowded scenes or heavy scaffolding occlusion** (`site_image_321.jpg`, `site_image_190.jpg`).
3. **`no_hardhat` compliance alerts** — only **1 test image (3 instances)** (`mAP@50-95: 0.0923`); statistically unreliable.
4. **Generic `machinery` class** — overlaps visually with `truck`, `excavator`, and `crane` (recall `0.278` baseline, `0.067` `yolov8s`).
5. **Non-photographic domain shift** — charts/diagrams/clipart (`site_image_290.jpg`).
6. **Raw evaluation scores understate PPE precision** due to unlabeled workers/PPE in the provided test annotations.

---

## 10. Verification & Tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```
- **Unit tests:** `6 / 6 OK` (IoU math, `data.yaml` parsing, YOLO label conversion, inference CSV schema).

*AI Assistance Disclosure: Code structure, evaluation tables, error analysis documentation, and README drafting were assisted by an AI coding assistant and verified against actual executed training/evaluation outputs.*
