# Site Safety Object Detection (CV-1 Baseline)

YOLOv8n object detector fine-tuned on CPU for 10 site-safety classes (`person`, `hardhat`, `no_hardhat`, `safety_vest`, `no_safety_vest`, `machinery`, `crane`, `excavator`, `truck`, `safety_cone`), with full test-split evaluation, confusion matrix interpretation, error analysis of the 10 worst predictions, and an inference CSV pipeline.

---

## 1. Quick Start (Clean Clone)

### Environment Setup (CPU)
```bash
python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```
> Tested with Python 3.11, `torch==2.5.1+cpu`, `torchvision==0.20.1+cpu`, `ultralytics==8.4.265` on Intel Core i5-9400F (6 CPUs).  
> (`requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cpu` so CPU PyTorch installs cleanly.)

### Reproducing the Pipeline
```bash
# 1. Split Dataset/images & Dataset/labels into train/val/test (70/20/10, seed=42)
.\venv\Scripts\python.exe src\split_dataset.py

# 2. Verify dataset stats & save 20 ground-truth visualization samples
.\venv\Scripts\python.exe src\dataset_analysis.py

# 3. Train baseline model on CPU (records hyperparameters.json)
.\venv\Scripts\python.exe src\train_baseline.py

# 4. Evaluate on the test split (overall + per-class metrics + confusion matrix)
.\venv\Scripts\python.exe src\evaluate.py --weights models\baseline\best.pt --split test --name baseline_test_eval

# 5. Run inference on unseen images and export CSV
.\venv\Scripts\python.exe src\inference.py --weights models\baseline\best.pt --source "new_test imgs\test_imgs" --out results\inference\predictions_new_test.csv --save-vis

# 6. Generate confusion matrix counts & annotated 10 worst failure cases
.\venv\Scripts\python.exe src\error_analysis.py

# 7. Run single-variable controlled experiment (imgsz: 640 -> 800)
.\venv\Scripts\python.exe src\train_experiment.py
```

### Project Structure
```text
CV_Final/
├── Dataset/                    # Train/val/test images, labels, and data.yaml
├── new_test imgs/              # External unseen test images (test_imgs/: 42 images)
├── src/                        # Clean modular OOP Python package (run from root)
│   ├── __init__.py
│   ├── config.py               # Centralized ProjectConfig dataclass
│   ├── logger.py               # Timestamped structured logger
│   ├── utils.py                # Shared IoU, YAML & YOLO box helpers
│   ├── split_dataset.py
│   ├── dataset_analysis.py
│   ├── train_baseline.py
│   ├── train_experiment.py
│   ├── train_yolov8s.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── error_analysis.py
│   ├── clean_diagnostic.py
│   ├── export_onnx.py
│   └── app.py                  # Streamlit web UI
├── tests/
│   └── test_utils.py           # Automated unit tests (6/6 passed)
├── models/
│   ├── baseline/               # best.pt, last.pt, best.onnx
│   └── improved/               # exp_imgsz800 weights (best.pt, last.pt)
├── results/
│   ├── metrics/                # test_metrics.csv, exp_imgsz800, onnx_latency_benchmark.json
│   ├── confusion_matrix/       # confusion_matrix*.svg, confusion_matrix_counts.json
│   ├── plots/                  # Training curves & results.csv
│   ├── error_analysis/         # worst_10_report.json, clean_diagnostic.json
│   ├── annotated_failures/     # 10 worst annotated failure images
│   ├── gt_samples/             # 20 ground-truth verification images
│   ├── inference/              # predictions_test.csv & visualizations/
│   └── dataset_summary.json
├── reports/
│   └── final_results.md        # Complete 14-section report
├── runs/detect/                # Raw Ultralytics experiment logs & checkpoints
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 2. Dataset Split

[split_dataset.py](split_dataset.py) shuffled the 801 matched image-label pairs with `SEED = 42` (70% / 20% / 10%):
- **`train`:** 560 image-label pairs (Ultralytics scanned **527** unique usable images)
- **`val`:** 160 image-label pairs (Ultralytics scanned **154** unique usable images)
- **`test`:** 81 image-label pairs (Ultralytics / `inference.py` scanned **77** unique usable images)
- **Unmatched (left untouched in root):** 2 images without labels, 5 labels without images.

`Dataset/data.yaml` points to `C:/Users/IT USER/Desktop/CV_Final/Dataset`.

---

## 3. Baseline Training Hyperparameters

Recorded in [runs/detect/baseline/hyperparameters.json](runs/detect/baseline/hyperparameters.json) (and Ultralytics `args.yaml`):
- **Model:** `yolov8n.pt` (pretrained)
- **Epochs:** `25` (completed in `1.138 hours` on CPU)
- **Image size (`imgsz`):** `640`
- **Batch size:** `8`
- **Device:** `cpu`
- **Seed:** `42`
- **Patience:** `10`
- **Optimizer:** `AdamW(lr=0.000714, momentum=0.9)` (`optimizer=auto` ignored `lr0=0.01`)
- **Saved weights:** `runs/detect/baseline/weights/best.pt` (6.5 MB), `last.pt` (6.5 MB)

---

## 4. Results

### Validation Split (best checkpoint, 154 images / 752 instances)
- **Precision:** `0.692` | **Recall:** `0.600` | **mAP50:** `0.618` | **mAP50-95:** `0.327`

### Test Split (77 images / 311 instances)
Generated by [evaluate.py](evaluate.py) → [test_metrics.json](runs/detect/baseline_test_eval/test_metrics.json) & [test_metrics.csv](runs/detect/baseline_test_eval/test_metrics.csv).

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| **OVERALL** | 77 | 311 | **0.5108** | **0.5352** | **0.5231** | **0.2454** |
| `person` | 20 | 73 | 0.5729 | 0.5880 | 0.5479 | 0.3186 |
| `hardhat` | 17 | 46 | 0.5857 | 0.7992 | 0.7350 | 0.3561 |
| `no_hardhat` | 1 | 3 | 0.3758 | 0.3333 | 0.5395 | **0.0923** |
| `safety_vest` | 13 | 27 | 0.3945 | 0.7241 | 0.5295 | 0.2460 |
| `no_safety_vest` | 5 | 11 | 0.4988 | 0.7273 | 0.6266 | 0.2912 |
| `machinery` | 10 | 15 | 0.3420 | 0.2780 | **0.2597** | **0.1251** |
| `crane` | 29 | 43 | 0.5525 | 0.4596 | 0.5274 | 0.2871 |
| `excavator` | 25 | 34 | 0.5765 | 0.5294 | 0.5125 | 0.3029 |
| `truck` | 21 | 38 | 0.3282 | 0.2105 | **0.2432** | **0.1180** |
| `safety_cone` | 4 | 21 | 0.8805 | 0.7021 | 0.7096 | 0.3169 |

---

## 5. Confusion Matrix Interpretation

From [runs/detect/baseline_test_eval/confusion_matrix_counts.json](runs/detect/baseline_test_eval/confusion_matrix_counts.json) (`conf=0.25`, `IoU=0.50`) and SVG plots in `runs/detect/baseline_test_eval/`:

- **Most errors are Missed Objects (FN) and Background FPs — not class-to-class confusions.** Only 9 class-to-class confusions occurred across all 311 test instances:
  - `truck -> crane`: 2 (tall vehicle/boom shapes in cluttered wide views)
  - `machinery -> truck / excavator / crane`: 1 each (generic `machinery` class overlaps visually with all heavy equipment)
  - `excavator -> machinery`: 1 (same generic/specific overlap)
  - `person -> safety_vest / no_safety_vest`: 1 each (overlapping nested boxes around workers)
  - `no_safety_vest -> safety_vest`: 1 (similar torso crop / low-light contrast)
- **Highest Missed Rates (True → Background):**
  - `truck`: 27/38 missed (**71.1%**) — small/distant dump trucks in quarry/pit photos
  - `no_hardhat`: 2/3 missed (**66.7%**) — tiny sample size (only 1 test image)
  - `machinery`: 9/15 missed (**60.0%**) — broad catch-all class (rollers, forklifts, loaders, tractors)
  - `crane`: 23/43 missed (**53.5%**) — thin lattice structures, often merged into one box
  - `excavator`: 18/34 missed (**52.9%**) — distant or occluded machines
- **Highest "Background" False Positives (Background → Pred):**
  - `person`: 24 FP, `safety_vest`: 20 FP, `hardhat`: 18 FP — heavily inflated by **missing ground-truth annotations** (see Error Analysis #2, #3, #5 below).

---

## 6. Error Analysis — 10 Worst Predictions

Annotated images (**Green = Ground Truth**, **Red = Prediction**) are saved in `runs/detect/baseline_test_eval/worst_10/` and structured data in [worst_10_report.json](runs/detect/baseline_test_eval/worst_10_report.json).

| # | Image | FN | FP | Conf | GT | Primary Root Cause | Visual Notes |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `site_image_321.jpg` | 23 | 2 | 1 | 36 | Occlusion / Crowd / Small objects | Dark muddy crowded scene; many small distant workers missed |
| 2 | `site_image_154.jpg` | 0 | 19 | 0 | 0 | **Wrong/missing annotation** | 7+ workers with hardhats & vests completely unlabeled; model's 19 boxes are mostly correct |
| 3 | `site_image_094.jpg` | 0 | 18 | 0 | 0 | **Wrong/missing annotation** | 6+ concrete workers with hardhats & vests completely unlabeled; model's 18 boxes are mostly correct |
| 4 | `0000586_jpg.rf...jpg` | 7 | 5 | 0 | 9 | Missed small objects / Duplicate box | Distant quarry view with tiny trucks/excavators missed; overlapping crane predictions |
| 5 | `site_image_283.jpg` | 0 | 10 | 1 | 4 | **Partial/missing annotation** | Excavators labeled, but 4+ workers in vests & white pickup truck completely unlabeled |
| 6 | `site_image_190.jpg` | 6 | 3 | 0 | 11 | Occlusion + partial annotation | Workers behind scaffolding missed; visible hardhats/vests unlabeled in GT |
| 7 | `site_image_316.jpg` | 4 | 3 | 1 | 8 | Occlusion / Tight crowd | 3 workers crowded together; offset/overlapping boxes cause IoU misses |
| 8 | `0005666_jpg.rf...jpg` | 7 | 0 | 0 | 7 | Missed small objects (+ bad GT box) | 0 predictions on distant tiny pit vehicles; one giant `GT:truck` box covers an entire pump boom |
| 9 | `site_image_290.jpg` | 6 | 1 | 0 | 8 | Domain shift (clipart chart) | "Heavy Construction Vehicles Vocabulary" infographic; roller+forklift merged into 1 `machinery` box |
| 10 | `site_image_295.jpg` | 4 | 1 | 1 | 6 | Class confusion + merged box (+ questionable GT) | Two cranes merged into 1 box; excavator bottom predicted as `truck`; black pickup labeled `machinery` |

### Annotation Error Count
- **3 of the 10 worst images** (`site_image_154.jpg`, `site_image_094.jpg`, `site_image_283.jpg`) are **clearly missing ground-truth labels**, accounting for **47 "false positives"** that are actually real unlabeled workers/PPE.
- An additional **3 images** (#6, #8, #10) contain **partial or questionable GT labels** (unlabeled vests/hardhats, a concrete pump boom boxed as `truck`, and a pickup truck labeled `machinery`).

---

## 7. Inference CSV Output

Standalone OOP inference script: [src/inference.py](src/inference.py) (`image_name, class, confidence, x_min, y_min, x_max, y_max`).

- **Test split dry run (`Dataset/images/test`):** 77 images (11 with 0 detections), **268 detections** → [results/inference/predictions_test.csv](results/inference/predictions_test.csv)
- **External unseen images (`new_test imgs/test_imgs/`):** 42 images (0 unreadable, 0 empty), **296 detections** → [results/inference/predictions_new_test.csv](results/inference/predictions_new_test.csv)
- **Visualizations:** `results/inference/visualizations/`

---

## 8. Honest Limitations — Where NOT to Trust This Model

1. **Distant / small objects** (`truck`, `excavator`, `crane` in wide quarry/pit shots) — recall drops below 25–46%.
2. **Dark, muddy, crowded scenes or heavy scaffolding occlusion** — misses most small/partially hidden workers.
3. **`no_hardhat` compliance decisions** — only **1 image (3 instances)** in the test split (`mAP50-95: 0.0923`); statistically unreliable for safety alerts.
4. **Generic `machinery` class** — overlaps visually with `truck`, `excavator`, and `crane`, leading to inconsistent labels and low recall (`0.278`).
5. **Non-photo domain shift** — charts, infographics, or synthetic diagrams (`site_image_290.jpg`).
6. **Raw metrics understate PPE performance** due to unlabeled workers/PPE in the test set (`site_image_154.jpg`, `site_image_094.jpg`, `site_image_283.jpg` — excluding them diagnostically raises Precision from `0.6007` to **`0.7281`** and F1 from `0.5561` to **`0.6031`**; see [results/error_analysis/clean_diagnostic.json](results/error_analysis/clean_diagnostic.json)).

---

## 9. Current Project Status

### Completed & Verified (All Runs)
- **Dataset split & verification:** [src/split_dataset.py](src/split_dataset.py), [src/dataset_analysis.py](src/dataset_analysis.py) (`results/dataset_summary.json` + 20 GT visualizations in `results/gt_samples/`).
- **Per-class test evaluation & confusion matrix:** `results/metrics/test_metrics.csv`, [reports/confusion_matrix_interpretation.md](reports/confusion_matrix_interpretation.md).
- **Error analysis (10 worst predictions) & diagnostic check:** `results/error_analysis/worst_10_report.json`, `results/annotated_failures/` (3 clearly wrong/missing GT images = 47 fake FPs, plus 3 partial/questionable GT images), and `results/error_analysis/clean_diagnostic.json`.
- **Controlled experiment & noise judgement:** [reports/controlled_experiment_noise_judgement.md](reports/controlled_experiment_noise_judgement.md).
- **All 3 trained models compared on the same test split (77 images / 311 instances):**

| Model | Val mAP@50 | Test P | Test R | Test mAP@50 | Test mAP@50-95 | CPU Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline `yolov8n` (`640`, 25 ep)** ✅ | `0.618` | `0.5108` | **`0.5352`** | **`0.5231`** | `0.2454` | **`53.8 ms`** |
| **Exp `yolov8n` (`800`, 25 ep)** | `0.588` | `0.5446` | `0.4547` | `0.4495` | `0.2276` | `86.9 ms` |
| **Exp `yolov8s` (`640`, 50 ep)** | **`0.622`** | **`0.6533`** | `0.4250` | `0.4663` | **`0.2480`** | `132.0 ms` |

> **Selection:** **Baseline (`models/baseline/best.pt`, `yolov8n`, `640`)** is retained as the final selected model for best test `mAP@50` (`0.5231`), best recall (`0.5352`), and fastest CPU latency. `yolov8s` achieved the highest Precision (`0.6533`, `+14.25%`) and slightly higher `mAP@50-95` (`0.2480`) and Val `mAP@50` (`0.622`), but overfitted slightly on the small 527-image train split, reducing recall (`0.4250`).

- **Inference CSV outputs:** `results/inference/predictions_test.csv` (77 images, 268 detections) and `results/inference/predictions_new_test.csv` (42 images, 296 detections).
- **ONNX export & CPU latency benchmark (Stretch):** `models/baseline/best.onnx` — **`2.66×` faster** than PyTorch on CPU (`180.87 ms` vs `480.79 ms` avg; `5.53` vs `2.08` FPS) → [results/metrics/onnx_latency_benchmark.json](results/metrics/onnx_latency_benchmark.json).
- **Streamlit web app (Stretch):** [src/app.py](src/app.py) (`.\venv\Scripts\streamlit.exe run src\app.py`).
- **Industry-friendly structure:** Centralized [src/config.py](src/config.py), [src/logger.py](src/logger.py), [src/utils.py](src/utils.py), [requirements-extras.txt](requirements-extras.txt), [RUN_GUIDE.md](RUN_GUIDE.md), and unit tests ([tests/test_utils.py](tests/test_utils.py) — 6/6 passed).
- **Full 14-section report:** [reports/final_results.md](reports/final_results.md).

### Notes
- **Clean-clone note:** Update `path:` inside `Dataset/data.yaml` to match your local clone path.

