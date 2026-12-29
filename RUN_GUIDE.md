# Project Run Guide (Commands Cheat Sheet)

Step-by-step copy-paste commands to set up and run the entire CV-1 Site Safety Object Detection project from the project root (`CV_Final/`).

---

## 1. Environment Setup (First Time Only)

### Windows (PowerShell)
```powershell
# 1. Create virtual environment
python -m venv venv

# 2. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 3. Upgrade pip & install core CPU dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Optional Packages (ONNX & Streamlit)
```powershell
pip install onnx onnxruntime==1.20.1 streamlit
```
> **Windows Compatibility Note:** Use `torch==2.5.1+cpu` (already pinned in `requirements.txt`) and `onnxruntime==1.20.1` to avoid DLL load crashes on Python 3.11.

*(Without activating venv, you can always prefix commands with `.\venv\Scripts\python.exe`.)*

---

## 2. Dataset Split & Verification

> Check `Dataset/data.yaml` first — update `path:` if you cloned/moved the project to another location.

```powershell
# Split Dataset/images & Dataset/labels into train/val/test (70/20/10, seed=42)
.\venv\Scripts\python.exe src\split_dataset.py

# Verify dataset integrity, stats & generate 20 GT visualization images
.\venv\Scripts\python.exe src\dataset_analysis.py
```
**Outputs:**
- `results/dataset_summary.json`
- `results/gt_samples/` (20 annotated ground-truth images)

---

## 3. Training Commands

### A. Baseline (`yolov8n.pt`, 25 epochs, `imgsz=640`, CPU)
```powershell
.\venv\Scripts\python.exe src\train_baseline.py
```
- **Outputs:** `runs/detect/baseline/weights/best.pt`, `hyperparameters.json`, `results.csv`, plots.

### B. Controlled Experiment (`yolov8n.pt`, 25 epochs, `imgsz=800`, CPU)
```powershell
.\venv\Scripts\python.exe src\train_experiment.py
```
- **Outputs:** `runs/detect/exp_imgsz800/`

### C. Stronger Model (`yolov8s.pt`, 50 epochs, `imgsz=640`, CPU)
```powershell
.\venv\Scripts\python.exe src\train_yolov8s.py
```
- **Outputs:** `runs/detect/exp_yolov8s_50ep/`

---

## 4. Evaluation (Test Split)

### Baseline
```powershell
.\venv\Scripts\python.exe src\evaluate.py --weights models\baseline\best.pt --split test --imgsz 640 --name baseline_test_eval
```

### Controlled Experiment (`imgsz=800`)
```powershell
.\venv\Scripts\python.exe src\evaluate.py --weights models\improved\best.pt --split test --imgsz 800 --name exp_imgsz800_test_eval
```

### YOLOv8s 50-epoch Model
```powershell
.\venv\Scripts\python.exe src\evaluate.py --weights runs\detect\exp_yolov8s_50ep\weights\best.pt --split test --imgsz 640 --name exp_yolov8s_test_eval
```
**Outputs:** `test_metrics.csv`, `test_metrics.json`, confusion matrix & PR curves under `runs/detect/<name>/`.

---

## 5. Inference (Export Detections to CSV)

### On Unseen `test_images/` Folder
```powershell
.\venv\Scripts\python.exe src\inference.py --weights models\baseline\best.pt --source test_images --out results\inference\predictions.csv --save-vis
```

### On Split Test Images (`Dataset/images/test`)
```powershell
.\venv\Scripts\python.exe src\inference.py --weights models\baseline\best.pt --source Dataset\images\test --out results\inference\predictions_test.csv --save-vis
```
**CSV columns:** `image_name, class, confidence, x_min, y_min, x_max, y_max`

---

## 6. Error Analysis & Diagnostic

```powershell
# Generate confusion matrix counts + 10 worst annotated failure images
.\venv\Scripts\python.exe src\error_analysis.py

# Raw vs diagnostic P/R/F1 excluding 3 unlabeled test images (does NOT modify Dataset/)
.\venv\Scripts\python.exe src\clean_diagnostic.py
```
**Outputs:**
- `runs/detect/baseline_test_eval/confusion_matrix_counts.json`
- `runs/detect/baseline_test_eval/worst_10/` (and copied to `results/annotated_failures/`)
- `results/error_analysis/clean_diagnostic.json`

---

## 7. ONNX Export & Latency Benchmark (PyTorch vs ONNX)

```powershell
.\venv\Scripts\python.exe src\export_onnx.py
```
**Outputs:**
- `models/baseline/best.onnx`
- `results/metrics/onnx_latency_benchmark.json`

---

## 8. Launch Streamlit Web App

```powershell
.\venv\Scripts\streamlit.exe run src\app.py
```
Opens in your browser at `http://localhost:8501` where you can upload an image, choose model (`.pt` or `.onnx`), adjust confidence threshold, view detections side-by-side, and download CSV.

---

## 9. Quick Start Order (If Everything Is Already Trained)

If you just want to **demo/test** the finished project right away:
```powershell
.\venv\Scripts\Activate.ps1
.\venv\Scripts\python.exe src\evaluate.py --weights models\baseline\best.pt --split test --name baseline_test_eval
.\venv\Scripts\python.exe src\inference.py --weights models\baseline\best.pt --source Dataset\images\test --out results\inference\predictions_test.csv
.\venv\Scripts\streamlit.exe run src\app.py
```
