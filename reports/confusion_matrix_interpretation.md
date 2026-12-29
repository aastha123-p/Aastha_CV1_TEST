# Confusion Matrix Interpretation (Baseline YOLOv8n — Test Split)

Generated from [results/confusion_matrix/confusion_matrix_counts.json](../results/confusion_matrix/confusion_matrix_counts.json) (`conf=0.25`, `IoU=0.50`) and SVG plots:
- `results/confusion_matrix/confusion_matrix.svg`
- `results/confusion_matrix/confusion_matrix_normalized.svg`

---

## 1. Full 11 × 11 Confusion Matrix (Test Split — 77 Images, 311 GT Instances)

**Rows = True (Ground-Truth) Class | Columns = Predicted Class**

| True \ Pred | person | hardhat | no_hardhat | safety_vest | no_safety_vest | machinery | crane | excavator | truck | safety_cone | **background (FN)** | **Total GT** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **person** | **43** | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | **28** | 73 |
| **hardhat** | 0 | **35** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **11** | 46 |
| **no_hardhat** | 0 | 0 | **1** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **2** | 3 |
| **safety_vest** | 0 | 0 | 0 | **16** | 0 | 0 | 0 | 0 | 0 | 0 | **11** | 27 |
| **no_safety_vest** | 0 | 0 | 0 | 1 | **6** | 0 | 0 | 0 | 0 | 0 | **4** | 11 |
| **machinery** | 0 | 0 | 0 | 0 | 0 | **3** | 1 | 1 | 1 | 0 | **9** | 15 |
| **crane** | 0 | 0 | 0 | 0 | 0 | 0 | **20** | 0 | 0 | 0 | **23** | 43 |
| **excavator** | 0 | 0 | 0 | 0 | 0 | 1 | 0 | **15** | 0 | 0 | **18** | 34 |
| **truck** | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | **9** | 0 | **27** | 38 |
| **safety_cone** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **12** | **9** | 21 |
| **background (FP)** | **24** | **18** | 0 | **20** | 5 | 5 | 7 | 7 | **11** | 2 | — | *(99 FP)* |

**Overall Breakdown (`conf=0.25`, `IoU=0.50`):**
- **True Positives (TP):** `160` / `311` (`51.4%`)
- **Missed Objects (FN → background):** `142` / `311` (`45.7%`)
- **Class-to-Class Confusions:** **`9`** / `311` (`2.9%`)
- **Background False Positives (background → pred):** `99`

---

## 2. High-Level Interpretation

The single most important insight from this matrix is that **the model rarely picks the wrong class name** — only **9 out of 311** ground-truth objects (`2.9%`) were confused with another class. Instead, almost all error mass comes from two sources:
1. **Missed detections (False Negatives = 142)** — especially small, distant, occluded, or visually broad heavy-equipment objects.
2. **Apparent "background" False Positives (FP = 99)** — nearly **half** of which come from **missing ground-truth annotations** in the test set (verified visually in `site_image_154.jpg`, `site_image_094.jpg`, and `site_image_283.jpg`).

---

## 3. Which Classes Get Confused With Which — And Why

| True Class | Predicted Class | Count | Likely Root Cause |
|---|---|---:|---|
| `truck` | `crane` | 2 | In wide, cluttered construction shots, crane-mounted trucks and tall truck booms visually overlap with `crane` geometry and bounding boxes. |
| `machinery` | `crane` / `excavator` / `truck` | 1 each (3 total) | **Ontology overlap:** `machinery` is a vague catch-all class in the dataset (rollers, forklifts, loaders, tractors, wheeled bases). It shares color (yellow), chassis, and textures with `excavator`, `crane`, and `truck`. |
| `excavator` | `machinery` | 1 | Same catch-all overlap — partially occluded or wheeled excavators look very similar to generic `machinery` labels in the training set (e.g., `site_image_295.jpg`). |
| `person` | `safety_vest` / `no_safety_vest` | 1 each (2 total) | **Nested box overlap:** Because vest boxes sit directly inside `person` boxes, when a person is tightly cropped or partially occluded, the predicted torso box can exceed `IoU >= 0.50` with the GT `person` box first. |
| `no_safety_vest` | `safety_vest` | 1 | Under low light or orange/bright clothing (e.g., plain high-contrast shirts), the model mistakes a non-vest torso for a reflective `safety_vest`. |

**Clean Separation (Zero Cross-Class Confusion):**
- `hardhat` ↔ `no_hardhat`: **0** confusions at `conf=0.25` (distinct shape/color cues; main issue for `no_hardhat` is tiny test sample size: only 3 GT instances).
- `safety_cone`: **0** confusions with any other class (distinctive triangular shape and bright orange/white stripes).

---

## 4. Highest Missed Objects (False Negatives: True → Background)

| Class | Missed (FN) | Total GT | Miss Rate | Primary Explanation |
|---|---:|---:|---:|---|
| `truck` | 27 | 38 | **71.1%** | Many `truck` instances are tiny, distant dump trucks inside wide quarry/pit images (`0000586`, `0005666`), plus low training count (`107` instances, `4.47%` of train). |
| `no_hardhat` | 2 | 3 | **66.7%** | Extremely small test sample (**only 1 image, 3 instances**) — statistically unreliable; cannot trust recall rate. |
| `machinery` | 9 | 15 | **60.0%** | Too few training examples (`79` instances, `3.30%`) spread across many visually unrelated machine types (forklift, tractor, roller, loader, bulldozer). |
| `crane` | 23 | 43 | **53.5%** | Thin lattice towers/booms blend into sky and scaffolding; two adjacent cranes are sometimes merged into one box (`site_image_295.jpg`). |
| `excavator` | 18 | 34 | **52.9%** | Distant or heavily occluded booms/bodies in cluttered pit scenes (`0000586`, `0005666`). |
| `safety_cone` | 9 | 21 | **42.9%** | Small objects with very low training representation (`57` instances, **`2.38%` of train** — smallest class in the dataset). |
| `safety_vest` | 11 | 27 | **40.7%** | Occlusion in crowded scenes (`site_image_321.jpg`, `site_image_316.jpg`). |
| `person` | 28 | 73 | **38.4%** | Mostly small/distant workers in dark, muddy, crowded scenes (`site_image_321.jpg`) or behind scaffolding (`site_image_190.jpg`). |
| `no_safety_vest` | 4 | 11 | **36.4%** | Small sample + overlapping torsos in crowds. |
| `hardhat` | 11 | 46 | **23.9%** | **Best recall class** — clear silhouette/color contrast makes hardhats easy to spot when not occluded. |

---

## 5. Highest Background False Positives (Background → Pred)

| Class | Background FP | Key Explanation |
|---|---:|---|
| `person` | **24** | Heavily inflated by **unlabeled workers** in `site_image_154.jpg`, `site_image_094.jpg`, and `site_image_283.jpg`. |
| `safety_vest` | **20** | Same root cause — real high-vis vests worn by unlabeled workers in those 3 images (plus `site_image_190.jpg`). |
| `hardhat` | **18** | Real hardhats on unlabeled workers in `site_image_154.jpg`, `site_image_094.jpg`, and `site_image_190.jpg`. |
| `truck` | 11 | Unlabeled vehicles (e.g., white pickup in `site_image_283.jpg`) and occasional duplicate/offset boxes on distant equipment. |
| `crane` / `excavator` | 7 each | Duplicate overlapping boxes on lattice cranes and cluttered backgrounds. |
| `machinery` / `no_safety_vest` | 5 each | Label inconsistency (`machinery`) and unlabeled torsos (`no_safety_vest`). |
| `safety_cone` | 2 | Very low FP rate — model rarely hallucinates cones. |
| `no_hardhat` | 0 | Zero false positives, though test sample has only 3 GT instances. |

> **Diagnostic Proof:** Excluding just the 3 clearly unlabeled test images (`site_image_154`, `site_image_094`, `site_image_283`) reduces total false positives from **107 to 59** (`-44.9%`) and boosts overall Precision from **`0.6007` to `0.7281`** (`+12.7%`) without changing a single model weight or label (see [clean_diagnostic.json](../results/error_analysis/clean_diagnostic.json)).

---

## 6. Actionable Takeaways from the Matrix
1. **Fix label taxonomy & missing annotations first:** Split or clearly define `machinery` vs `truck`/`excavator`/`crane`, and annotate missing workers/PPE in training/evaluation sets.
2. **Add more examples for weak/rare classes:** Especially `no_hardhat` (only 1 test image!), `safety_cone` (`2.38%` of train), `machinery` (`3.30%` of train), and `truck` (`4.47%` of train).
3. **Improve recall on heavy equipment & crowded scenes:** Use higher-capacity architecture (`yolov8s.pt`, currently training in `exp_yolov8s_50ep`) and longer training rather than simply upscaling `yolov8n` beyond native resolution.
