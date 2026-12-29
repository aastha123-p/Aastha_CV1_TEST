# Controlled Experiment & Noise Judgement (`imgsz: 640 → 800`)

## 1. Experimental Setup (Single Variable Changed)
- **Baseline:** `models/baseline/best.pt` (`runs/detect/baseline/hyperparameters.json`)
- **Experiment:** `models/improved/best.pt` (`runs/detect/exp_imgsz800/hyperparameters.json`)
- **Changed variable (EXACTLY ONE):** `imgsz` **`640` → `800`**
- **Unchanged variables:** `yolov8n.pt`, `epochs=25`, `batch=8`, `device=cpu`, `seed=42`, `patience=10`, `optimizer=auto`, `pretrained=True`, `Dataset/data.yaml` (identical train/val/test splits).
- **Hypothesis:** Baseline error analysis showed small/distant objects had the highest miss rates (`truck` 71.1%, `machinery` 60.0%, `crane` 53.5%, `excavator` 52.9%). Increasing input resolution from `640` to `800` was hypothesized to preserve finer spatial details and improve recall.

---

## 2. Overall Before vs After Comparison

### Validation Split (154 images, 752 instances)
| Metric | Baseline (`imgsz=640`) | Experiment (`imgsz=800`) | Delta |
|---|---:|---:|---:|
| **mAP@50** | `0.6180` | `0.5880` | **`-0.0300`** |
| **mAP@50-95** | `0.3270` | `0.3180` | **`-0.0090`** |
| **Precision** | `0.6920` | `0.7330` | **`+0.0410`** |
| **Recall** | `0.6000` | `0.5320` | **`-0.0680`** |

### Test Split (77 images, 311 instances)
| Metric | Baseline (`imgsz=640`) | Experiment (`imgsz=800`) | Delta |
|---|---:|---:|---:|
| **mAP@50** | `0.5231` | `0.4495` | **`-0.0736`** |
| **mAP@50-95** | `0.2454` | `0.2276` | **`-0.0178`** |
| **Precision** | `0.5108` | `0.5446` | **`+0.0338`** |
| **Recall** | `0.5352` | `0.4547` | **`-0.0805`** |
| CPU Inference Latency | `53.8 ms/img` | `86.9 ms/img` | **`+33.1 ms` (+61.5%)** |
| CPU Training Time | `1.138 hours` | `1.811 hours` | **`+0.673 hours` (+59.1%)** |

---

## 3. Per-Class Test Split Comparison (mAP@50 & Recall)

| Class | Test GT | Baseline mAP@50 | Exp (`800`) mAP@50 | Δ mAP@50 | Baseline Recall | Exp (`800`) Recall | Δ Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `person` | 73 | `0.5479` | `0.5683` | `+0.0204` | `0.5880` | `0.5873` | `-0.0007` |
| `hardhat` | 46 | `0.7350` | `0.7076` | `-0.0274` | `0.7992` | `0.7604` | `-0.0388` |
| `no_hardhat` | **3** | `0.5395` | `0.1228` | **`-0.4167`** | `0.3333` | `0.3333` | `0.0000` |
| `safety_vest` | 27 | `0.5295` | `0.5368` | `+0.0073` | `0.7241` | `0.6667` | `-0.0574` |
| `no_safety_vest` | 11 | `0.6266` | `0.5400` | `-0.0866` | `0.7273` | `0.4545` | `-0.2728` |
| `machinery` | 15 | `0.2597` | `0.2195` | `-0.0402` | `0.2780` | `0.2106` | `-0.0674` |
| `crane` | 43 | `0.5274` | `0.5233` | `-0.0041` | `0.4596` | `0.4884` | `+0.0288` |
| `excavator` | 34 | `0.5125` | `0.4258` | `-0.0867` | `0.5294` | `0.3633` | `-0.1661` |
| `truck` | 38 | `0.2432` | `0.2007` | `-0.0425` | `0.2105` | `0.1590` | `-0.0515` |
| `safety_cone` | 21 | `0.7096` | `0.6503` | `-0.0593` | `0.7021` | `0.5238` | `-0.1783` |

- **Classes improved in mAP@50:** `2 / 10` (`person`: `+0.0204`, `safety_vest`: `+0.0073`)
- **Classes worsened in mAP@50:** `8 / 10`
- **Mean mAP@50 across the 9 non-`no_hardhat` classes:** `0.5213` (baseline) vs `0.4858` (`imgsz=800`) → **`-0.0355`**

---

## 4. Explicit Noise Judgement

**Verdict: This is a REAL regression (not an improvement), with the magnitude partially amplified by small-sample noise on `no_hardhat`.**

### Reasoning
1. **Part of the headline drop IS small-sample noise:**
   - The overall test `mAP@50` fell by `-0.0736`, but **`no_hardhat` alone swung by `-0.4167`** (`0.5395 → 0.1228`). Because `no_hardhat` has only **1 test image (3 instances)**, that single class contributes ~57% of the unweighted mean drop (`0.4167 / 10 ≈ 0.0417`). Single-image swings of this size are pure statistical noise.
2. **The underlying direction IS real (not just noise):**
   - **Consistency across splits:** The exact same **Precision-up / Recall-down / mAP-down** pattern appeared on **both** validation (`P +0.041`, `R -0.068`, `mAP50 -0.030`) and test (`P +0.034`, `R -0.081`, `mAP50 -0.074`).
   - **Breadth across classes:** **8 out of 10** classes dropped in test `mAP@50`, and **8 out of 10** dropped or tied in Recall. Even after excluding `no_hardhat`, mean `mAP@50` still declined by **`-0.0355`**.
3. **Why increasing `imgsz` hurt on this dataset:**
   - From [dataset_summary.json](../results/dataset_summary.json), the dataset's average native image dimensions are **`649.4 × 655.6` (train)** and **`637.0 × 653.0` (test)**.
   - Upscaling images past their native resolution to `800 × 800` does **not** add true visual information — it interpolates pixels, slows optimization under a fixed 25-epoch schedule, and shifts a compact `yolov8n` model toward fewer, higher-confidence predictions (higher Precision, lower Recall).
   - It also adds **+61.5% CPU inference latency** and **+59.1% training time**.

### Note on Experimental Rigor
Because only **one random seed (`seed=42`)** was run per configuration (due to CPU budget: ~3 hours combined), small per-class differences under `±0.02` (such as `person` `+0.0204` or `crane` `-0.0041`) should be treated as within run-to-run variance. However, the broad Recall loss (`-0.068` val, `-0.081` test) and 8/10 class decline provide clear evidence **not** to adopt `imgsz=800`.

---

## 5. Final Decision
**Reject `imgsz=800` and retain Baseline (`models/baseline/best.pt`, `imgsz=640`)** as the final selected model.
