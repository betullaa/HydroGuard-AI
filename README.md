<div align="center">

# HydroGuard-AI

**Gaussian Naive Bayes Hydraulic Pump Internal Leakage Detection & Interactive Analytics**

[![English](https://img.shields.io/badge/Language-English-1f6feb?style=for-the-badge)](README.md)
[![Türkçe](https://img.shields.io/badge/Dil-T%C3%BCrk%C3%A7e-e11d48?style=for-the-badge)](README.tr.md)

[![Status](https://img.shields.io/badge/Status-Academic%20Project%20(Complete)-10b981?style=flat-square)]()
[![Python](https://img.shields.io/badge/Python-3.13+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-7.1.0-3F4F75?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com/)

</div>

---

## Overview

**HydroGuard-AI** is a machine learning application developed for a Computer Engineering Machine Learning course. It classifies internal hydraulic pump leakage (`No Leakage` vs. `Leakage`) from multi-sensor time-series cycle averages using **Gaussian Naive Bayes (`GaussianNB`)** and presents interactive diagnostics in a **Streamlit** web interface.

> **Academic Scope Note:** This system was built for educational and academic evaluation purposes and has not been field-validated as an industrial predictive maintenance system. Because hydraulic pressure sensors (`PS1`, `PS2`) exhibit high correlation, `GaussianNB` posterior scores should be interpreted as decision scores rather than calibrated physical failure probabilities.

---

## Purpose & Problem Solved

Internal pump leakage in hydraulic systems occurs when worn internal components allow pressurized fluid to bypass from high-pressure to low-pressure lines. Because internal leakage is not externally visible, early detection depends on sensor telemetry (pressure, flow rate, motor power, oil temperature, and vibration).

A common pitfall in hydraulic condition-monitoring benchmarks is **data leakage**: naive random splits place near-identical consecutive load cycles from the same operating regime in both training and test sets. HydroGuard-AI addresses this by:
- Grouping all 2,205 cycles into **48 distinct operating condition groups** (cooler + valve + accumulator state) and applying two-stage **`StratifiedGroupKFold` (`random_state=42`)** so no operating regime is shared across Train, Validation, and Test splits.
- Optimizing the classification **decision threshold (`0.30`) strictly on the Validation set** before a single locked evaluation on the held-out Test set.
- Running controlled **feature selection (ANOVA F-score)**, **feature extraction (cycle standard deviations)**, and **training-size sensitivity** experiments without touching the locked Test set.

---

## Key Features

- **Leakage-Free Data Splitting:** Two-stage `StratifiedGroupKFold` across 48 operating condition groups (`1,148` Train / `518` Validation / `539` Test cycles).
- **Interpretable GaussianNB Classifier:** Trained on 6 physically meaningful 60-second cycle sensor means (`PS1`, `PS2`, `FS1`, `EPS1`, `TS1`, `VS1`), serialized cleanly with `joblib`.
- **Decision Threshold Optimization:** Systematic `0.01–0.99` threshold sweep on the Validation set locking threshold `0.30` to improve leakage recall over the default `0.50` threshold.
- **Interactive Streamlit Dashboard (`app.py`):** Four active analysis tabs:
  - **A. Machine Leakage Prediction:** Manual sensor input with training-set median defaults and live probability scoring.
  - **B. Final Model Performance:** Locked Test set (`n = 539`, threshold `0.30`) metrics and confusion matrix.
  - **C. Interactive Threshold Analysis:** Dynamic `0.01–0.99` threshold slider on the Validation set (`n = 518`).
  - **D. Sample Cycle Inspection:** Individual Test cycle (`n = 539`) prediction vs. ground-truth comparison.
- **Controlled Experimental Suite (`deneyler/`):** ANOVA feature ranking, 6-feature vs. 12-feature (mean + std) comparison, and nested training-size (`40%`, `60%`, `80%`, `100%`) analysis.

---

## Tech Stack

| Component | Libraries & Versions |
|---|---|
| **Data Processing** | `pandas==3.1.1`, `numpy==2.5.5` |
| **Machine Learning** | `scikit-learn==1.9.1` (`GaussianNB`, `StratifiedGroupKFold`), `joblib==1.6.0` |
| **Web Interface & Visualization** | `streamlit==1.67.0`, `plotly==7.1.0` |

---

## System Architecture

```mermaid
flowchart LR
    RAW[UCI Dataset #447\nRaw 100Hz / 10Hz / 1Hz Files] --> PREP[veri_hazirla.py\n60s Cycle Means]
    PREP --> CSV[veri/islenmis/ozellikler.csv\n2,205 Cycles x 6 Features]
    CSV --> SPLIT[model_egit.py\nStratifiedGroupKFold\n48 Operating Groups]
    SPLIT -->|1,148 Train| GNB[GaussianNB Model\nmodeller/hydroguard_model.joblib]
    SPLIT -->|518 Validation| THR[esik_analizi.py\nThreshold Sweep 0.01-0.99\nLocked Threshold = 0.30]
    GNB --> TEST[nihai_test.py\n539 Held-Out Test Cycles]
    THR --> TEST
    TEST --> JSON[sonuclar/nihai_test_sonuclari.json]
    GNB --> APP[Streamlit Web App\napp.py]
    JSON --> APP
```

---

## Project Structure

```text
HydroGuard-AI/
├── app.py                         # Interactive 4-tab Streamlit web dashboard
├── HydroGuard_Baslat.bat          # Windows quick launcher (.venv Streamlit)
├── veri_incele.py                 # Exploratory sensor & operating-group inspection
├── veri_hazirla.py                # 60-second cycle mean extraction & verification
├── veri_ayrimi_analiz.py          # Group split verification & leakage checks
├── model_egit.py                  # StratifiedGroupKFold split & GaussianNB training
├── esik_analizi.py                # Validation threshold sweep (0.01–0.99)
├── nihai_test.py                  # Single locked Test set evaluation (threshold 0.30)
├── modeller/
│   └── hydroguard_model.joblib    # Serialized GaussianNB model & metadata bundle
├── sonuclar/
│   └── nihai_test_sonuclari.json  # Locked Test & Validation comparison metrics
├── veri/
│   └── islenmis/                  # Processed cycle features & split assignments (CSV)
├── deneyler/                      # Feature selection, extraction & data-size experiments
├── dokumantasyon/                 # Academic report, code guide & Q&A notes
├── requirements.txt
├── .gitignore
├── README.md
└── README.tr.md
```

> **Dataset Licensing & Redistribution:** The raw UCI dataset (`veri/ham/`, ~530 MB) is excluded via `.gitignore` and can be downloaded directly from the official UCI Machine Learning Repository link below.

---

## Dataset & Sensor Features

- **Dataset:** *Condition Monitoring of Hydraulic Systems* — [UCI Machine Learning Repository (#447)](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) (ZeMA gGmbH, Helwig, Pignanelli & Schütze, 2015).
- **Records:** **2,205** 60-second load cycles with zero missing (`NaN`) values.
- **Binary Target (`sizinti`):**
  - `0` (No Leakage): `1,221` cycles (`55.37%`)
  - `1` (Leakage — weak + severe combined): `984` cycles (`44.63%`)

| # | Feature | Raw Sensor | Physical Quantity | Unit | Sampling Rate |
|---:|---|---|---|---|---:|
| 1 | `PS1_ortalama` | `PS1.txt` | Main pump outlet pressure | `bar` | `100 Hz` |
| 2 | `PS2_ortalama` | `PS2.txt` | Secondary hydraulic pressure | `bar` | `100 Hz` |
| 3 | `FS1_ortalama` | `FS1.txt` | Volumetric flow rate | `L/min` | `10 Hz` |
| 4 | `EPS1_ortalama` | `EPS1.txt` | Electric motor power | `W` | `100 Hz` |
| 5 | `TS1_ortalama` | `TS1.txt` | Hydraulic fluid temperature | `°C` | `1 Hz` |
| 6 | `VS1_ortalama` | `VS1.txt` | Mechanical vibration velocity | `mm/s` | `1 Hz` |

---

## Model Performance & Evaluation Results

All metrics below are verified directly from [sonuclar/nihai_test_sonuclari.json](sonuclar/nihai_test_sonuclari.json):

### Validation Threshold Comparison (`n = 518`)

| Threshold | Accuracy | Precision | Recall | F1 Score | TP | TN | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.50` (Default) | 71.24% | 100.00% | 19.89% | 33.18% | 37 | 332 | 0 | 149 |
| **`0.30` (Selected)** | **67.76%** | **56.55%** | **44.09%** | **49.55%** | **82** | **269** | **63** | **104** |

### Locked Final Test Set Results (`n = 539`, 10 Unseen Operating Groups, Threshold `0.30`)

| Evaluation Scope | Cycles | Accuracy | Precision | Recall | F1 Score | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---|
| **Overall Test Set** | **539** | **74.95%** | **85.86%** | **41.26%** | **55.74%** | `85 / 319 / 14 / 121` |
| Stable Regime (`flag = 0`) | 300 | 57.00% | 87.37% | 41.50% | 56.27% | `83 / 88 / 12 / 117` |
| Transient Regime (`flag = 1`) | 239 | 97.49% | 50.00% | 33.33% | 40.00% | `2 / 231 / 2 / 4` |

### Feature Selection Insights (Training Set ANOVA F-Score)

Top discriminative cycle-mean features on the training set (`deneyler/sonuclar/karsilastirma_sonuclari.json`): `EPS1_ortalama` (`F = 380.04`), `FS1_ortalama` (`F = 218.00`), `PS1_ortalama` (`F = 153.01`), `PS2_ortalama` (`F = 139.73`), `TS1_ortalama` (`F = 21.62`), and `VS1_ortalama` (`F = 0.11`).

---

## Installation & Running

### 1. Create Environment & Install Dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Streamlit Application

```bash
streamlit run app.py
```

### 3. Re-Run Training & Evaluation Pipeline (Optional)

```bash
python model_egit.py
python esik_analizi.py
python nihai_test.py
```

*(Re-running `veri_hazirla.py` requires downloading and extracting the raw UCI Dataset #447 files into `veri/ham/`.)*

---

## Future Improvements

- Evaluate probability calibration techniques (e.g., isotonic or Platt scaling) to address correlated sensor likelihoods.
- Extend from binary detection to 3-class leakage severity classification (`No`, `Weak`, `Severe`).
- Benchmark tree-based and sequence models under the same leakage-free `StratifiedGroupKFold` protocol.
