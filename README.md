# AI-Based Cardiovascular Hospital Resource Strategy Optimizer
### Python + Streamlit | Local-First Academic Major Project

A local-first, mathematically rigorous, and clinically informed healthcare decision-support platform. The application combines **clinical electronic health record analysis (MIMIC-IV Demo)**, **digitized electrocardiogram waveform processing (MIT-BIH Arrhythmia & PTB Diagnostic Databases)**, **leak-free patient-split machine learning**, **chronological demand forecasting**, and **exact constrained resource optimization (SciPy Mixed-Integer Linear Programming with HiGHS)**.

---

## 📋 Executive Summary & Key Features

1. **Clinical EHR Analysis (MIMIC-IV Demo v2.2):**
   - Verified identification of cardiovascular cohorts using ICD-9 (`390-459`) and ICD-10 (`I00-I99`) circulatory disease codes.
   - Analysis of hospital Length of Stay (LOS), admission categories (Emergency, Urgent, Observation, Elective), and ICU unit distributions (Coronary Care Unit, Medical ICU, Surgical ICU).
   - De-identified, privacy-preserving aggregate statistics and bounded previews.

2. **Physiological Waveform & Arrhythmia Analytics (MIT-BIH + PTB):**
   - **MIT-BIH Arrhythmia Database (360 Hz):** Peak detection, beat segmentation, temporal RR interval computation (`pre_rr`, `post_rr`, `local_rr_ratio`), morphological moments (`p2p`, `rms`, `energy`, `skewness`, `kurtosis`), and AAMI EC57 class mapping (`N`, `S`, `V`, `F`, `Q`).
   - **PTB Diagnostic ECG Database (1000 Hz):** Interactive multi-channel visualization across 15 synchronously recorded leads (standard 12-lead + 3 Frank orthogonal leads `Vx, Vy, Vz`), with estimated heart rate (BPM), SDNN heart rate variability, and signal RMS voltage.
   - **Leak-Free Patient-Separated Machine Learning:** Random Forest classifier trained strictly on patient-partitioned records (16 training patients vs. 10 testing patients), preventing optimistic intra-patient beat leakage.

3. **Hospital Demand Forecasting:**
   - Chronological, forward-looking time-series forecasting on historical admissions benchmarked against Naive Persistence and 7-day Moving Average baselines.
   - **Synthetic Acute Surge Stress-Testing:** Transparently labeled demonstration scenario simulating seasonal demand spikes (e.g. winter cardiovascular surges or heatwaves) with direct export to the resource optimizer.

4. **Exact Mathematical Resource Strategy Optimization (SciPy HiGHS MILP):**
   - Formulates and solves a constrained Mixed-Integer Linear Program to allocate hospital beds and clinical personnel (FTE) across cardiac departments:
     $$\min_{x, u, s} \sum_{i=1}^N w_i \cdot u_i + \epsilon \sum_{i=1}^N s_i$$
   - Enforces physical bed limits, clinical nurse-to-bed ratios, minimum operational core staffing, non-negativity, and strict integer bed allocations.
   - Compares static baseline allocations against optimized allocations with calculated shortage reductions.

---

## 📂 Project Directory Structure

```
Major project implementation/
│
├── mimic-iv-clinical-database-demo-2.2/    # Preserved original clinical EHR demo (22 hosp + 9 icu tables)
├── mitbih_database/                        # Preserved original MIT-BIH records (48 CSV + 48 TXT pairs)
├── PTB diagnostic ecg database csv files/  # Preserved original PTB 15-lead records (549 CSVs)
│
├── app.py                                  # Main Streamlit dashboard & system health overview
│
├── pages/
│   ├── 1_Clinical_Data_Explorer.py         # MIMIC-IV cohort filtering, LOS, and diagnostic distributions
│   ├── 2_ECG_Analysis.py                   # MIT-BIH & PTB waveform viewer, beat feature extractor & ML inference
│   ├── 3_Demand_Forecasting.py             # Chronological time series forecasting & synthetic surge stress tests
│   ├── 4_Resource_Optimization.py          # Constrained Mixed-Integer Linear Programming optimizer
│   └── 5_Model_Performance.py              # Patient-split evaluation metrics, confusion matrix & validation protocol
│
├── src/
│   ├── __init__.py                         # Package initialization
│   ├── config.py                           # Project paths, ICD code ranges, sampling rates, AAMI classes
│   ├── data_loader.py                      # Robust, non-destructive data loaders for MIMIC, MIT-BIH, and PTB
│   ├── mimic_analysis.py                   # Length of stay, cohort extraction, and admissions timeline
│   ├── ecg_analysis.py                     # Beat segmentation, AAMI mapping, and multi-lead PTB metrics
│   ├── feature_extraction.py               # RR interval features and morphological signal moments
│   ├── model_training.py                   # Leak-free patient-split Random Forest pipeline & inference
│   ├── forecasting.py                      # Chronological autoregressive models & synthetic scenario generator
│   └── optimizer.py                        # SciPy HiGHS MILP exact mathematical resource allocator
│
├── scripts/
│   ├── inspect_datasets.py                 # Dataset verification script (generates reports/dataset_inspection.md)
│   └── train_models.py                     # Script to train and save the patient-split ECG classifier
│
├── data/
│   ├── processed/                          # Processed cached data
│   └── demo/                               # Demo scenarios
│
├── models/
│   ├── mitbih_aami_classifier.joblib       # Fitted scikit-learn pipeline (StandardScaler + RandomForest)
│   └── mitbih_eval_results.json            # Genuine held-out evaluation metrics and confusion matrix
│
├── reports/
│   └── dataset_inspection.md               # Detailed audit of dataset schemas, counts, and limitations
│
├── tests/
│   ├── test_data_loader.py                 # Tests dataset inventory, schema loading, and missing file handling
│   ├── test_optimizer.py                   # Tests feasible, constrained, infeasible, and invalid optimization inputs
│   └── test_app_helpers.py                 # Tests feature extraction, forecasting, and model loading
│
├── .gitignore                              # Git exclusion rules
├── requirements.txt                        # Clean, verified Python dependencies
├── run_demo.bat                            # Windows one-click application launcher
└── README.md                               # Project documentation and reproduction guide
```

---

## ⚙️ Installation & Setup Guide

### 1. Prerequisites
- **Operating System:** Windows 10/11 (or Linux/macOS)
- **Python:** Python 3.11, 3.12, or 3.13 (verified on Python 3.13.7)

### 2. Dependency Installation
Open PowerShell or Command Prompt inside `M:\Major project implementation\` and run:

```powershell
python -m pip install -r requirements.txt
```

### 3. Verify Datasets & Generate Inspection Report
Run the non-destructive dataset audit script:
```powershell
python scripts/inspect_datasets.py
```
*Output report will be written to `reports/dataset_inspection.md`.*

### 4. Train the ECG Classification Model (Patient Partition)
To train the baseline arrhythmia model on patient-separated MIT-BIH records and generate held-out evaluation metrics:
```powershell
python scripts/train_models.py
```
*Artifacts saved: `models/mitbih_aami_classifier.joblib` and `models/mitbih_eval_results.json`.*

### 5. Run Automated Tests
Verify all 17 unit and integration tests across data loaders, optimizers, and helpers:
```powershell
python -m pytest tests/ -v
```
*Expected result: 17 passed.*

---

## 🚀 Running the Streamlit Application

### Option A: One-Click Windows Launcher
Double-click `run_demo.bat` in the project root.

### Option B: Terminal Command
```powershell
python -m streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧭 Dashboard Walkthrough & Features

### 1. Executive Overview (`app.py`)
- Real-time verification status of all three local dataset directories.
- KPI metric cards summarizing verified clinical cohort size, ECG leads, active ML model, and MILP solver status.
- Architecture diagram explaining the data pipeline from raw signals to decision support.
- Quick live optimizer preview allowing rapid resource re-allocation directly on the front page.

### 2. Clinical Data Explorer (`pages/1_Clinical_Data_Explorer.py`)
- Filter admissions by verified cardiovascular pathology (ICD-9 circulatory `390-459`, ICD-10 `I00-I99`).
- Compare Length of Stay distributions between cardiovascular and general inpatient cohorts.
- Analyze admission categories and ICU bed placements (CCU vs. MICU vs. SICU).
- Inspect privacy-preserving, de-identified admissions previews.

### 3. ECG Waveform & Arrhythmia Analysis (`pages/2_ECG_Analysis.py`)
- **MIT-BIH Rhythm Mode:** Select any of 48 records, choose lead (MLII, V1, V2, V5), and view interactive waveforms with physician-annotated R-peaks color-coded by beat class.
- **Beat Extraction Table:** Inspect segmented heartbeats with computed pre-RR, post-RR, peak-to-peak amplitude, and RMS voltage.
- **Model Inference:** Click *"Run Real-Time Inference on Record Beats"* to classify heartbeats using the trained patient-split model.
- **PTB Multi-Lead Mode:** Select from 549 15-lead records, toggle multiple leads simultaneously (I, II, III, aVR, aVL, aVF, V1-V6, Vx, Vy, Vz), and view lead-wise heart rate (BPM) and SDNN heart rate variability.

### 4. Demand Forecasting (`pages/3_Demand_Forecasting.py`)
- **Historical MIMIC-IV Admissions:** Aggregates longitudinal admissions by month or quarter, evaluates forward-looking chronological splits, and benchmarks Autoregressive Ridge Regression against Naive Persistence and 7-day Moving Average baselines.
- **Synthetic Acute Surge Stress-Testing:** Prominently labeled synthetic simulation of seasonal spikes (with weekly Monday surge cycles, secular trend, and acute surge shocks).
- **Direct Integration:** Click *"Apply Peak Demand to Resource Optimizer"* to export projected surge demand directly into the optimization engine.

### 5. Resource Allocation Optimization (`pages/4_Resource_Optimization.py`)
- Configure hospital-wide available beds and clinical personnel (FTE).
- Set departmental demand, clinical priority weight (acuity), nurse-to-bed ratios, and minimum operational staff for:
  - Cardiac Intensive Care Unit (CCU)
  - Cardiology Inpatient Ward
  - Emergency & Triage (Cardiac Track)
  - General Medical / Step-Down Ward
- Click *"Run Exact Mathematical Optimization"* to solve the SciPy HiGHS Mixed-Integer Linear Program.
- View side-by-side tables and Plotly bar charts comparing Static Baseline vs. Optimized Allocations, with calculated shortage reductions.

### 6. Model Performance & Scientific Validation (`pages/5_Model_Performance.py`)
- Displays genuine, uninflated evaluation metrics measured on held-out patient records.
- Interactive confusion matrix heatmap and feature importance ranking.
- Detailed scientific explanation of the patient-separated split protocol and why intra-patient segment leakage must be prevented in clinical AI.

---

## 🔬 Scientific Rigor & Limitations

1. **No Data Fabrication:**
   - All dataset counts, columns, signals, and statistics derive directly from the actual files on disk.
   - Evaluated ML test metrics represent real out-of-sample performance on unseen patients (accuracy: 69.1%, balanced accuracy: 53.2%, precision: 50.2%, recall: 11.6%, F1: 18.9%).
   - PTB waveforms are presented as multi-channel signal visualizations without inventing unverified disease diagnosis labels.

2. **No Data Leakage:**
   - Training and testing partitions are split strictly by patient/record ID. Consecutive heartbeats from the same recording are never mixed across splits.
   - Forecasting models use forward-looking chronological splits without random shuffling.

3. **Operational Decision Support Scope:**
   - The platform provides decision-support proposals for hospital resource planning. It does not perform autonomous medical diagnoses or clinical care decisions.

---

## 🧪 Test Suite Summary

The automated test suite (`pytest tests/ -v`) executes 17 comprehensive unit and integration tests:
- `test_dataset_inventory`: Verifies file detection and metadata discovery for all 3 datasets.
- `test_load_mimic_admissions`: Verifies schema loading, timestamp parsing, and LOS computation.
- `test_load_mimic_cardiovascular`: Verifies ICD code filtering for circulatory diseases.
- `test_load_mitbih_record`: Verifies waveform CSV and annotation parsing.
- `test_load_ptb_record`: Verifies 15-lead CSV loading and time index generation.
- `test_load_missing_record_raises`: Confirms robust exception handling on invalid files.
- `test_feasible_scenario_full_fulfillment`: Verifies optimal solution when capacity exceeds demand.
- `test_resource_constrained_scenario`: Verifies priority preservation under severe bed constraints.
- `test_infeasible_scenario`: Verifies proper solver status reporting when minimum staffing constraints cannot be met.
- `test_invalid_input_validation`: Verifies input validation on negative resources or empty department lists.
- `test_integer_bed_allocations`: Confirms all allocated bed variables are strictly non-negative integers.
- `test_rr_interval_features`: Verifies temporal RR feature calculation.
- `test_morphological_features`: Verifies statistical moments on waveform segments.
- `test_waveform_metrics`: Verifies peak detection and RMS voltage on continuous leads.
- `test_forecasting_lag_and_eval`: Verifies autoregressive lag generation and baseline comparison.
- `test_synthetic_demand_generator`: Confirms synthetic scenario structure and reproducibility.
- `test_model_loading_and_features`: Verifies fitted pipeline loading and feature compatibility.

All 17 tests pass in under 2 seconds.
