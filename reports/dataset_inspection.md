# Comprehensive Dataset Inspection Report
**Date:** 2026-10-25 | **Project Root:** `M:\Major project implementation`

This report documents the actual structure, format, supported analytical tasks, and verified limitations of the three datasets in the project root.

## 1. Dataset Status Overview Table

| Dataset | Detected Files | Primary Format | Load Status | Available Labels / Targets | Supported Analytical Tasks | Known Limitations |
|---|---|---|---|---|---|---|
| **MIMIC-IV Clinical Demo v2.2** | 22 Hosp + 9 ICU CSVs | Relational CSV (hosp, icu) | **Verified** | ICD-9/10 diagnosis codes, admission types, LOS | Historical admissions time series, cardiovascular diagnosis profiling, ICU length of stay | Research demo subset (100 subjects, 275 admissions); historical dates shifted for de-identification; bed occupancy cannot be treated as real-time census. |
| **MIT-BIH Arrhythmia Database** | 96 files (48 CSVs, 48 TXTs) | Waveform CSV + Annotation TXT | **Verified** | AAMI heartbeat annotations (N, V, /, A, L, R, etc.) | Beat segmentation, AAMI 5-class/binary arrhythmia classification, QRS feature extraction, interactive ECG plotting | 48 30-minute records sampled at 360 Hz. Class imbalance (normal beats heavily dominate). Research benchmark, not autonomous diagnosis. |
| **PTB Diagnostic ECG Database CSVs** | 549 CSV files | Multi-lead Waveform CSV (15 leads) | **Verified** | None included in folder (signals only) | High-fidelity 15-lead waveform visualization, lead comparison, heart rate / spectral feature extraction | No clinical diagnosis labels or metadata tables included in the local folder. Supervised diagnostic classification cannot be fabricated without verifiable ground-truth labels. |

---

## 2. MIMIC-IV Clinical Database Demo (v2.2) Details

- **Structure:** Modular relational schema divided into `hosp/` (hospital-wide EHR) and `icu/` (ICU monitoring).
- **Table `admissions`:** 275 rows, 16 columns. Key columns: `subject_id, hadm_id, admittime, dischtime, deathtime, admission_type, admit_provider_id, admission_location`...
- **Table `patients`:** 100 rows, 6 columns. Key columns: `subject_id, gender, anchor_age, anchor_year, anchor_year_group, dod`...
- **Table `diagnoses_icd`:** 4506 rows, 5 columns. Key columns: `subject_id, hadm_id, seq_num, icd_code, icd_version`...
- **Table `d_icd_diagnoses`:** 109775 rows, 3 columns. Key columns: `icd_code, icd_version, long_title`...
- **Table `transfers`:** 1190 rows, 7 columns. Key columns: `subject_id, hadm_id, transfer_id, eventtype, careunit, intime, outtime`...
- **Table `icustays`:** 140 rows, 8 columns. Key columns: `subject_id, hadm_id, stay_id, first_careunit, last_careunit, intime, outtime, los`...
- **Table `services`:** 319 rows, 5 columns. Key columns: `subject_id, hadm_id, transfertime, prev_service, curr_service`...

**Cardiovascular Focus in MIMIC-IV:**
- ICD-9 codes: `390-459` (Diseases of the circulatory system) such as `410` (Acute myocardial infarction), `428` (Heart failure), `427` (Cardiac dysrhythmias).
- ICD-10 codes: `I00-I99` (Diseases of the circulatory system) such as `I21` (Acute myocardial infarction), `I50` (Heart failure), `I48` (Atrial fibrillation).
- Admissions table includes `admittime`, `dischtime`, `admission_type`, enabling daily/weekly aggregated admissions analysis and length-of-stay distribution.

## 3. MIT-BIH Arrhythmia Database Details

- **Record Pairs:** 48 pairs of `.csv` signal files and `annotations.txt` files.
- **Signal Schema:** `sample #`, lead 1 (e.g. `MLII`), lead 2 (e.g. `V5`, `V1`, or `V2`). Sampling frequency: 360 Hz.
- **Annotation Schema:** Whitespace-delimited text containing `Time`, `Sample #`, `Type`, `Sub`, `Chan`, `Num`, `Aux`.
- **Annotation Distribution:**
  - Beat Type `N`: 75052 occurrences
  - Beat Type `L`: 8075 occurrences
  - Beat Type `R`: 7259 occurrences
  - Beat Type `V`: 7130 occurrences
  - Beat Type `/`: 7028 occurrences
  - Beat Type `A`: 2546 occurrences
  - Beat Type `+`: 1291 occurrences
  - Beat Type `f`: 982 occurrences
  - Beat Type `F`: 803 occurrences
  - Beat Type `~`: 616 occurrences

**Classification Strategy:**
- Standard AAMI mapping:
  - **N (Normal):** `N`, `L`, `R`, `e`, `j`
  - **S (Supraventricular Ectopic):** `A`, `a`, `J`, `S`
  - **V (Ventricular Ectopic):** `V`, `E`
  - **F (Fusion):** `F`
  - **Q (Unknown/Paced):** `/`, `f`, `Q`
- Data split policy: Split strictly by patient/record ID (e.g., records 100-119 for train, 121-124 for test) to prevent inter-patient segment leakage.

## 4. PTB Diagnostic ECG Database CSV Details

- **Files:** 549 individual multi-lead CSV files.
- **Leads Available (15 total):** `i`, `ii`, `iii`, `avr`, `avl`, `avf`, `v1`, `v2`, `v3`, `v4`, `v5`, `v6`, `vx`, `vy`, `vz`.
- **Samples per record:** ~38,400 to 115,200 rows per record.
- **Verified Scientific Scope:** Pure multi-lead signal analysis, multi-channel waveform viewing, morphological feature extraction, and signal quality metrics. Labels are not invented.

## 5. Machine Learning Targets and Justifications

1. **MIT-BIH Arrhythmia Heartbeat Classification:** Real baseline classifier trained on patient-split extracted morphological and RR interval features with class-balanced evaluation metrics.
2. **Demand Forecasting:** Historical daily admission counts evaluated with Naive, Moving Average, and Ridge/RandomForest regressors; plus transparent synthetic what-if scenario generation.
3. **Hospital Resource Strategy Optimizer:** Exact Constrained Linear / Mixed-Integer Programming for bed and staffing allocation minimizing weighted unmet demand across Cardiology, CCU, General Medical, and Emergency wards.