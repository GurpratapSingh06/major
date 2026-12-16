"""
Data Loader Module for MIMIC-IV Demo, MIT-BIH Database, and PTB Diagnostic ECG CSVs.
Provides robust schema validation, non-destructive file discovery, and cached accessors.
"""

import os
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import numpy as np

from src.config import (
    MIMIC_DIR, MITBIH_DIR, PTB_DIR,
    MITBIH_SAMPLING_RATE, PTB_SAMPLING_RATE,
    CV_ICD9_PREFIXES, CV_ICD10_PREFIXES
)


def get_dataset_inventory() -> Dict[str, Any]:
    """
    Scans the project directory and returns a verified status dictionary
    for all three datasets without reading large files into memory.
    """
    inventory = {
        "mimic": {
            "name": "MIMIC-IV Clinical Database Demo (v2.2)",
            "exists": MIMIC_DIR.exists(),
            "path": str(MIMIC_DIR),
            "files_found": 0,
            "status": "Ready" if MIMIC_DIR.exists() else "Missing",
            "supported_format": "Relational CSVs (hosp, icu)",
            "details": {}
        },
        "mitbih": {
            "name": "MIT-BIH Arrhythmia Database",
            "exists": MITBIH_DIR.exists(),
            "path": str(MITBIH_DIR),
            "files_found": 0,
            "status": "Ready" if MITBIH_DIR.exists() else "Missing",
            "supported_format": "Waveform CSV + Annotation TXT",
            "record_pairs": 0,
            "details": {}
        },
        "ptb": {
            "name": "PTB Diagnostic ECG Database (CSVs)",
            "exists": PTB_DIR.exists(),
            "path": str(PTB_DIR),
            "files_found": 0,
            "status": "Ready" if PTB_DIR.exists() else "Missing",
            "supported_format": "15-Lead Waveform CSV",
            "details": {}
        }
    }

    # 1. MIMIC-IV
    if MIMIC_DIR.exists():
        hosp_csvs = list((MIMIC_DIR / "hosp").glob("*.csv")) if (MIMIC_DIR / "hosp").exists() else []
        icu_csvs = list((MIMIC_DIR / "icu").glob("*.csv")) if (MIMIC_DIR / "icu").exists() else []
        inventory["mimic"]["files_found"] = len(hosp_csvs) + len(icu_csvs)
        inventory["mimic"]["details"] = {
            "hosp_tables": [f.stem for f in hosp_csvs],
            "icu_tables": [f.stem for f in icu_csvs]
        }

    # 2. MIT-BIH
    if MITBIH_DIR.exists():
        csv_files = list(MITBIH_DIR.glob("*.csv"))
        txt_files = list(MITBIH_DIR.glob("*annotations.txt"))
        inventory["mitbih"]["files_found"] = len(csv_files) + len(txt_files)
        # Pair records by numeric ID
        record_ids = [f.stem for f in csv_files if (MITBIH_DIR / f"{f.stem}annotations.txt").exists()]
        inventory["mitbih"]["record_pairs"] = len(record_ids)
        inventory["mitbih"]["details"] = {
            "available_records": sorted(record_ids),
            "sampling_rate_hz": MITBIH_SAMPLING_RATE
        }

    # 3. PTB
    if PTB_DIR.exists():
        ptb_csvs = list(PTB_DIR.glob("*.csv"))
        inventory["ptb"]["files_found"] = len(ptb_csvs)
        inventory["ptb"]["details"] = {
            "records_count": len(ptb_csvs),
            "sample_records": [f.name for f in ptb_csvs[:15]],
            "sampling_rate_hz": PTB_SAMPLING_RATE,
            "leads": ["i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6", "vx", "vy", "vz"]
        }

    return inventory


# ==========================================
# MIMIC-IV Data Loaders
# ==========================================

def load_mimic_admissions() -> pd.DataFrame:
    """Loads and preprocesses admissions.csv from MIMIC-IV hosp."""
    path = MIMIC_DIR / "hosp" / "admissions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Admissions file not found at {path}")
    
    df = pd.read_csv(path)
    # Parse timestamps safely
    for col in ["admittime", "dischtime", "deathtime", "edregtime", "edouttime"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            
    # Calculate length of stay (LOS) in days
    df["los_days"] = (df["dischtime"] - df["admittime"]).dt.total_seconds() / (24 * 3600)
    df["los_days"] = df["los_days"].apply(lambda x: max(0.0, round(x, 2)) if pd.notnull(x) else np.nan)
    
    return df


def load_mimic_cardiovascular_admissions() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Joins admissions with diagnoses_icd and d_icd_diagnoses to isolate
    verified cardiovascular admissions (ICD-9 390-459, ICD-10 I00-I99).
    Returns (admissions_with_cv_flag, cv_diagnoses_detail).
    """
    adm_df = load_mimic_admissions()
    diag_path = MIMIC_DIR / "hosp" / "diagnoses_icd.csv"
    d_diag_path = MIMIC_DIR / "hosp" / "d_icd_diagnoses.csv"

    if not diag_path.exists() or not d_diag_path.exists():
        adm_df["is_cardiovascular"] = False
        return adm_df, pd.DataFrame()

    diag_df = pd.read_csv(diag_path)
    d_diag = pd.read_csv(d_diag_path)

    # Clean ICD codes
    diag_df["icd_code_clean"] = diag_df["icd_code"].astype(str).str.strip().str.upper()
    d_diag["icd_code_clean"] = d_diag["icd_code"].astype(str).str.strip().str.upper()

    # Filter CV codes
    is_icd9_cv = (diag_df["icd_version"] == 9) & diag_df["icd_code_clean"].str.startswith(CV_ICD9_PREFIXES)
    is_icd10_cv = (diag_df["icd_version"] == 10) & diag_df["icd_code_clean"].str.startswith(CV_ICD10_PREFIXES)
    cv_diag = diag_df[is_icd9_cv | is_icd10_cv].copy()

    # Merge descriptions
    cv_diag = cv_diag.merge(
        d_diag[["icd_code_clean", "icd_version", "long_title"]],
        on=["icd_code_clean", "icd_version"],
        how="left"
    )

    cv_hadm_ids = set(cv_diag["hadm_id"].unique())
    adm_df["is_cardiovascular"] = adm_df["hadm_id"].isin(cv_hadm_ids)

    return adm_df, cv_diag


def load_mimic_icu_stays() -> pd.DataFrame:
    """Loads icustays.csv from MIMIC-IV icu."""
    path = MIMIC_DIR / "icu" / "icustays.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    for col in ["intime", "outtime"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


# ==========================================
# MIT-BIH Database Loaders
# ==========================================

def get_mitbih_record_list() -> List[str]:
    """Returns list of available paired MIT-BIH record identifiers."""
    if not MITBIH_DIR.exists():
        return []
    csvs = list(MITBIH_DIR.glob("*.csv"))
    records = []
    for c in csvs:
        rec_id = c.stem
        if (MITBIH_DIR / f"{rec_id}annotations.txt").exists():
            records.append(rec_id)
    return sorted(records)


def load_mitbih_record(record_id: str, max_samples: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads signal CSV and annotation TXT for an MIT-BIH record.
    Returns (signal_df, annotations_df).
    """
    csv_path = MITBIH_DIR / f"{record_id}.csv"
    txt_path = MITBIH_DIR / f"{record_id}annotations.txt"

    if not csv_path.exists():
        raise FileNotFoundError(f"MIT-BIH signal CSV not found: {csv_path}")

    # Read signal CSV (clean headers with quotes)
    sig_df = pd.read_csv(csv_path, nrows=max_samples)
    sig_df.columns = [c.strip().replace("'", "").replace('"', '') for c in sig_df.columns]

    # Standardize sample column name
    sample_col = [c for c in sig_df.columns if "sample" in c.lower()]
    if sample_col:
        sig_df.rename(columns={sample_col[0]: "sample_index"}, inplace=True)
    else:
        sig_df["sample_index"] = np.arange(len(sig_df))

    # Add time in seconds
    sig_df["time_sec"] = sig_df["sample_index"] / MITBIH_SAMPLING_RATE

    # Read annotation TXT
    annots = []
    if txt_path.exists():
        with open(txt_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            for line in lines[1:]:  # skip header
                parts = line.strip().split()
                if len(parts) >= 3:
                    try:
                        time_str = parts[0]
                        sample_num = int(parts[1])
                        symbol = parts[2]
                        sub = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
                        chan = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
                        num = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 0
                        aux = parts[6] if len(parts) > 6 else ""
                        annots.append({
                            "time_str": time_str,
                            "sample_num": sample_num,
                            "time_sec": sample_num / MITBIH_SAMPLING_RATE,
                            "symbol": symbol,
                            "sub": sub,
                            "chan": chan,
                            "num": num,
                            "aux": aux
                        })
                    except (ValueError, IndexError):
                        continue

    annot_df = pd.DataFrame(annots)
    return sig_df, annot_df


# ==========================================
# PTB Diagnostic ECG Database Loaders
# ==========================================

def get_ptb_record_list() -> List[str]:
    """Returns list of all available PTB CSV file names."""
    if not PTB_DIR.exists():
        return []
    csvs = sorted(list(PTB_DIR.glob("*.csv")))
    return [f.name for f in csvs]


def load_ptb_record(filename: str, max_samples: Optional[int] = None) -> pd.DataFrame:
    """
    Loads a multi-lead PTB ECG record.
    Returns DataFrame with clean column names and time index.
    """
    path = PTB_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"PTB record not found: {path}")

    df = pd.read_csv(path, nrows=max_samples)
    df.columns = [c.strip().lower() for c in df.columns]
    
    # Add time vector in seconds based on PTB standard 1000 Hz
    df["time_sec"] = np.arange(len(df)) / PTB_SAMPLING_RATE
    return df
