"""
MIMIC-IV Clinical Data Analysis Module.
Extracts verified cardiovascular admissions, length of stay metrics,
diagnostic distributions, and de-identified aggregate clinical statistics.
"""

from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np


def analyze_mimic_cardiovascular(adm_df: pd.DataFrame, cv_diag: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes rigorous aggregate clinical metrics for MIMIC-IV admissions
    with specific focus on verified cardiovascular cohorts.
    """
    total_admissions = len(adm_df)
    total_subjects = adm_df["subject_id"].nunique() if "subject_id" in adm_df.columns else 0
    
    cv_admissions = int(adm_df["is_cardiovascular"].sum()) if "is_cardiovascular" in adm_df.columns else 0
    cv_pct = round((cv_admissions / total_admissions * 100.0), 1) if total_admissions > 0 else 0.0

    # Length of stay (overall vs CV)
    los_overall_median = round(float(adm_df["los_days"].median()), 2) if "los_days" in adm_df.columns and not adm_df["los_days"].isna().all() else 0.0
    los_overall_mean = round(float(adm_df["los_days"].mean()), 2) if "los_days" in adm_df.columns and not adm_df["los_days"].isna().all() else 0.0
    
    cv_sub = adm_df[adm_df["is_cardiovascular"] == True] if "is_cardiovascular" in adm_df.columns else pd.DataFrame()
    los_cv_median = round(float(cv_sub["los_days"].median()), 2) if len(cv_sub) > 0 and not cv_sub["los_days"].isna().all() else 0.0
    los_cv_mean = round(float(cv_sub["los_days"].mean()), 2) if len(cv_sub) > 0 and not cv_sub["los_days"].isna().all() else 0.0

    # Admission types breakdown
    adm_types = adm_df["admission_type"].value_counts().to_dict() if "admission_type" in adm_df.columns else {}

    # Top cardiovascular diagnoses
    top_cv_diagnoses = []
    if not cv_diag.empty and "long_title" in cv_diag.columns:
        counts = cv_diag.groupby(["icd_code_clean", "long_title"]).size().reset_index(name="count")
        counts = counts.sort_values(by="count", ascending=False).head(10)
        for _, row in counts.iterrows():
            top_cv_diagnoses.append({
                "icd_code": str(row["icd_code_clean"]),
                "description": str(row["long_title"]),
                "frequency": int(row["count"])
            })

    # Mortality in hospital
    mortality_overall = int(adm_df["hospital_expire_flag"].sum()) if "hospital_expire_flag" in adm_df.columns else 0
    mortality_cv = int(cv_sub["hospital_expire_flag"].sum()) if len(cv_sub) > 0 and "hospital_expire_flag" in cv_sub.columns else 0

    return {
        "total_admissions": total_admissions,
        "total_subjects": total_subjects,
        "cv_admissions": cv_admissions,
        "cv_admissions_pct": cv_pct,
        "los_overall_median": los_overall_median,
        "los_overall_mean": los_overall_mean,
        "los_cv_median": los_cv_median,
        "los_cv_mean": los_cv_mean,
        "admission_types": adm_types,
        "top_cv_diagnoses": top_cv_diagnoses,
        "mortality_overall": mortality_overall,
        "mortality_cv": mortality_cv
    }


def aggregate_admissions_timeline(adm_df: pd.DataFrame, freq: str = "Y") -> pd.DataFrame:
    """
    Aggregates historical admissions over time.
    Due to research de-identification timestamp shifts in MIMIC-IV Demo,
    yearly or quarterly aggregation provides a stable descriptive representation.
    """
    if "admittime" not in adm_df.columns or adm_df["admittime"].isna().all():
        return pd.DataFrame()

    df = adm_df.dropna(subset=["admittime"]).copy()
    df["period"] = df["admittime"].dt.to_period(freq).astype(str)
    
    grouped = df.groupby(["period", "is_cardiovascular"]).size().unstack(fill_value=0)
    grouped.columns = ["Other Admissions", "Cardiovascular Admissions"] if False in grouped.columns and True in grouped.columns else [str(c) for c in grouped.columns]
    grouped["Total Admissions"] = grouped.sum(axis=1)
    
    return grouped.reset_index()
