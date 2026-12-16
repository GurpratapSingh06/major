"""
ECG Signal Analysis Module.
Processes MIT-BIH Arrhythmia Database and PTB Diagnostic Database records:
- Beat segmentation around annotated R-peaks
- AAMI EC57 class mapping
- Multi-lead waveform processing and physiological feature analysis
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd

from src.config import AAMI_CLASSES, AAMI_CLASS_NAMES, MITBIH_SAMPLING_RATE, PTB_SAMPLING_RATE
from src.feature_extraction import (
    compute_rr_interval_features,
    extract_beat_morphological_features,
    compute_waveform_metrics
)


def map_symbol_to_aami(symbol: str) -> Optional[str]:
    """Maps an MIT-BIH annotation symbol to the standard AAMI 5-class category."""
    for category, symbols in AAMI_CLASSES.items():
        if symbol in symbols:
            return category
    return None


def segment_mitbih_beats(
    sig_df: pd.DataFrame,
    annot_df: pd.DataFrame,
    lead_col: Optional[str] = None,
    window_before: int = 90,   # 90 samples ~ 250 ms before peak at 360 Hz
    window_after: int = 110    # 110 samples ~ 305 ms after peak at 360 Hz
) -> pd.DataFrame:
    """
    Extracts individual heartbeat segments around annotated peaks and computes
    temporal and morphological features.
    """
    if annot_df.empty or sig_df.empty:
        return pd.DataFrame()

    # Determine primary lead column (default MLII or first non-sample/time col)
    if lead_col is None or lead_col not in sig_df.columns:
        candidates = [c for c in sig_df.columns if c not in ["sample_index", "time_sec"]]
        lead_col = "MLII" if "MLII" in candidates else (candidates[0] if candidates else None)

    if lead_col is None:
        return pd.DataFrame()

    signal_vals = sig_df[lead_col].values
    total_samples = len(signal_vals)

    # Filter beat annotations that have valid AAMI mapping
    valid_annots = []
    for _, row in annot_df.iterrows():
        aami_cat = map_symbol_to_aami(str(row["symbol"]))
        if aami_cat is not None:
            sample_idx = int(row["sample_num"])
            # Ensure window is within signal bounds
            if sample_idx - window_before >= 0 and sample_idx + window_after < total_samples:
                valid_annots.append({
                    "sample_num": sample_idx,
                    "raw_symbol": str(row["symbol"]),
                    "aami_class": aami_cat,
                    "aami_label": AAMI_CLASS_NAMES.get(aami_cat, aami_cat),
                    "is_arrhythmia": int(aami_cat != "N")
                })

    if not valid_annots:
        return pd.DataFrame()

    annots_df = pd.DataFrame(valid_annots)
    
    # Compute RR intervals for the sequence of peaks
    peak_indices = annots_df["sample_num"].values
    rr_features = compute_rr_interval_features(peak_indices, sampling_rate=MITBIH_SAMPLING_RATE)

    beat_records = []
    for i, row in annots_df.iterrows():
        idx = int(row["sample_num"])
        segment = signal_vals[idx - window_before : idx + window_after]
        
        morph = extract_beat_morphological_features(segment)
        rr = rr_features[i] if i < len(rr_features) else {}

        record = {
            "sample_num": idx,
            "raw_symbol": row["raw_symbol"],
            "aami_class": row["aami_class"],
            "aami_label": row["aami_label"],
            "is_arrhythmia": row["is_arrhythmia"],
            "lead": lead_col,
            **rr,
            **morph
        }
        beat_records.append(record)

    return pd.DataFrame(beat_records)


def analyze_ptb_multilead(
    ptb_df: pd.DataFrame,
    selected_leads: Optional[List[str]] = None,
    max_duration_sec: float = 5.0
) -> Dict[str, Any]:
    """
    Analyzes multi-lead PTB waveforms:
    - Slices signal to requested display duration
    - Computes physiological lead statistics (RMS, BPM, SDNN)
    - Returns structured summary and sliced data for interactive visualization
    """
    if ptb_df.empty:
        return {"lead_metrics": {}, "display_df": pd.DataFrame()}

    # Available signal leads (excluding time_sec)
    all_leads = [c for c in ptb_df.columns if c != "time_sec"]
    if selected_leads is None:
        selected_leads = ["i", "ii", "v1", "v5"] if all(l in all_leads for l in ["i", "ii", "v1", "v5"]) else all_leads[:4]
    else:
        selected_leads = [l for l in selected_leads if l in all_leads]

    # Limit duration
    max_samples = int(max_duration_sec * PTB_SAMPLING_RATE)
    sliced_df = ptb_df.iloc[:max_samples].copy()

    lead_metrics = {}
    for lead in selected_leads:
        sig = sliced_df[lead].values
        metrics = compute_waveform_metrics(sig, sampling_rate=PTB_SAMPLING_RATE)
        lead_metrics[lead] = metrics

    return {
        "lead_metrics": lead_metrics,
        "selected_leads": selected_leads,
        "duration_sec": min(max_duration_sec, len(sliced_df) / PTB_SAMPLING_RATE),
        "total_samples": len(sliced_df),
        "display_df": sliced_df
    }
