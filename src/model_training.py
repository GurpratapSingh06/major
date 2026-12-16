"""
Machine Learning Training and Inference Pipeline.
Implements leak-free patient-split ECG heartbeat classification
using Scikit-learn pipelines with comprehensive validation metrics.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_recall_fscore_support, confusion_matrix, classification_report
)
import joblib

from src.config import MODELS_DIR, AAMI_CLASS_NAMES
from src.data_loader import load_mitbih_record
from src.ecg_analysis import segment_mitbih_beats

MODEL_PATH = MODELS_DIR / "mitbih_aami_classifier.joblib"
METRICS_PATH = MODELS_DIR / "mitbih_eval_results.json"

FEATURE_COLUMNS = [
    "pre_rr", "post_rr", "rr_diff", "local_rr_ratio",
    "amp_min", "amp_max", "peak_to_peak", "rms",
    "energy", "std_dev", "skewness", "kurtosis", "zero_crossing_rate"
]

# Standard patient-separated partition to prevent inter-patient beat leakage
DEFAULT_TRAIN_RECORDS = [
    "100", "101", "103", "105", "106", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119"
]
DEFAULT_TEST_RECORDS = [
    "102", "104", "107", "121", "122", "123", "124", "200", "201", "202"
]


def extract_dataset_from_records(
    record_ids: List[str],
    max_beats_per_record: int = 500
) -> pd.DataFrame:
    """
    Loads records and extracts feature matrices without inter-patient leakage.
    Limits beats per record to ensure balanced representation and rapid training.
    """
    records_data = []
    for rid in record_ids:
        try:
            sig_df, annot_df = load_mitbih_record(rid, max_samples=150000)
            if not sig_df.empty and not annot_df.empty:
                feats = segment_mitbih_beats(sig_df, annot_df)
                if not feats.empty:
                    feats["record_id"] = rid
                    if len(feats) > max_beats_per_record:
                        feats = feats.sample(n=max_beats_per_record, random_state=42)
                    records_data.append(feats)
        except Exception as e:
            print(f"Skipping record {rid} due to error: {e}")
            continue

    if not records_data:
        return pd.DataFrame()
        
    return pd.concat(records_data, ignore_index=True)


def train_ecg_arrhythmia_model(
    train_records: Optional[List[str]] = None,
    test_records: Optional[List[str]] = None,
    target_mode: str = "binary"  # 'binary' (Normal vs Arrhythmia) or 'multiclass' (AAMI 5-class)
) -> Dict[str, Any]:
    """
    Trains a leak-free Random Forest classifier on MIT-BIH extracted features.
    Evaluates strictly on held-out test patient records and saves model artifact.
    """
    if train_records is None:
        train_records = DEFAULT_TRAIN_RECORDS
    if test_records is None:
        test_records = DEFAULT_TEST_RECORDS

    print(f"Extracting training data from {len(train_records)} records...")
    df_train = extract_dataset_from_records(train_records, max_beats_per_record=400)
    
    print(f"Extracting held-out testing data from {len(test_records)} records...")
    df_test = extract_dataset_from_records(test_records, max_beats_per_record=300)

    if df_train.empty or df_test.empty:
        raise ValueError("Insufficient beat samples extracted for model training.")

    target_col = "is_arrhythmia" if target_mode == "binary" else "aami_class"
    
    X_train = df_train[FEATURE_COLUMNS].fillna(0.0)
    y_train = df_train[target_col]

    X_test = df_test[FEATURE_COLUMNS].fillna(0.0)
    y_test = df_test[target_col]

    # Model pipeline: StandardScaler + Balanced Random Forest
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_split=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("Fitting model pipeline...")
    pipeline.fit(X_train, y_train)

    # Held-out evaluation
    y_pred = pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    
    avg_mode = "binary" if target_mode == "binary" else "macro"
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average=avg_mode, zero_division=0
    )
    
    cm = confusion_matrix(y_test, y_pred)
    classes = sorted(list(np.unique(y_test)))
    class_labels = [("Arrhythmia" if c == 1 else "Normal") if target_mode == "binary" else c for c in classes]

    # Feature importance
    rf_model = pipeline.named_steps["classifier"]
    importances = {
        col: round(float(imp), 4)
        for col, imp in zip(FEATURE_COLUMNS, rf_model.feature_importances_)
    }
    sorted_importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    results = {
        "target_mode": target_mode,
        "train_records": train_records,
        "test_records": test_records,
        "train_samples": len(df_train),
        "test_samples": len(df_test),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "classes": class_labels,
        "feature_importances": sorted_importances,
        "model_type": "StandardScaler + RandomForestClassifier (class_weight='balanced')"
    }

    # Save model and metadata
    joblib.dump(pipeline, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Model saved to {MODEL_PATH}")
    print(f"Evaluation metrics saved to {METRICS_PATH}")
    print(f"Test Accuracy: {acc:.4f} | Balanced Accuracy: {bal_acc:.4f} | F1: {f1:.4f}")

    return results


def load_trained_ecg_model() -> Tuple[Optional[Pipeline], Optional[Dict[str, Any]]]:
    """Loads fitted pipeline and evaluation metrics if available."""
    if not MODEL_PATH.exists():
        return None, None
    try:
        model = joblib.load(MODEL_PATH)
        metrics = None
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        return model, metrics
    except Exception as e:
        print(f"Error loading trained model: {e}")
        return None, None


def predict_heartbeat_arrhythmia(model: Pipeline, beat_features_df: pd.DataFrame) -> pd.DataFrame:
    """Predicts arrhythmia status for a table of extracted beat features."""
    if beat_features_df.empty or model is None:
        return beat_features_df

    X = beat_features_df[FEATURE_COLUMNS].fillna(0.0)
    preds = model.predict(X)
    
    out_df = beat_features_df.copy()
    out_df["predicted_arrhythmia"] = preds
    out_df["predicted_label"] = np.where(preds == 1, "Arrhythmia / Ectopic", "Normal")
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        # Probability of arrhythmia (class 1)
        if probs.shape[1] > 1:
            out_df["arrhythmia_probability"] = np.round(probs[:, 1], 4)
            
    return out_df
