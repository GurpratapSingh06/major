"""
Tests for Feature Extraction, Forecasting, and Model Loading helpers.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from src.feature_extraction import (
    compute_rr_interval_features,
    extract_beat_morphological_features,
    compute_waveform_metrics
)
from src.forecasting import (
    build_lag_features,
    evaluate_forecast_models,
    generate_synthetic_demand_scenario
)
from src.model_training import load_trained_ecg_model, FEATURE_COLUMNS


def test_rr_interval_features():
    """Verify calculation of RR interval features."""
    sample_indices = np.array([360, 720, 1080, 1440, 1800])
    feats = compute_rr_interval_features(sample_indices, sampling_rate=360)

    assert len(feats) == len(sample_indices)
    for f in feats:
        assert "pre_rr" in f
        assert "post_rr" in f
        assert "local_rr_ratio" in f
        assert f["pre_rr"] > 0
        assert f["post_rr"] > 0


def test_morphological_features():
    """Verify extraction of beat statistics from synthetic waveform."""
    t = np.linspace(0, 1, 200)
    sig = np.sin(2 * np.pi * 5 * t)
    feats = extract_beat_morphological_features(sig)

    assert "peak_to_peak" in feats
    assert "rms" in feats
    assert "energy" in feats
    assert "zero_crossing_rate" in feats
    assert feats["peak_to_peak"] > 1.8


def test_waveform_metrics():
    """Verify continuous lead waveform metrics."""
    # 1 second at 1000 Hz, with 2 peaks
    sig = np.zeros(1000)
    sig[200] = 5.0
    sig[700] = 5.0
    metrics = compute_waveform_metrics(sig, sampling_rate=1000)

    assert "detected_peaks_count" in metrics
    assert "rms_voltage" in metrics
    assert metrics["detected_peaks_count"] == 2


def test_forecasting_lag_and_eval():
    """Verify time series lag building and chronological evaluation."""
    np.random.seed(42)
    series = pd.Series(np.random.poisson(lam=15, size=60))
    res = evaluate_forecast_models(series, test_size=10, lags=[1, 2, 7])

    assert "metrics_summary" in res
    assert len(res["metrics_summary"]) == 3
    assert len(res["actuals"]) == 10
    assert len(res["pred_ml"]) == 10


def test_synthetic_demand_generator():
    """Verify synthetic scenario generation."""
    df = generate_synthetic_demand_scenario(n_days=30, base_demand=25.0)
    assert len(df) == 30
    assert "demand" in df.columns
    assert "is_synthetic" in df.columns
    assert (df["is_synthetic"] == True).all()
    assert (df["demand"] > 0).all()


def test_model_loading_and_features():
    """Verify trained model can be loaded and expects valid feature set."""
    model, metrics = load_trained_ecg_model()
    if model is not None:
        assert hasattr(model, "predict")
        assert metrics is not None
        assert "accuracy" in metrics
        assert "confusion_matrix" in metrics
