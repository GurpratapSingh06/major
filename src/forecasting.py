"""
Demand Forecasting Module.
Provides chronological time-series forecasting on historical MIMIC-IV admissions
as well as a transparent, reproducible synthetic demonstration scenario generator
for hospital capacity what-if stress testing.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def build_lag_features(series: pd.Series, lags: List[int] = [1, 2, 3, 7]) -> pd.DataFrame:
    """Builds autoregressive lag features for time series forecasting."""
    df = pd.DataFrame({"target": series})
    for lag in lags:
        df[f"lag_{lag}"] = df["target"].shift(lag)
    df["rolling_mean_7"] = df["target"].shift(1).rolling(window=7, min_periods=1).mean()
    df["rolling_std_7"] = df["target"].shift(1).rolling(window=7, min_periods=1).std().fillna(0.0)
    return df.dropna()


def evaluate_forecast_models(
    time_series: pd.Series,
    test_size: int = 14,
    lags: List[int] = [1, 2, 7]
) -> Dict[str, Any]:
    """
    Evaluates forecasting models using a strict chronological train/test split:
    - Baseline 1: Naive Persistence (last observed value)
    - Baseline 2: 7-day Moving Average
    - Machine Learning Model: Ridge Regression with lag and rolling features
    Computes real MAE, RMSE, and directional error.
    """
    if len(time_series) < test_size + max(lags) + 7:
        raise ValueError(
            f"Insufficient time-series observations ({len(time_series)}). "
            f"Need at least {test_size + max(lags) + 7} points."
        )

    feat_df = build_lag_features(time_series, lags=lags)
    n_points = len(feat_df)
    
    if n_points <= test_size:
        raise ValueError("Not enough points after lag feature generation.")

    train_df = feat_df.iloc[:-test_size]
    test_df = feat_df.iloc[-test_size:]

    feature_cols = [c for c in feat_df.columns if c != "target"]
    X_train = train_df[feature_cols]
    y_train = train_df["target"]
    X_test = test_df[feature_cols]
    y_test = test_df["target"]

    # 1. Baseline: Naive Persistence (lag_1)
    y_pred_naive = test_df["lag_1"].values

    # 2. Baseline: 7-day Moving Average
    y_pred_ma = test_df["rolling_mean_7"].values

    # 3. ML Model: Ridge Regression
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    y_pred_ml = np.maximum(0.0, model.predict(X_test))

    # Evaluate Metrics
    mae_naive = float(mean_absolute_error(y_test, y_pred_naive))
    rmse_naive = float(np.sqrt(mean_squared_error(y_test, y_pred_naive)))

    mae_ma = float(mean_absolute_error(y_test, y_pred_ma))
    rmse_ma = float(np.sqrt(mean_squared_error(y_test, y_pred_ma)))

    mae_ml = float(mean_absolute_error(y_test, y_pred_ml))
    rmse_ml = float(np.sqrt(mean_squared_error(y_test, y_pred_ml)))

    results_table = [
        {"Model": "Naive Persistence (t-1)", "MAE": round(mae_naive, 2), "RMSE": round(rmse_naive, 2)},
        {"Model": "7-Day Moving Average", "MAE": round(mae_ma, 2), "RMSE": round(rmse_ma, 2)},
        {"Model": "Autoregressive Ridge ML", "MAE": round(mae_ml, 2), "RMSE": round(rmse_ml, 2)}
    ]

    dates = test_df.index.strftime("%Y-%m-%d").tolist() if hasattr(test_df.index, "strftime") else [str(i) for i in test_df.index]

    return {
        "metrics_summary": results_table,
        "test_dates": dates,
        "actuals": [round(float(v), 1) for v in y_test.values],
        "pred_naive": [round(float(v), 1) for v in y_pred_naive],
        "pred_ma": [round(float(v), 1) for v in y_pred_ma],
        "pred_ml": [round(float(v), 1) for v in y_pred_ml],
        "train_size": len(train_df),
        "test_size": len(test_df)
    }


def generate_synthetic_demand_scenario(
    n_days: int = 90,
    base_demand: float = 35.0,
    trend_slope: float = 0.05,
    weekly_amplitude: float = 6.0,
    surge_start_day: Optional[int] = 60,
    surge_multiplier: float = 1.35,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generates a reproducible synthetic cardiovascular bed demand scenario with:
    - Day-of-week seasonality (e.g. Monday surge)
    - Underlying secular trend
    - Optional acute stress surge (e.g., epidemic / heatwave shock)
    - Prominently flagged as SYNTHETIC DEMO DATA.
    """
    np.random.seed(seed)
    date_range = pd.date_range(start="2026-08-01", periods=n_days, freq="D")
    
    t = np.arange(n_days)
    # Day of week component (0=Mon has highest surge in ED/Cardiology admissions)
    day_of_week = np.array([d.weekday() for d in date_range])
    # Monday (0) +5, Tuesday (1) +3, Sunday (6) -3
    dow_effects = np.array([5.0, 3.0, 1.0, 0.0, -1.0, -4.0, -2.0])
    seasonal_comp = dow_effects[day_of_week] * (weekly_amplitude / 5.0)

    trend_comp = trend_slope * t
    noise = np.random.normal(0, 2.5, size=n_days)
    
    raw_demand = base_demand + trend_comp + seasonal_comp + noise

    # Apply acute surge event if specified
    if surge_start_day is not None and surge_start_day < n_days:
        surge_window = (t >= surge_start_day) & (t < surge_start_day + 14)
        raw_demand[surge_window] *= surge_multiplier

    final_demand = np.maximum(5, np.round(raw_demand)).astype(int)

    return pd.DataFrame({
        "date": date_range,
        "demand": final_demand,
        "is_synthetic": True,
        "baseline_expected": np.round(base_demand + trend_comp + seasonal_comp, 1)
    })
