"""
Page 3: Demand Forecasting.
Provides chronological forecasting on historical MIMIC-IV admissions
and transparent, reproducible synthetic demand scenarios for what-if stress testing.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_mimic_admissions, load_mimic_cardiovascular_admissions
from src.forecasting import evaluate_forecast_models, generate_synthetic_demand_scenario

st.set_page_config(page_title="Demand Forecasting | Hospital Admissions", page_icon="📊", layout="wide")

st.title("📊 Cardiovascular Hospital Demand Forecasting")
st.markdown(
    "Predictive modeling of inpatient admission volumes and acute patient surges. "
    "Compares machine learning models with moving-average baselines on strictly forward-looking chronological splits."
)

tab_real, tab_synthetic = st.tabs([
    "1. Historical MIMIC-IV Admissions Forecasting",
    "2. Synthetic Demand Scenario & What-If Stress Testing (Demo)"
])

# =====================================================================
# TAB 1: HISTORICAL MIMIC-IV ADMISSIONS
# =====================================================================
with tab_real:
    st.subheader("Historical Admissions Time Series (MIMIC-IV Demo)")
    
    st.warning(
        "**Historical Research Sample Notice:** "
        "MIMIC-IV Demo contains 275 admissions across 100 patients with dates shifted into future centuries. "
        "Due to sparse sampling over the multi-decade de-identified span, "
        "aggregating by month or quarter provides the appropriate longitudinal representation."
    )

    adm_df, cv_diag = load_mimic_cardiovascular_admissions()

    col_cfg1, col_cfg2 = st.columns([1, 2])
    with col_cfg1:
        freq_option = st.selectbox(
            "Aggregation Frequency:",
            ["Monthly ('M')", "Quarterly ('Q')", "Annual ('Y')"],
            index=0
        )
        freq_code = "M" if "Monthly" in freq_option else ("Q" if "Quarterly" in freq_option else "Y")
        
        cv_filter = st.checkbox("Cardiovascular Admissions Only", value=True)

    target_df = adm_df[adm_df["is_cardiovascular"] == True] if cv_filter else adm_df
    
    # Build time series
    ts_data = target_df.dropna(subset=["admittime"]).copy()
    ts_data["period"] = ts_data["admittime"].dt.to_period(freq_code)
    ts_series = ts_data.groupby("period").size()
    
    # Reindex to full regular period range
    if len(ts_series) > 0:
        full_idx = pd.period_range(start=ts_series.index.min(), end=ts_series.index.max(), freq=freq_code)
        ts_series = ts_series.reindex(full_idx, fill_value=0)
        ts_series.index = ts_series.index.to_timestamp()

    st.markdown(f"**Historical Observations ({len(ts_series)} periods from {ts_series.index.min().strftime('%Y-%m')} to {ts_series.index.max().strftime('%Y-%m')}):**")

    # Interactive plot of historical series
    fig_hist = px.line(
        x=ts_series.index,
        y=ts_series.values,
        labels={"x": "Time", "y": "Admissions Count"},
        title=f"Historical MIMIC-IV Admissions ({freq_option})"
    )
    fig_hist.update_traces(line=dict(color="#1e88e5", width=2))
    fig_hist.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_hist, use_container_width=True)

    # Evaluate chronological forecast models if sufficient points
    if len(ts_series) >= 20:
        st.subheader("Chronological Model Evaluation vs. Baselines")
        try:
            eval_results = evaluate_forecast_models(ts_series, test_size=min(12, int(len(ts_series) * 0.2)), lags=[1, 2])
            
            # Metrics comparison table
            st.markdown("##### Forward-Looking Out-of-Sample Performance Comparison")
            df_metrics = pd.DataFrame(eval_results["metrics_summary"])
            st.dataframe(df_metrics, use_container_width=True)

            # Plot actual vs predictions
            fig_pred = go.Figure()
            test_x = eval_results["test_dates"]
            fig_pred.add_trace(go.Scatter(x=test_x, y=eval_results["actuals"], mode="lines+markers", name="Actual Demand", line=dict(color="#000000", width=2)))
            fig_pred.add_trace(go.Scatter(x=test_x, y=eval_results["pred_naive"], mode="lines+markers", name="Naive Persistence", line=dict(dash="dot", color="#94a3b8")))
            fig_pred.add_trace(go.Scatter(x=test_x, y=eval_results["pred_ma"], mode="lines+markers", name="Moving Average", line=dict(dash="dash", color="#f59e0b")))
            fig_pred.add_trace(go.Scatter(x=test_x, y=eval_results["pred_ml"], mode="lines+markers", name="Autoregressive Ridge ML", line=dict(color="#2563eb", width=2)))

            fig_pred.update_layout(
                title="Forecast Models on Held-Out Chronological Window",
                xaxis_title="Evaluation Date",
                yaxis_title="Predicted Volume",
                height=350,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_pred, use_container_width=True)
        except Exception as e:
            st.info(f"Evaluation window could not be configured: {e}")
    else:
        st.info("Additional contiguous time points required for chronological multi-lag evaluation.")

# =====================================================================
# TAB 2: SYNTHETIC DEMAND SCENARIO & WHAT-IF STRESS TESTING
# =====================================================================
with tab_synthetic:
    st.subheader("Synthetic Demand Scenario & Acute Surge Stress-Testing")
    
    st.markdown("""
    <span class="badge-demo">SYNTHETIC DEMONSTRATION MODULE</span>
    <br><br>
    In real hospital operations, clinical leadership must simulate **acute stress surges** 
    (such as seasonal cardiovascular spikes, heatwaves, or respiratory epidemics) 
    to assess bed and staffing bottlenecks before they occur.
    """, unsafe_allow_html=True)

    sc_col1, sc_col2 = st.columns([1, 2])
    
    with sc_col1:
        st.markdown("##### Scenario Parameters")
        base_demand = st.slider("Base Daily Bed Demand:", min_value=15, max_value=60, value=35)
        weekly_amp = st.slider("Weekly Seasonality (Monday Surge Amplitude):", 0.0, 12.0, 6.0, step=0.5)
        trend_rate = st.slider("Underlying Trend (Beds / Day):", -0.1, 0.15, 0.04, step=0.01)
        
        st.markdown("##### Acute Stress Shock")
        enable_surge = st.checkbox("Introduce Acute Surge Shock (e.g. Winter Spike)", value=True)
        surge_mult = st.slider("Surge Multiplier:", 1.1, 1.8, 1.35, step=0.05) if enable_surge else 1.0
        surge_day = st.slider("Surge Start Day:", 10, 75, 60) if enable_surge else None
        
        seed = st.number_input("Random Seed (Reproducibility):", value=42)

    # Generate synthetic scenario
    syn_df = generate_synthetic_demand_scenario(
        n_days=90,
        base_demand=float(base_demand),
        trend_slope=trend_rate,
        weekly_amplitude=weekly_amp,
        surge_start_day=surge_day,
        surge_multiplier=surge_mult,
        seed=int(seed)
    )

    with sc_col2:
        fig_syn = go.Figure()
        fig_syn.add_trace(go.Scatter(
            x=syn_df["date"],
            y=syn_df["demand"],
            mode="lines+markers",
            name="Simulated Daily Bed Demand",
            line=dict(color="#dc2626", width=2)
        ))
        fig_syn.add_trace(go.Scatter(
            x=syn_df["date"],
            y=syn_df["baseline_expected"],
            mode="lines",
            name="Underlying Seasonal Baseline",
            line=dict(color="#475569", dash="dot")
        ))
        
        if enable_surge and surge_day:
            surge_date_start = syn_df["date"].iloc[surge_day]
            surge_date_end = syn_df["date"].iloc[min(len(syn_df)-1, surge_day + 14)]
            fig_syn.add_vrect(
                x0=surge_date_start, x1=surge_date_end,
                fillcolor="#fee2e2", opacity=0.4,
                layer="below", line_width=0,
                annotation_text="Surge Window", annotation_position="top left"
            )

        fig_syn.update_layout(
            title="90-Day Cardiovascular Bed Demand Scenario (Synthetic)",
            xaxis_title="Date",
            yaxis_title="Required Beds",
            height=380,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_syn, use_container_width=True)

        # Scenario KPI metrics
        peak_demand = int(syn_df["demand"].max())
        avg_demand = round(float(syn_df["demand"].mean()), 1)
        p95_demand = int(np.percentile(syn_df["demand"], 95))

        k1, k2, k3 = st.columns(3)
        k1.metric("Simulated Average Demand", f"{avg_demand} beds")
        k2.metric("Peak Surge Demand", f"{peak_demand} beds", f"+{round((peak_demand-avg_demand)/avg_demand*100, 1)}%")
        k3.metric("95th Percentile Capacity", f"{p95_demand} beds")

        # Action: Export to Resource Optimizer
        st.markdown("---")
        st.markdown("##### Connect Forecast to Resource Strategy Optimizer")
        st.caption("Push this projected peak demand directly into the mathematical optimizer to determine optimal bed and staff reallocations.")

        if st.button("Apply Peak Demand to Resource Optimizer ➡️", type="primary"):
            # Update session state for optimizer
            st.session_state["surge_demand_value"] = peak_demand
            st.session_state["surge_source"] = "Synthetic 90-Day Simulation (Peak)"
            st.success(f"Projected peak demand ({peak_demand} beds) exported to Resource Optimizer! Navigate to Page 4 in the sidebar.")
