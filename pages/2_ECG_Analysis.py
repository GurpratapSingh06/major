"""
Page 2: ECG Waveform & Arrhythmia Analysis.
Supports MIT-BIH Arrhythmia Database (with beat annotations and model inference)
and PTB Diagnostic Database (high-fidelity 15-lead waveform visualization).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import (
    get_mitbih_record_list,
    load_mitbih_record,
    get_ptb_record_list,
    load_ptb_record
)
from src.ecg_analysis import segment_mitbih_beats, analyze_ptb_multilead
from src.model_training import load_trained_ecg_model, predict_heartbeat_arrhythmia

st.set_page_config(page_title="ECG Analysis | Waveforms & Arrhythmia", page_icon="📈", layout="wide")

st.title("📈 ECG Waveform & Arrhythmia Analysis")
st.markdown(
    "Explore digitized electrocardiogram signals from the **MIT-BIH Arrhythmia Database** (360 Hz) "
    "and the **PTB Diagnostic ECG Database** (15 leads, 1000 Hz). "
    "Features real-time peak detection, beat segmentation, morphological feature extraction, and ML classification."
)

st.warning(
    "**Clinical Research Boundary:** "
    "ECG signal analysis and model classifications displayed here are baseline algorithmic research demonstrations. "
    "They do not constitute automated medical diagnoses and must never replace clinical judgment by certified cardiologists."
)

dataset_choice = st.radio(
    "Select ECG Data Source:",
    ["MIT-BIH Arrhythmia Database (Rhythm & Arrhythmia Classification)",
     "PTB Diagnostic ECG Database (15-Lead Multi-Channel Waveforms)"],
    horizontal=True
)

st.markdown("---")

# =====================================================================
# SECTION 1: MIT-BIH ARRHYTHMIA DATABASE
# =====================================================================
if "MIT-BIH" in dataset_choice:
    mit_records = get_mitbih_record_list()
    
    if not mit_records:
        st.error("No compatible MIT-BIH records found in `mitbih_database/`.")
    else:
        ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 2])
        with ctrl1:
            selected_record = st.selectbox("Select MIT-BIH Record:", mit_records, index=0)
        with ctrl2:
            time_window = st.slider("Signal Window (Seconds):", min_value=2.0, max_value=15.0, value=6.0, step=1.0)
        with ctrl3:
            st.caption("Record format: Dual-lead continuous recording sampled at 360 Hz with physician-annotated R-peaks.")

        # Load record
        max_samples_to_load = int(max(30.0, time_window * 3) * 360)
        sig_df, annot_df = load_mitbih_record(selected_record, max_samples=max_samples_to_load)

        available_leads = [c for c in sig_df.columns if c not in ["sample_index", "time_sec"]]
        lead_col = st.selectbox("Select Display Lead:", available_leads, index=0)

        # Slice display window
        max_t = time_window
        window_sig = sig_df[sig_df["time_sec"] <= max_t].copy()
        window_annots = annot_df[annot_df["time_sec"] <= max_t].copy() if not annot_df.empty else pd.DataFrame()

        # Plot ECG waveform with peak annotations
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=window_sig["time_sec"],
            y=window_sig[lead_col],
            mode="lines",
            name=f"Lead {lead_col}",
            line=dict(color="#0284c7", width=1.5)
        ))

        # Add annotation markers if available
        if not window_annots.empty:
            # Map beat positions to amplitudes on lead
            annot_times = window_annots["time_sec"].values
            annot_symbols = window_annots["symbol"].values
            
            # Find closest signal amplitudes
            marker_y = []
            for t in annot_times:
                closest_idx = (np.abs(window_sig["time_sec"] - t)).argmin()
                marker_y.append(window_sig[lead_col].iloc[closest_idx])

            colors = ["#16a34a" if s == "N" else "#dc2626" for s in annot_symbols]
            
            fig.add_trace(go.Scatter(
                x=annot_times,
                y=marker_y,
                mode="markers+text",
                name="Annotated Peaks",
                marker=dict(size=10, color=colors, symbol="triangle-down"),
                text=annot_symbols,
                textposition="top center",
                hovertemplate="Time: %{x:.2f}s<br>Symbol: %{text}<extra></extra>"
            ))

        fig.update_layout(
            title=f"MIT-BIH Record #{selected_record} — Lead {lead_col} ({time_window}s Window @ 360 Hz)",
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude (mV / ADC units)",
            height=380,
            margin=dict(l=20, r=20, t=40, b=20),
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)

        # Beat Extraction and Model Inference Section
        st.subheader("Beat Segmentation & Arrhythmia Classification")
        
        tab_beats, tab_infer = st.tabs(["Extracted Beat Features", "Run Trained ML Arrhythmia Classifier"])
        
        # Segment beats for the loaded window
        beat_features = segment_mitbih_beats(sig_df, annot_df, lead_col=lead_col)

        with tab_beats:
            if beat_features.empty:
                st.info("No beats could be segmented within the record slice.")
            else:
                st.markdown(f"**Segmented {len(beat_features)} heartbeats from Record #{selected_record}:**")
                
                # Distribution of beat classes in record
                b_dist = beat_features["aami_label"].value_counts().reset_index()
                b_dist.columns = ["Beat Category", "Count"]
                
                bcol1, bcol2 = st.columns([1, 2])
                with bcol1:
                    st.dataframe(b_dist, use_container_width=True)
                with bcol2:
                    fig_dist = px.bar(
                        b_dist, x="Beat Category", y="Count",
                        color="Beat Category",
                        title=f"Annotated Beat Class Distribution (Record {selected_record})"
                    )
                    fig_dist.update_layout(height=240, margin=dict(l=20, r=20, t=30, b=10))
                    st.plotly_chart(fig_dist, use_container_width=True)

                st.markdown("##### Extracted Morphological & Temporal Features Table (Sample)")
                feat_preview_cols = [
                    "sample_num", "raw_symbol", "aami_label",
                    "pre_rr", "post_rr", "peak_to_peak", "rms", "energy", "skewness"
                ]
                st.dataframe(beat_features[feat_preview_cols].head(15), use_container_width=True)

        with tab_infer:
            model, metrics = load_trained_ecg_model()
            if model is None:
                st.error("Model artifact not found. Please train the model using `python scripts/train_models.py`.")
            else:
                st.success("Trained Leak-Free Random Forest Classifier Loaded (Trained on patient-separated partition).")
                
                if st.button("Run Real-Time Inference on Record Beats", type="primary"):
                    with st.spinner("Extracting features and generating predictions..."):
                        preds_df = predict_heartbeat_arrhythmia(model, beat_features)
                        
                        pred_counts = preds_df["predicted_label"].value_counts().reset_index()
                        pred_counts.columns = ["Prediction", "Count"]

                        mcol1, mcol2, mcol3 = st.columns(3)
                        total_b = len(preds_df)
                        norm_b = int((preds_df["predicted_arrhythmia"] == 0).sum())
                        arr_b = int((preds_df["predicted_arrhythmia"] == 1).sum())

                        mcol1.metric("Analyzed Beats", total_b)
                        mcol2.metric("Predicted Normal", norm_b, f"{round(norm_b/total_b*100, 1)}%")
                        mcol3.metric("Predicted Arrhythmia / Ectopic", arr_b, f"{round(arr_b/total_b*100, 1)}%")

                        st.markdown("##### Prediction Results Table (Individual Heartbeats)")
                        res_cols = [
                            "sample_num", "raw_symbol", "aami_label",
                            "predicted_label", "arrhythmia_probability",
                            "pre_rr", "post_rr", "peak_to_peak"
                        ]
                        valid_res_cols = [c for c in res_cols if c in preds_df.columns]
                        st.dataframe(preds_df[valid_res_cols].head(25), use_container_width=True)

# =====================================================================
# SECTION 2: PTB DIAGNOSTIC ECG DATABASE (15 LEADS)
# =====================================================================
else:
    ptb_records = get_ptb_record_list()
    
    if not ptb_records:
        st.error("No PTB CSV files found in `PTB diagnostic ecg database csv files/`.")
    else:
        st.info(
            "**PTB Database Scope:** "
            "PTB records contain 15 synchronously recorded signals: standard 12-lead (I, II, III, aVR, aVL, aVF, V1-V6) "
            "plus 3 Frank orthogonal leads (Vx, Vy, Vz) sampled at 1000 Hz. "
            "Waveform characteristics and heart rate dynamics are extracted without fabricating clinical diagnostic labels."
        )

        pcol1, pcol2 = st.columns([1, 2])
        with pcol1:
            sel_ptb_file = st.selectbox("Select PTB Record File:", ptb_records, index=0)
            ptb_duration = st.slider("Duration (Seconds):", min_value=2.0, max_value=10.0, value=5.0, step=0.5)

        # Load PTB record
        max_samples = int(ptb_duration * 1000)
        ptb_df = load_ptb_record(sel_ptb_file, max_samples=max_samples)

        available_ptb_leads = [c for c in ptb_df.columns if c != "time_sec"]

        with pcol2:
            default_sel = [l for l in ["i", "ii", "v1", "v5"] if l in available_ptb_leads]
            selected_leads = st.multiselect(
                "Select Leads to Display Simultaneously:",
                available_ptb_leads,
                default=default_sel
            )

        if not selected_leads:
            st.warning("Please select at least one lead to display.")
        else:
            ptb_analysis = analyze_ptb_multilead(ptb_df, selected_leads=selected_leads, max_duration_sec=ptb_duration)
            display_df = ptb_analysis["display_df"]

            # Multi-lead interactive Plotly chart
            fig_ptb = go.Figure()
            colors = px.colors.qualitative.Plotly
            for idx, lead in enumerate(selected_leads):
                fig_ptb.add_trace(go.Scatter(
                    x=display_df["time_sec"],
                    y=display_df[lead],
                    mode="lines",
                    name=f"Lead {lead.upper()}",
                    line=dict(width=1.3, color=colors[idx % len(colors)])
                ))

            fig_ptb.update_layout(
                title=f"PTB Multi-Lead ECG ({sel_ptb_file}) — {ptb_duration}s Window @ 1000 Hz",
                xaxis_title="Time (seconds)",
                yaxis_title="Amplitude (mV)",
                height=420,
                margin=dict(l=20, r=20, t=40, b=20),
                hovermode="x unified"
            )
            st.plotly_chart(fig_ptb, use_container_width=True)

            # Lead physiological metrics table
            st.subheader("Lead Physiological & Signal Quality Metrics")
            metrics_rows = []
            for lead, met in ptb_analysis["lead_metrics"].items():
                metrics_rows.append({
                    "Lead": lead.upper(),
                    "Estimated Heart Rate (BPM)": met["estimated_bpm"],
                    "Heart Rate Variability SDNN (ms)": met["sdnn_ms"],
                    "RMS Voltage (mV)": met["rms_voltage"],
                    "Peak-to-Peak Amplitude (mV)": met["peak_to_peak_voltage"],
                    "Detected R-Peaks": met["detected_peaks_count"]
                })
            
            st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True)
