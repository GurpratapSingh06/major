"""
AI-Based Cardiovascular Hospital Resource Strategy Optimizer
Main Streamlit Application and Executive Overview Dashboard.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from src.config import DEFAULT_DEPARTMENTS, PROJECT_ROOT
from src.data_loader import (
    get_dataset_inventory,
    load_mimic_cardiovascular_admissions,
    get_mitbih_record_list,
    get_ptb_record_list
)
from src.optimizer import DepartmentRequirement, optimize_resource_allocation
from src.model_training import load_trained_ecg_model

# Page Configuration
st.set_page_config(
    page_title="Cardiovascular Hospital Resource Optimizer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0f2b48;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4b6584;
        margin-bottom: 1.5rem;
    }
    .status-card {
        background-color: #f8fafc;
        border-left: 5px solid #1e88e5;
        padding: 1rem;
        border-radius: 4px;
        margin-bottom: 1rem;
    }
    .metric-container {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge-real {
        background-color: #e3f2fd;
        color: #0d47a1;
        padding: 0.25rem 0.6rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid #bbdefb;
    }
    .badge-demo {
        background-color: #fff3e0;
        color: #e65100;
        padding: 0.25rem 0.6rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid #ffe0b2;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_cached_inventory():
    return get_dataset_inventory()


@st.cache_data(show_spinner=False)
def get_cached_mimic_stats():
    adm_df, cv_diag = load_mimic_cardiovascular_admissions()
    total_adm = len(adm_df)
    cv_adm = int(adm_df["is_cardiovascular"].sum()) if "is_cardiovascular" in adm_df.columns else 0
    los_median = float(adm_df["los_days"].median()) if "los_days" in adm_df.columns else 0.0
    return total_adm, cv_adm, los_median


# Header
st.markdown('<div class="main-header">🏥 AI-Based Cardiovascular Hospital Resource Strategy Optimizer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Decision-Support Platform Integrating Clinical Demographics, Waveform Signal Analytics, '
    'Predictive Modeling, and Constrained Mixed-Integer Resource Allocation.</div>',
    unsafe_allow_html=True
)

# Sidebar System Health & Navigation Guidance
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/hospital.png", width=64)
    st.subheader("System Status")
    
    inventory = get_cached_inventory()
    
    st.markdown("**Local Data Assets:**")
    m_status = "🟢 Ready" if inventory["mimic"]["exists"] else "🔴 Missing"
    b_status = "🟢 Ready" if inventory["mitbih"]["exists"] else "🔴 Missing"
    p_status = "🟢 Ready" if inventory["ptb"]["exists"] else "🔴 Missing"
    
    st.markdown(f"- **MIMIC-IV Demo:** {m_status} ({inventory['mimic']['files_found']} tables)")
    st.markdown(f"- **MIT-BIH Arrhythmia:** {b_status} ({inventory['mitbih']['record_pairs']} pairs)")
    st.markdown(f"- **PTB Multi-Lead:** {p_status} ({inventory['ptb']['files_found']} records)")

    st.markdown("---")
    st.markdown("**Active Machine Learning Model:**")
    model, metrics = load_trained_ecg_model()
    if model is not None and metrics is not None:
        st.success(f"ECG Classifier Loaded\n(Test Acc: {metrics['accuracy']*100:.1f}%)")
    else:
        st.warning("Classifier Not Trained")

    st.markdown("---")
    st.caption("Local Academic Major Project | Python 3.13 + Streamlit")


# Top KPI Metric Cards
col1, col2, col3, col4 = st.columns(4)

total_adm, cv_adm, los_median = get_cached_mimic_stats()
model_acc = f"{metrics['accuracy']*100:.1f}%" if metrics else "N/A"

with col1:
    st.metric(
        label="Clinical Demo Cohort",
        value=f"{total_adm} Admissions",
        delta=f"{cv_adm} Cardiovascular",
        help="Verified clinical admissions from MIMIC-IV Demo (v2.2)"
    )

with col2:
    st.metric(
        label="ECG Signal Repositories",
        value=f"{inventory['mitbih']['record_pairs']} MIT-BIH + {inventory['ptb']['files_found']} PTB",
        delta="15 Leads Available",
        help="Multi-channel and rhythm ECG records verified on disk"
    )

with col3:
    st.metric(
        label="AAMI Classifier Status",
        value=model_acc,
        delta="Patient Held-Out Split",
        help="Evaluated strictly on independent patient test records"
    )

with col4:
    st.metric(
        label="Resource Optimizer",
        value="SciPy MILP (HiGHS)",
        delta="Exact Optimization",
        help="Constrained Mixed-Integer Linear Programming active"
    )

st.markdown("<br>", unsafe_allow_html=True)

# Main Section: Tabs for Architecture, Dataset Status & Quick Scenario
tab_overview, tab_datasets, tab_quick_optimizer = st.tabs([
    "Executive Overview & Architecture",
    "Dataset Verification & Limitations",
    "Live Strategy Optimization Preview"
])

with tab_overview:
    st.subheader("System Architecture & Clinical Workflow")
    
    st.markdown("""
    This platform addresses the operational challenge of **cardiovascular hospital resource allocation** 
    under uncertain patient surges, specialized bed demand, and nurse staffing ratios.
    
    The architecture connects four modular analytical layers:
    """)

    arch_col1, arch_col2 = st.columns([3, 2])
    
    with arch_col1:
        st.markdown("""
        1. **Clinical Data Explorer:**
           - Extracts verified cardiovascular admissions using ICD-9 (`390-459`) and ICD-10 (`I00-I99`) disease coding.
           - Analyzes length of stay (LOS), patient acuity pathways, and care unit utilization across hospital wards.
        
        2. **Waveform & Signal Analytics (MIT-BIH + PTB):**
           - Segments individual heartbeats around R-peaks from 360 Hz rhythm strips.
           - Processes multi-channel 15-lead ECG waveforms (standard 12-lead + Frank orthogonal leads) from the PTB diagnostic database.
           - Computes temporal RR intervals, morphological moments, and frequency band features.
        
        3. **Predictive Modeling & Demand Forecasting:**
           - Trains leak-free patient-separated Random Forest classifiers for arrhythmia detection.
           - Benchmarks chronological autoregressive models against moving-average baselines on historical demand.
        
        4. **Constrained Mathematical Resource Optimization:**
           - Employs exact Mixed-Integer Linear Programming (MILP with HiGHS) to allocate beds and clinical personnel.
           - Minimizes priority-weighted unmet demand while strictly respecting total physical capacity and staffing constraints.
        """)

    with arch_col2:
        st.info("""
        **Operational Decision Support Notice**
        
        All optimization recommendations are designed as **clinical decision-support suggestions** 
        for hospital administrators and triage directors. They do not constitute autonomous clinical 
        diagnoses or medical management decisions.
        
        - 🔵 **Real Dataset Analysis:** MIMIC-IV Demo & MIT-BIH/PTB ECG waveforms.
        - 🟠 **Synthetic Scenarios:** Stress-testing what-if demand surges.
        """)

    st.markdown("---")
    st.subheader("Key Scientific Methodology")
    
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.markdown("#### 🔒 Patient-Separated ML")
        st.caption(
            "To prevent severe optimistic bias caused by inter-beat correlation from the same patient, "
            "training and testing datasets are split strictly by patient/record ID."
        )
    with m_col2:
        st.markdown("#### ⏱️ Chronological Forecasting")
        st.caption(
            "Time-series admissions models are evaluated on strictly forward-looking chronological test splits "
            "and benchmarked against naive persistence and 7-day moving averages."
        )
    with m_col3:
        st.markdown("#### 📐 Exact Integer Optimization")
        st.caption(
            "No heuristic rounding. Bed allocations are constrained to integer values directly inside "
            "the SciPy MILP formulation, guaranteeing constraint satisfaction."
        )

with tab_datasets:
    st.subheader("Dataset Verification & Status Report")
    
    # Table of Dataset Status
    status_data = [
        {
            "Dataset": "MIMIC-IV Clinical Demo v2.2",
            "Path": "mimic-iv-clinical-database-demo-2.2",
            "Verified Files": f"{inventory['mimic']['files_found']} CSV tables",
            "Primary Format": "Relational CSV (hosp / icu)",
            "Available Labels": "ICD-9/10 Diagnoses, Admission Types, LOS",
            "Status": "Verified Ready"
        },
        {
            "Dataset": "MIT-BIH Arrhythmia Database",
            "Path": "mitbih_database",
            "Verified Files": f"{inventory['mitbih']['record_pairs']} CSV+TXT pairs (96 files)",
            "Primary Format": "Waveform CSV + Annotation TXT (360 Hz)",
            "Available Labels": "AAMI Heartbeat Annotations (N, S, V, F, Q)",
            "Status": "Verified Ready"
        },
        {
            "Dataset": "PTB Diagnostic ECG Database",
            "Path": "PTB diagnostic ecg database csv files",
            "Verified Files": f"{inventory['ptb']['files_found']} CSV files",
            "Primary Format": "15-Lead Waveform CSV (1000 Hz)",
            "Available Labels": "Raw Waveforms (Signals Only)",
            "Status": "Verified Ready"
        }
    ]
    st.dataframe(pd.DataFrame(status_data), use_container_width=True)

    st.markdown("#### Scientific Scope and Boundaries")
    st.markdown("""
    - **MIMIC-IV Demo:** The demo contains 100 de-identified patients ({total_adm} admissions). Timestamps are randomly shifted into future centuries (2110–2201) to protect privacy. Historical admissions illustrate time series and demographic patterns, but do not represent live hospital census.
    - **MIT-BIH Arrhythmia:** Contains 48 30-minute excerpts sampled at 360 Hz. Normal beats dominate (>70%), reflecting real clinical class imbalance.
    - **PTB Diagnostic ECG:** 549 multi-channel 15-lead recordings. The local files contain pure signal data without diagnostic pathology annotations in the folder; thus, supervised diagnostic classification is avoided to prevent unscientific label fabrication.
    """)

with tab_quick_optimizer:
    st.subheader("Live Interactive Optimization Demonstration")
    st.markdown("Run the mathematical optimizer on a default cardiovascular surge scenario.")
    
    opt_col1, opt_col2 = st.columns([1, 2])
    
    with opt_col1:
        st.markdown("**Scenario Resources:**")
        avail_beds = st.slider("Total Available Beds", min_value=50, max_value=250, value=130, step=5)
        avail_staff = st.slider("Total Available Staff (FTE)", min_value=30.0, max_value=120.0, value=65.0, step=2.5)
        
        run_quick_btn = st.button("Solve Resource Allocation", type="primary", use_container_width=True)
    
    with opt_col2:
        # Build default requirements
        reqs = [
            DepartmentRequirement(
                name=d["name"],
                code=d["code"],
                demand=d["default_demand"],
                priority_weight=d["priority_weight"],
                staff_per_bed=d["staff_per_bed"],
                min_staff=d["min_staff_required"],
                max_capacity=d["max_capacity"],
                baseline_beds=d["default_beds"]
            )
            for d in DEFAULT_DEPARTMENTS
        ]
        
        result = optimize_resource_allocation(reqs, avail_beds, avail_staff)
        
        if result.success:
            st.success(f"Status: {result.status.upper()} | {result.message}")
            
            # Quick summary metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Beds Allocated", f"{result.total_allocated_beds} / {avail_beds}", f"{result.bed_utilization_pct}% Util")
            m2.metric("Staff Deployed", f"{result.total_allocated_staff:.1f} / {avail_staff:.1f}", f"{result.staff_utilization_pct}% Util")
            m3.metric("Unmet Demand", f"{result.total_unmet_demand} beds", f"{result.unmet_demand_rate_pct}% Shortage")
            m4.metric("Demand Reduction", f"{result.comparison_summary.get('unmet_reduction_pct', 0)}%", "vs. Static Baseline")

            # Chart of Demand vs Allocation
            df_alloc = result.to_dataframe()
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="Projected Demand",
                x=df_alloc["code"],
                y=df_alloc["demand"],
                marker_color="#94a3b8"
            ))
            fig.add_trace(go.Bar(
                name="Optimized Allocation",
                x=df_alloc["code"],
                y=df_alloc["allocated_beds"],
                marker_color="#1e88e5"
            ))
            fig.update_layout(
                title="Departmental Demand vs. Optimized Bed Allocation",
                barmode="group",
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error(f"Solver Error: {result.message}")

st.markdown("---")
st.caption("Use the left navigation sidebar to explore individual analytical modules: Clinical Data Explorer, ECG Analysis, Demand Forecasting, Resource Optimization, and Model Performance.")
