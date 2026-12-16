"""
Page 1: Clinical Data Explorer.
Explores MIMIC-IV Clinical Demo v2.2 with verified cardiovascular cohort extraction,
length-of-stay distributions, and de-identified aggregate clinical statistics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import (
    load_mimic_admissions,
    load_mimic_cardiovascular_admissions,
    load_mimic_icu_stays
)
from src.mimic_analysis import analyze_mimic_cardiovascular, aggregate_admissions_timeline

st.set_page_config(page_title="Clinical Data Explorer | MIMIC-IV", page_icon="📋", layout="wide")

st.title("📋 Clinical Data Explorer (MIMIC-IV Demo)")
st.markdown(
    "Interactive exploration of electronic health records from the MIMIC-IV Clinical Database Demo (v2.2), "
    "focusing on verified cardiovascular cohorts, length of stay, and inpatient pathways."
)

# Research Notice Alert
st.info(
    "**MIMIC-IV Demo Research Notice:** "
    "Data consists of a de-identified sample of 100 subjects. "
    "All timestamps have been randomly shifted into future centuries (2110–2201) to protect subject confidentiality. "
    "Analyses represent research sample statistics and must not be interpreted as live hospital census data."
)

@st.cache_data(show_spinner="Loading MIMIC-IV clinical tables...")
def load_all_mimic():
    adm_df, cv_diag = load_mimic_cardiovascular_admissions()
    icu_df = load_mimic_icu_stays()
    metrics = analyze_mimic_cardiovascular(adm_df, cv_diag)
    return adm_df, cv_diag, icu_df, metrics

adm_df, cv_diag, icu_df, metrics = load_all_mimic()

# Top Metrics Row
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("Total Admissions", f"{metrics['total_admissions']}")
with kpi2:
    st.metric(
        "Cardiovascular Admissions",
        f"{metrics['cv_admissions']}",
        f"{metrics['cv_admissions_pct']}% of Total"
    )
with kpi3:
    st.metric(
        "Median LOS (All)",
        f"{metrics['los_overall_median']} days",
        help="Overall Length of Stay in hospital"
    )
with kpi4:
    st.metric(
        "Median LOS (Cardiovascular)",
        f"{metrics['los_cv_median']} days",
        delta=f"{round(metrics['los_cv_median'] - metrics['los_overall_median'], 2)} days vs Overall",
        help="Length of Stay specifically for cardiovascular cohort"
    )

st.markdown("---")

# Filter Controls
st.subheader("Cohort Analysis & Diagnostic Profiling")

col_filter, col_view = st.columns([1, 3])

with col_filter:
    st.markdown("##### Filter Options")
    cv_only = st.checkbox("Filter Cardiovascular Cohort Only", value=False)
    
    available_adm_types = ["All"] + sorted(list(adm_df["admission_type"].dropna().unique()))
    selected_adm_type = st.selectbox("Admission Type", available_adm_types)

    max_los = float(adm_df["los_days"].max()) if not adm_df["los_days"].isna().all() else 30.0
    los_range = st.slider("Filter by Length of Stay (Days)", 0.0, float(max_los), (0.0, float(min(30.0, max_los))))

# Apply filtering
filtered_df = adm_df.copy()
if cv_only:
    filtered_df = filtered_df[filtered_df["is_cardiovascular"] == True]
if selected_adm_type != "All":
    filtered_df = filtered_df[filtered_df["admission_type"] == selected_adm_type]
filtered_df = filtered_df[
    (filtered_df["los_days"] >= los_range[0]) & (filtered_df["los_days"] <= los_range[1])
]

with col_view:
    st.markdown(f"**Showing {len(filtered_df)} admissions matching active filters:**")
    
    # Visualizations Tabs
    tab_los, tab_types, tab_diagnoses, tab_icu = st.tabs([
        "Length of Stay Distribution",
        "Admission Types",
        "Top Cardiovascular Diagnoses",
        "ICU Care Units"
    ])
    
    with tab_los:
        if not filtered_df.empty and not filtered_df["los_days"].isna().all():
            fig_los = px.histogram(
                filtered_df,
                x="los_days",
                color="is_cardiovascular",
                nbins=25,
                barmode="overlay",
                color_discrete_map={True: "#e53935", False: "#1e88e5"},
                labels={"los_days": "Length of Stay (Days)", "is_cardiovascular": "Cardiovascular Case"},
                title="Hospital Length of Stay (LOS) Distribution"
            )
            fig_los.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_los, use_container_width=True)
        else:
            st.warning("No data points available for current LOS filter.")

    with tab_types:
        adm_counts = filtered_df["admission_type"].value_counts().reset_index()
        adm_counts.columns = ["Admission Type", "Count"]
        fig_type = px.pie(
            adm_counts,
            values="Count",
            names="Admission Type",
            hole=0.4,
            title="Distribution of Admission Categories",
            color_discrete_sequence=px.colors.sequential.Blues_r
        )
        fig_type.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_type, use_container_width=True)

    with tab_diagnoses:
        st.markdown("**Most Frequent Cardiovascular Diagnostic Indications in MIMIC-IV Demo:**")
        if metrics["top_cv_diagnoses"]:
            df_diag = pd.DataFrame(metrics["top_cv_diagnoses"])
            fig_diag = px.bar(
                df_diag,
                x="frequency",
                y="description",
                orientation="h",
                color="frequency",
                color_continuous_scale="Reds",
                labels={"frequency": "Case Frequency", "description": "Diagnostic Description"},
                title="Top Documented Cardiovascular Conditions"
            )
            fig_diag.update_layout(height=380, yaxis=dict(autorange="reversed"), margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_diag, use_container_width=True)
        else:
            st.info("No cardiovascular diagnoses recorded in subset.")

    with tab_icu:
        if not icu_df.empty and "first_careunit" in icu_df.columns:
            icu_counts = icu_df["first_careunit"].value_counts().reset_index()
            icu_counts.columns = ["ICU Care Unit", "Count"]
            fig_icu = px.bar(
                icu_counts,
                x="ICU Care Unit",
                y="Count",
                color="Count",
                color_continuous_scale="Blues",
                title="ICU Unit Placements (Coronary Care, Medical ICU, Surgical ICU)"
            )
            fig_icu.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_icu, use_container_width=True)
        else:
            st.info("ICU stays table not available.")

st.markdown("---")

# Bounded Table Preview
st.subheader("De-Identified Clinical Admissions Preview")
st.caption("Displays bounded preview (top 15 rows) with privacy-preserving de-identified fields.")

display_cols = [
    "hadm_id", "admission_type", "admittime", "dischtime",
    "los_days", "admission_location", "insurance", "is_cardiovascular"
]
available_display_cols = [c for c in display_cols if c in filtered_df.columns]

st.dataframe(
    filtered_df[available_display_cols].head(15),
    use_container_width=True
)
