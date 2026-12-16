"""
Page 4: Resource Allocation Optimization.
Solves constrained Mixed-Integer Linear Programming (MILP with HiGHS)
to optimally allocate hospital beds and clinical staff across cardiovascular wards.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.config import DEFAULT_DEPARTMENTS
from src.optimizer import (
    DepartmentRequirement,
    optimize_resource_allocation,
    validate_scenario_inputs
)

st.set_page_config(page_title="Resource Strategy Optimizer | MILP", page_icon="⚙️", layout="wide")

st.title("⚙️ Constrained Hospital Resource Strategy Optimizer")
st.markdown(
    "Exact mathematical optimization using **Mixed-Integer Linear Programming (SciPy MILP with HiGHS)**. "
    "Minimizes clinical priority-weighted unmet patient demand subject to hard physical bed capacity, "
    "departmental nurse-to-patient staffing ratios, and core minimum staffing requirements."
)

st.info(
    "**Operational Decision-Support System:** "
    "All recommendations are intended as decision-support proposals for hospital operations leadership. "
    "Allocations respect strict integer bed quantities and verified operational constraints."
)

# Initialize Session State with default scenario if not present
if "opt_departments" not in st.session_state:
    st.session_state["opt_departments"] = [dict(d) for d in DEFAULT_DEPARTMENTS]
    st.session_state["total_avail_beds"] = 135
    st.session_state["total_avail_staff"] = 68.0

# Check if a demand surge was pushed from the Forecasting page
if "surge_demand_value" in st.session_state and st.session_state["surge_demand_value"] is not None:
    st.success(
        f"Incoming Demand Signal detected from Forecasting: "
        f"**{st.session_state['surge_demand_value']} beds** ({st.session_state.get('surge_source', 'Forecast')}). "
        f"Emergency Cardiac Triage demand updated."
    )
    # Update ED demand
    for d in st.session_state["opt_departments"]:
        if d["code"] == "ED_CARD":
            d["default_demand"] = int(st.session_state["surge_demand_value"])
    st.session_state["surge_demand_value"] = None  # consume

# Top Action Toolbar
tool_col1, tool_col2, tool_col3 = st.columns([2, 1, 1])

with tool_col1:
    st.subheader("1. Configure Global Resource Capacity")

with tool_col3:
    if st.button("🔄 Reset to Default Scenario", use_container_width=True):
        st.session_state["opt_departments"] = [dict(d) for d in DEFAULT_DEPARTMENTS]
        st.session_state["total_avail_beds"] = 135
        st.session_state["total_avail_staff"] = 68.0
        st.rerun()

# Global Resource Inputs
res_col1, res_col2 = st.columns(2)
with res_col1:
    total_beds = st.number_input(
        "Total Available Hospital Beds (Physical Capacity):",
        min_value=10, max_value=500,
        value=int(st.session_state["total_avail_beds"]),
        step=5
    )
    st.session_state["total_avail_beds"] = total_beds

with res_col2:
    total_staff = st.number_input(
        "Total Available Clinical Staff (FTE - Nurses / Specialists):",
        min_value=5.0, max_value=250.0,
        value=float(st.session_state["total_avail_staff"]),
        step=1.0
    )
    st.session_state["total_avail_staff"] = total_staff

st.markdown("---")
st.subheader("2. Departmental Acuity & Staffing Requirements")
st.caption("Adjust projected demand, clinical priority weight, and nurse-to-bed staffing constraints for each cardiovascular department:")

dept_inputs = []
cols = st.columns(len(st.session_state["opt_departments"]))

for idx, d_data in enumerate(st.session_state["opt_departments"]):
    with cols[idx]:
        st.markdown(f"**{d_data['code']}**")
        st.caption(d_data["name"])
        
        d_demand = st.number_input(
            f"Demand (Beds)", min_value=0, max_value=200,
            value=int(d_data["default_demand"]), key=f"dem_{idx}"
        )
        d_prio = st.number_input(
            f"Acuity Priority", min_value=0.5, max_value=10.0,
            value=float(d_data["priority_weight"]), step=0.5, key=f"prio_{idx}",
            help="Higher weight = greater penalty for unmet demand (e.g. CCU > Step-Down)"
        )
        d_ratio = st.number_input(
            f"Staff / Bed Ratio", min_value=0.1, max_value=2.0,
            value=float(d_data["staff_per_bed"]), step=0.05, key=f"ratio_{idx}",
            help="Full-time staff required per occupied bed"
        )
        d_min_staff = st.number_input(
            f"Min Core Staff", min_value=0.0, max_value=50.0,
            value=float(d_data["min_staff_required"]), step=1.0, key=f"min_s_{idx}",
            help="Minimum baseline staff to keep unit operational"
        )
        d_base = st.number_input(
            f"Static Baseline Beds", min_value=0, max_value=200,
            value=int(d_data["default_beds"]), key=f"base_{idx}",
            help="Existing unoptimized bed count for comparison"
        )

        dept_inputs.append(
            DepartmentRequirement(
                name=d_data["name"],
                code=d_data["code"],
                demand=d_demand,
                priority_weight=d_prio,
                staff_per_bed=d_ratio,
                min_staff=d_min_staff,
                max_capacity=d_data.get("max_capacity", 100),
                baseline_beds=d_base
            )
        )

st.markdown("<br>", unsafe_allow_html=True)

# Run Optimizer Button
opt_btn = st.button("🚀 Run Exact Mathematical Optimization", type="primary", use_container_width=True)

# Solve
result = optimize_resource_allocation(
    departments=dept_inputs,
    total_available_beds=total_beds,
    total_available_staff=total_staff,
    enforce_integer_beds=True
)

st.markdown("---")
st.subheader("3. Optimization Results & Comparative Analysis")

if not result.success:
    st.error(f"⚠️ Solver Result: {result.status.upper()} — {result.message}")
    st.markdown("""
    **Actionable Remedies:**
    - Increase the Total Available Staff if minimum staffing constraints are violated.
    - Check for negative values or unfeasible constraints.
    - Adjust department minimum staff thresholds.
    """)
else:
    st.success(f"✅ {result.message}")
    
    # KPI metrics row
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Total Patient Demand", f"{result.total_requested_demand} beds")
    with m2:
        st.metric(
            "Allocated Beds",
            f"{result.total_allocated_beds} / {total_beds}",
            f"{result.bed_utilization_pct}% Utilized"
        )
    with m3:
        st.metric(
            "Allocated Staff (FTE)",
            f"{result.total_allocated_staff:.1f} / {total_staff:.1f}",
            f"{result.staff_utilization_pct}% Utilized"
        )
    with m4:
        st.metric(
            "Unmet Demand",
            f"{result.total_unmet_demand} beds",
            f"{result.unmet_demand_rate_pct}% Shortage Rate"
        )
    with m5:
        red_pct = result.comparison_summary.get("unmet_reduction_pct", 0)
        st.metric(
            "Shortage Reduction",
            f"{red_pct}%",
            f"{result.comparison_summary.get('unmet_demand_reduction', 0)} beds saved",
            delta_color="normal"
        )

    # Detailed Results Table
    df_res = result.to_dataframe()
    
    st.markdown("##### Department Allocation & Baseline Comparison Table")
    cols_to_show = [
        "code", "department", "demand", "priority",
        "baseline_beds", "allocated_beds", "bed_delta",
        "unmet_demand", "fulfillment_pct", "allocated_staff", "staff_to_bed_ratio"
    ]
    st.dataframe(
        df_res[cols_to_show].rename(columns={
            "code": "Code",
            "department": "Department",
            "demand": "Demand",
            "priority": "Priority",
            "baseline_beds": "Static Baseline",
            "allocated_beds": "Optimized Allocation",
            "bed_delta": "Net Shift",
            "unmet_demand": "Unmet Beds",
            "fulfillment_pct": "Fulfillment %",
            "allocated_staff": "Staff (FTE)",
            "staff_to_bed_ratio": "Staff : Bed"
        }),
        use_container_width=True
    )

    # Charts: Grouped Bar of Demand vs Baseline vs Optimized
    c_tab1, c_tab2 = st.tabs(["Demand vs. Allocation Comparison", "Unmet Demand Shortage Breakdown"])
    
    with c_tab1:
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(
            x=df_res["code"], y=df_res["demand"],
            name="Projected Demand", marker_color="#94a3b8"
        ))
        fig_comp.add_trace(go.Bar(
            x=df_res["code"], y=df_res["baseline_beds"],
            name="Static Baseline Allocation", marker_color="#f59e0b"
        ))
        fig_comp.add_trace(go.Bar(
            x=df_res["code"], y=df_res["allocated_beds"],
            name="Optimized MILP Allocation", marker_color="#1e88e5"
        ))
        fig_comp.update_layout(
            barmode="group",
            height=380,
            title="Comparison: Projected Demand vs. Static Baseline vs. Optimized Allocation",
            xaxis_title="Department Code",
            yaxis_title="Beds",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with c_tab2:
        fig_unmet = go.Figure()
        fig_unmet.add_trace(go.Bar(
            x=df_res["code"], y=df_res["baseline_unmet"],
            name="Baseline Unmet Demand", marker_color="#ef4444"
        ))
        fig_unmet.add_trace(go.Bar(
            x=df_res["code"], y=df_res["unmet_demand"],
            name="Optimized Unmet Demand", marker_color="#10b981"
        ))
        fig_unmet.update_layout(
            barmode="group",
            height=380,
            title="Unmet Demand Reduction by Department (High-Priority Preservation)",
            xaxis_title="Department Code",
            yaxis_title="Unmet Patient Beds",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_unmet, use_container_width=True)

st.markdown("---")

with st.expander("📐 Mathematical Formulation Details (SciPy HiGHS MILP)"):
    st.markdown(r"""
    ### Exact Mixed-Integer Linear Programming Model
    
    $$\min_{x, u, s} \sum_{i=1}^N w_i \cdot u_i + \epsilon \sum_{i=1}^N s_i$$
    
    **Subject to:**
    1. **Demand Balance:** $x_i + u_i \ge D_i \quad \forall i \in \{1,\dots,N\}$
    2. **Physical Bed Capacity:** $\sum_{i=1}^N x_i \le B_{\text{total}}$
    3. **Clinical Staffing Ratio:** $s_i \ge \alpha_i \cdot x_i \quad \forall i \in \{1,\dots,N\}$
    4. **Minimum Department Staff:** $s_i \ge \text{min\_staff}_i \quad \forall i \in \{1,\dots,N\}$
    5. **Total Staff Availability:** $\sum_{i=1}^N s_i \le S_{\text{total}}$
    6. **Integrality Constraints:** $x_i \in \mathbb{Z}_{\ge 0}, \quad u_i \in \mathbb{Z}_{\ge 0}, \quad s_i \in \mathbb{R}_{\ge 0}$
    
    Where:
    - $x_i$: Beds allocated to department $i$
    - $u_i$: Unmet bed demand in department $i$
    - $s_i$: Full-time staff allocated to department $i$
    - $w_i$: Clinical acuity priority weight (e.g. CCU = 3.0, General Med = 1.5)
    - $\alpha_i$: Required nurse-to-bed staffing ratio
    - $B_{\text{total}}, S_{\text{total}}$: Total hospital bed and staff capacity
    """)
