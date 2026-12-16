"""
Automated tests for the Hospital Resource Strategy Optimizer (src/optimizer.py).
Tests:
1. Feasible scenario where resources exceed demand
2. Resource-constrained scenario (demand exceeds capacity) prioritizing high-acuity wards
3. Infeasible scenario (insufficient minimum staffing)
4. Invalid inputs (negative numbers, empty lists)
5. Integer allocation verification
"""

import pytest
from src.optimizer import (
    DepartmentRequirement,
    optimize_resource_allocation,
    validate_scenario_inputs
)


def get_standard_test_departments():
    return [
        DepartmentRequirement(
            name="Cardiac Intensive Care Unit",
            code="CCU",
            demand=20,
            priority_weight=3.0,
            staff_per_bed=1.0,
            min_staff=10.0,
            baseline_beds=15
        ),
        DepartmentRequirement(
            name="Cardiology Inpatient",
            code="CARD",
            demand=40,
            priority_weight=2.0,
            staff_per_bed=0.35,
            min_staff=8.0,
            baseline_beds=35
        ),
        DepartmentRequirement(
            name="Emergency Cardiac Triage",
            code="ED_CARD",
            demand=30,
            priority_weight=2.5,
            staff_per_bed=0.4,
            min_staff=6.0,
            baseline_beds=25
        ),
    ]


def test_feasible_scenario_full_fulfillment():
    """Scenario 1: Ample beds and staff; all demand should be satisfied."""
    depts = get_standard_test_departments()
    total_beds = 150
    total_staff = 100.0

    res = optimize_resource_allocation(depts, total_beds, total_staff)

    assert res.success is True
    assert res.status == "optimal"
    assert res.total_unmet_demand == 0
    assert res.total_allocated_beds == sum(d.demand for d in depts)
    assert res.total_allocated_beds <= total_beds
    assert res.total_allocated_staff <= total_staff


def test_resource_constrained_scenario():
    """Scenario 2: Constrained beds (70 beds for 90 demand); CCU priority respected."""
    depts = get_standard_test_departments()
    total_beds = 60
    total_staff = 60.0

    res = optimize_resource_allocation(depts, total_beds, total_staff)

    assert res.success is True
    assert res.total_allocated_beds <= total_beds
    assert res.total_unmet_demand > 0
    assert res.total_allocated_beds + res.total_unmet_demand == sum(d.demand for d in depts)
    
    # High-priority CCU (weight 3.0) should have 100% or near 100% fulfillment before lower priority
    df = res.to_dataframe()
    ccu_row = df[df["code"] == "CCU"].iloc[0]
    card_row = df[df["code"] == "CARD"].iloc[0]
    
    assert ccu_row["fulfillment_pct"] >= card_row["fulfillment_pct"]
    assert all(isinstance(b, (int, float)) for b in df["allocated_beds"])


def test_infeasible_scenario():
    """Scenario 3: Total staff is strictly lower than sum of minimum required staff."""
    depts = get_standard_test_departments()
    # Min staff needed: 10 + 8 + 6 = 24. We provide only 15.
    total_beds = 100
    total_staff = 15.0

    res = optimize_resource_allocation(depts, total_beds, total_staff)

    assert res.success is False
    assert res.status == "infeasible"
    assert "exceeds total available staff" in res.message


def test_invalid_input_validation():
    """Scenario 4: Invalid inputs like negative beds or negative demand."""
    depts = [
        DepartmentRequirement(
            name="Negative Dept",
            code="NEG",
            demand=-10,
            priority_weight=1.0
        )
    ]
    res = optimize_resource_allocation(depts, total_available_beds=50, total_available_staff=30.0)
    assert res.success is False
    assert res.status == "error"

    # Empty list
    res_empty = optimize_resource_allocation([], total_available_beds=50, total_available_staff=30.0)
    assert res_empty.success is False
    assert res_empty.status == "error"


def test_integer_bed_allocations():
    """Verify that bed allocations are strictly integers."""
    depts = get_standard_test_departments()
    res = optimize_resource_allocation(depts, total_available_beds=57, total_available_staff=43.5)
    
    assert res.success is True
    for alloc in res.allocations:
        assert isinstance(alloc["allocated_beds"], int)
        assert isinstance(alloc["unmet_demand"], int)
        assert alloc["allocated_beds"] >= 0
        assert alloc["unmet_demand"] >= 0
