"""
Mathematical Optimization Module for Hospital Resource Strategy.
Uses SciPy Mixed-Integer Linear Programming (MILP with HiGHS) to optimally
allocate beds and clinical staff across hospital departments to minimize
weighted unmet patient demand under strict operational constraints.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds


@dataclass
class DepartmentRequirement:
    name: str
    code: str
    demand: int                          # Projected patient bed demand
    priority_weight: float = 1.0         # Clinical urgency weight (e.g. CCU > Med)
    staff_per_bed: float = 0.5           # Staff (nurses/specialists) required per occupied bed
    min_staff: float = 2.0               # Minimum core staff required for department operation
    max_capacity: Optional[int] = None   # Physical ceiling of department beds (default: demand + margin)
    baseline_beds: Optional[int] = None  # Historical or current static bed allocation
    baseline_staff: Optional[float] = None # Current static staff allocation


@dataclass
class OptimizationResult:
    status: str                          # 'optimal', 'feasible', 'infeasible', 'error'
    success: bool
    message: str
    objective_value: float
    total_requested_demand: int
    total_allocated_beds: int
    total_unmet_demand: int
    total_allocated_staff: float
    total_available_beds: int
    total_available_staff: float
    bed_utilization_pct: float
    staff_utilization_pct: float
    unmet_demand_rate_pct: float
    allocations: List[Dict[str, Any]] = field(default_factory=list)
    comparison_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        if not self.allocations:
            return pd.DataFrame()
        return pd.DataFrame(self.allocations)


def validate_scenario_inputs(
    departments: List[DepartmentRequirement],
    total_available_beds: int,
    total_available_staff: float
) -> None:
    """Validate scenario inputs before passing to mathematical solver."""
    if not departments:
        raise ValueError("Department requirements list cannot be empty.")
    
    if total_available_beds < 0:
        raise ValueError(f"Total available beds must be non-negative (received {total_available_beds}).")
        
    if total_available_staff < 0:
        raise ValueError(f"Total available staff must be non-negative (received {total_available_staff}).")
        
    for d in departments:
        if d.demand < 0:
            raise ValueError(f"Demand for {d.name} must be non-negative (received {d.demand}).")
        if d.priority_weight <= 0:
            raise ValueError(f"Priority weight for {d.name} must be positive (received {d.priority_weight}).")
        if d.staff_per_bed < 0:
            raise ValueError(f"Staff per bed for {d.name} must be non-negative (received {d.staff_per_bed}).")
        if d.min_staff < 0:
            raise ValueError(f"Min staff for {d.name} must be non-negative (received {d.min_staff}).")
        if d.max_capacity is not None and d.max_capacity < 0:
            raise ValueError(f"Max capacity for {d.name} must be non-negative (received {d.max_capacity}).")


def optimize_resource_allocation(
    departments: List[DepartmentRequirement],
    total_available_beds: int,
    total_available_staff: float,
    enforce_integer_beds: bool = True
) -> OptimizationResult:
    """
    Solves the constrained hospital resource optimization problem.
    
    Mathematical Formulation:
      Let N = number of departments.
      Decision Variables for each department i:
        x_i: Beds allocated (integer >= 0)
        u_i: Unmet bed demand (integer >= 0)
        s_i: Staff allocated (continuous >= 0)
      
      Total variables: 3 * N
      Variable vector: [x_1..x_N, u_1..u_N, s_1..s_N]
      
      Objective:
        Minimize sum_{i} (w_i * u_i) + epsilon * sum_{i} (s_i)
        where w_i is the clinical priority weight and epsilon is a tiny tie-breaker.
        
      Constraints:
        1. Demand fulfillment: x_i + u_i >= demand_i  (i.e. unmet demand u_i >= demand_i - x_i)
        2. Total Beds: sum_{i} x_i <= total_available_beds
        3. Staff ratio requirement: s_i - (staff_per_bed_i * x_i) >= 0  (s_i >= staff_per_bed_i * x_i)
        4. Minimum staff: s_i >= min_staff_i
        5. Total Staff: sum_{i} s_i <= total_available_staff
        6. Capacity ceiling: x_i <= max_capacity_i
    """
    try:
        validate_scenario_inputs(departments, total_available_beds, total_available_staff)
    except ValueError as ve:
        return OptimizationResult(
            status="error",
            success=False,
            message=str(ve),
            objective_value=float("inf"),
            total_requested_demand=sum(d.demand for d in departments) if departments else 0,
            total_allocated_beds=0,
            total_unmet_demand=sum(d.demand for d in departments) if departments else 0,
            total_allocated_staff=0.0,
            total_available_beds=total_available_beds,
            total_available_staff=total_available_staff,
            bed_utilization_pct=0.0,
            staff_utilization_pct=0.0,
            unmet_demand_rate_pct=100.0
        )

    n = len(departments)
    total_demand = sum(d.demand for d in departments)
    
    # Check trivial infeasibility early for minimum staffing
    min_staff_sum = sum(d.min_staff for d in departments)
    if min_staff_sum > total_available_staff:
        return OptimizationResult(
            status="infeasible",
            success=False,
            message=(
                f"Infeasible: Required minimum core staffing ({min_staff_sum:.1f}) "
                f"exceeds total available staff ({total_available_staff:.1f})."
            ),
            objective_value=float("inf"),
            total_requested_demand=total_demand,
            total_allocated_beds=0,
            total_unmet_demand=total_demand,
            total_allocated_staff=0.0,
            total_available_beds=total_available_beds,
            total_available_staff=total_available_staff,
            bed_utilization_pct=0.0,
            staff_utilization_pct=0.0,
            unmet_demand_rate_pct=100.0
        )

    # Variables: x (0..n-1), u (n..2n-1), s (2n..3n-1)
    # Objective coefficients c:
    # x has 0 cost, u has w_i cost, s has slight tie-breaker 1e-4
    c = np.zeros(3 * n)
    for i, d in enumerate(departments):
        c[n + i] = d.priority_weight       # penalty for unmet demand
        c[2 * n + i] = 1e-4               # slight preference for frugal staffing

    # Variable bounds
    # x_i in [0, max_capacity or demand]
    # u_i in [0, demand]
    # s_i in [min_staff, inf]
    lb = np.zeros(3 * n)
    ub = np.full(3 * n, np.inf)
    
    integrality = np.zeros(3 * n)
    
    for i, d in enumerate(departments):
        # x_i
        max_cap = d.max_capacity if d.max_capacity is not None else max(d.demand, 100)
        ub[i] = max_cap
        if enforce_integer_beds:
            integrality[i] = 1  # integer variable
            
        # u_i (unmet demand)
        ub[n + i] = d.demand
        if enforce_integer_beds:
            integrality[n + i] = 1
            
        # s_i (staff)
        lb[2 * n + i] = d.min_staff
        # staff can be integer or continuous, keep continuous or integer depending on unit
        # continuous is standard for FTE (Full-Time Equivalents)

    bounds = Bounds(lb, ub)

    # Linear constraints: A @ x <= or >= b
    # We formulate rows in A and lower/upper bounds for each constraint:
    # 1. Fulfillment: x_i + u_i >= demand_i  ==>  [demand_i, inf]  (n constraints)
    # 2. Total beds: sum(x_i) <= total_available_beds ==> [-inf, total_available_beds] (1 constraint)
    # 3. Staff ratio: s_i - staff_per_bed_i * x_i >= 0 ==> [0, inf] (n constraints)
    # 4. Total staff: sum(s_i) <= total_available_staff ==> [-inf, total_available_staff] (1 constraint)

    num_constraints = n + 1 + n + 1
    A = np.zeros((num_constraints, 3 * n))
    lhs = np.zeros(num_constraints)
    rhs = np.zeros(num_constraints)
    
    row = 0
    # 1. Fulfillment: x_i + u_i >= d.demand
    for i, d in enumerate(departments):
        A[row, i] = 1.0
        A[row, n + i] = 1.0
        lhs[row] = d.demand
        rhs[row] = np.inf
        row += 1
        
    # 2. Total beds constraint: sum(x_i) <= total_available_beds
    for i in range(n):
        A[row, i] = 1.0
    lhs[row] = -np.inf
    rhs[row] = total_available_beds
    row += 1
    
    # 3. Staff ratio: s_i - staff_per_bed_i * x_i >= 0
    for i, d in enumerate(departments):
        A[row, 2 * n + i] = 1.0
        A[row, i] = -d.staff_per_bed
        lhs[row] = 0.0
        rhs[row] = np.inf
        row += 1
        
    # 4. Total staff constraint: sum(s_i) <= total_available_staff
    for i in range(n):
        A[row, 2 * n + i] = 1.0
    lhs[row] = -np.inf
    rhs[row] = total_available_staff
    row += 1

    constraints = LinearConstraint(A, lhs, rhs)

    # Solve with SciPy MILP (HiGHS)
    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)

    if not res.success:
        return OptimizationResult(
            status="infeasible" if "infeasible" in res.message.lower() else "failed",
            success=False,
            message=f"Optimization failed: {res.message}",
            objective_value=float("inf"),
            total_requested_demand=total_demand,
            total_allocated_beds=0,
            total_unmet_demand=total_demand,
            total_allocated_staff=0.0,
            total_available_beds=total_available_beds,
            total_available_staff=total_available_staff,
            bed_utilization_pct=0.0,
            staff_utilization_pct=0.0,
            unmet_demand_rate_pct=100.0
        )

    # Extract solution
    sol = res.x
    x_opt = np.round(sol[0:n]).astype(int) if enforce_integer_beds else sol[0:n]
    u_opt = np.round(sol[n:2*n]).astype(int) if enforce_integer_beds else sol[n:2*n]
    s_opt = np.round(sol[2*n:3*n], 2)

    total_alloc_beds = int(np.sum(x_opt))
    total_unmet = int(np.sum(u_opt))
    total_alloc_staff = float(np.sum(s_opt))

    allocations = []
    baseline_total_unmet = 0
    has_baseline = True
    
    for i, d in enumerate(departments):
        allocated_beds = int(x_opt[i])
        unmet_beds = int(u_opt[i])
        allocated_staff = float(s_opt[i])
        fulfillment_pct = (allocated_beds / d.demand * 100.0) if d.demand > 0 else 100.0
        
        # Baseline comparison
        base_b = d.baseline_beds if d.baseline_beds is not None else allocated_beds
        base_s = d.baseline_staff if d.baseline_staff is not None else allocated_staff
        base_unmet = max(0, d.demand - base_b)
        baseline_total_unmet += base_unmet

        allocations.append({
            "department": d.name,
            "code": d.code,
            "demand": d.demand,
            "priority": d.priority_weight,
            "allocated_beds": allocated_beds,
            "unmet_demand": unmet_beds,
            "fulfillment_pct": round(fulfillment_pct, 1),
            "allocated_staff": allocated_staff,
            "staff_to_bed_ratio": round(allocated_staff / max(1, allocated_beds), 2),
            "baseline_beds": base_b,
            "baseline_unmet": base_unmet,
            "bed_delta": allocated_beds - base_b
        })

    bed_util = (total_alloc_beds / total_available_beds * 100.0) if total_available_beds > 0 else 0.0
    staff_util = (total_alloc_staff / total_available_staff * 100.0) if total_available_staff > 0 else 0.0
    unmet_rate = (total_unmet / total_demand * 100.0) if total_demand > 0 else 0.0
    
    # Calculate real improvement over baseline
    unmet_demand_reduction = baseline_total_unmet - total_unmet
    unmet_reduction_pct = (
        (unmet_demand_reduction / baseline_total_unmet * 100.0)
        if baseline_total_unmet > 0 else 0.0
    )

    comparison_summary = {
        "baseline_unmet_demand": baseline_total_unmet,
        "optimized_unmet_demand": total_unmet,
        "unmet_demand_reduction": unmet_demand_reduction,
        "unmet_reduction_pct": round(unmet_reduction_pct, 1)
    }

    return OptimizationResult(
        status="optimal",
        success=True,
        message="Optimal resource allocation converged under all operational constraints.",
        objective_value=float(res.fun),
        total_requested_demand=total_demand,
        total_allocated_beds=total_alloc_beds,
        total_unmet_demand=total_unmet,
        total_allocated_staff=round(total_alloc_staff, 2),
        total_available_beds=total_available_beds,
        total_available_staff=total_available_staff,
        bed_utilization_pct=round(bed_util, 1),
        staff_utilization_pct=round(staff_util, 1),
        unmet_demand_rate_pct=round(unmet_rate, 1),
        allocations=allocations,
        comparison_summary=comparison_summary
    )
