from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from .interfaces import StandardFormLP


class StandardFormConversionError(RuntimeError):
    """Raised when an MPS problem cannot be converted into standard form."""


def convert_pulp_problem(problem) -> StandardFormLP:
    """
    Convert a PuLP ``LpProblem`` into a :class:`StandardFormLP`.

    The routine mimics the textbook preprocessing required to transform a
    general LP into equality form with non-negative variables by:
      * shifting variables that have finite lower bounds,
      * splitting free variables into positive/negative parts,
      * inserting slack variables for <= constraints, and
      * introducing upper-bound rows when required.
    """

    variables = problem.variables()
    original_var_names = [var.name for var in variables]
    constraints_items = list(problem.constraints.items())
    constraint_names = [name for name, _ in constraints_items]
    m = len(constraints_items)
    n = len(variables)

    # ------------------------------------------------------------------ setup
    # Build the raw constraint matrix (A) and right-hand side (b) directly from
    # PuLP's internal representation. Each constraint is represented as
    #  sum_{j} a_{ij} x_j <=/>=/== rhs_i.
    coefficient_matrix = np.zeros((m, n), dtype=float)
    rhs_values = np.zeros(m, dtype=float)
    sense_list: List[int] = []

    for row_idx, (name, constraint) in enumerate(constraints_items):
        rhs = -float(constraint.constant)
        row = np.array([constraint.get(var, 0.0) for var in variables], dtype=float)
        sense = int(constraint.sense)
        if sense == 1:
            row *= -1
            rhs *= -1
            sense = -1
        coefficient_matrix[row_idx] = row
        rhs_values[row_idx] = rhs
        sense_list.append(sense)

    objective_constant = float(getattr(problem.objective, "constant", 0.0))
    objective_coeffs = np.array(
        [problem.objective.get(var, 0.0) for var in variables], dtype=float
    )

    A_current = np.zeros((m, 0), dtype=float)
    variable_names: List[str] = []
    cost_coefficients: List[float] = []
    # reconstruction_map keeps track of how each original variable maps to the
    # new standard-form columns so we can rebuild solutions later.
    reconstruction_map: List[Dict[int, float]] = [dict() for _ in variables]
    reconstruction_constant = np.zeros(len(variables), dtype=float)

    upper_bound_rows: List[Tuple[int, float, str]] = []

    def append_column(column: np.ndarray, name: str, objective_coef: float) -> int:
        """Append a column to the working matrix, recording metadata."""
        nonlocal A_current
        column = column.reshape(-1, 1)
        if A_current.size == 0:
            A_current = column
        else:
            A_current = np.hstack([A_current, column])
        variable_names.append(name)
        cost_coefficients.append(float(objective_coef))
        return A_current.shape[1] - 1

    for col_idx, var in enumerate(variables):
        column = coefficient_matrix[:, col_idx]
        obj_coef = objective_coeffs[col_idx]

        lb_value = float(var.lowBound) if var.lowBound is not None else -math.inf
        ub_value = float(var.upBound) if var.upBound is not None else math.inf
        lb_finite = math.isfinite(lb_value)
        ub_finite = math.isfinite(ub_value)

        # ------------------------------------------------------------ fixed var
        if lb_finite and ub_finite and abs(lb_value - ub_value) <= 1e-12:
            rhs_values -= column * lb_value
            objective_constant += obj_coef * lb_value
            reconstruction_constant[col_idx] += lb_value
            continue

        # ---------------------------------------------------------- shift lower
        if lb_finite:
            shift = lb_value
            rhs_values -= column * shift
            objective_constant += obj_coef * shift
            reconstruction_constant[col_idx] += shift
            new_column = column.copy()
            new_name = f"{var.name}_shift"
            new_index = append_column(new_column, new_name, obj_coef)
            reconstruction_map[col_idx][new_index] = 1.0

            if ub_finite:
                residual = ub_value - shift
                if residual < -1e-9:
                    raise StandardFormConversionError(
                        f"Variable {var.name} has inconsistent bounds."
                    )
                upper_bound_rows.append((new_index, residual, var.name))
            continue

        # ---------------------------------------------------------- upper bound
        if ub_finite:
            shift = ub_value
            rhs_values -= column * shift
            objective_constant += obj_coef * shift
            reconstruction_constant[col_idx] += shift
            new_column = -column.copy()
            new_name = f"{var.name}_ub"
            new_index = append_column(new_column, new_name, -obj_coef)
            reconstruction_map[col_idx][new_index] = -1.0
            continue

        # ------------------------------------------------------- free variable
        positive_index = append_column(column.copy(), f"{var.name}_pos", obj_coef)
        negative_index = append_column(-column.copy(), f"{var.name}_neg", -obj_coef)
        reconstruction_map[col_idx][positive_index] = 1.0
        reconstruction_map[col_idx][negative_index] = -1.0

    # ----------------------------------------------------------------- upper UB
    # Any variable with an upper bound becomes an additional <= row enforcing
    # x <= bound. Slacks are appended later so we only add the structural row.
    for column_index, bound_value, var_name in upper_bound_rows:
        new_row = np.zeros((1, A_current.shape[1]), dtype=float)
        new_row[0, column_index] = 1.0
        if A_current.size == 0:
            A_current = new_row
        else:
            A_current = np.vstack([A_current, new_row])
        rhs_values = np.append(rhs_values, bound_value)
        constraint_names.append(f"{var_name}_upper")
        sense_list.append(-1)

    if A_current.size == 0:
        A_current = np.zeros((len(rhs_values), 0), dtype=float)

    # ------------------------------------------------------------- add slacks
    slack_rows = [
        (idx, constraint_names[idx])
        for idx, sense in enumerate(sense_list)
        if sense == -1
    ]

    if slack_rows:
        slack_matrix = np.zeros((len(rhs_values), len(slack_rows)), dtype=float)
        for slack_idx, (row_idx, _) in enumerate(slack_rows):
            slack_matrix[row_idx, slack_idx] = 1.0
        if A_current.size == 0:
            A_current = slack_matrix
        else:
            A_current = np.hstack([A_current, slack_matrix])
        for _, name in slack_rows:
            variable_names.append(f"slack_{name}")
            cost_coefficients.append(0.0)

    # The initial basis is chosen as the identity columns introduced by slacks.
    basis = []
    slack_start = len(variable_names) - len(slack_rows)
    if slack_rows:
        basis = [slack_start + idx for idx in range(len(slack_rows))]

    # ----------------------------------------------------- reconstruction maps
    reconstruction_matrix = np.zeros(
        (len(variables), len(variable_names)), dtype=float
    )
    for orig_idx, mapping in enumerate(reconstruction_map):
        for col_idx, value in mapping.items():
            reconstruction_matrix[orig_idx, col_idx] = value

    sense_value = "min" if getattr(problem, "sense", 1) == 1 else "max"

    # ------------------------------------------------------------- final data
    return StandardFormLP(
        name=problem.name,
        c=np.array(cost_coefficients, dtype=float),
        A=A_current.astype(float, copy=False),
        b=rhs_values.astype(float, copy=False),
        variable_names=tuple(variable_names),
        constraint_names=tuple(constraint_names),
        basis=basis if basis else None,
        sense=sense_value,
        objective_constant=objective_constant,
        original_variable_names=tuple(original_var_names),
        reconstruction_matrix=reconstruction_matrix,
        reconstruction_offset=reconstruction_constant,
    )
