from __future__ import annotations

import numpy as np
import gurobipy as grb  # type: ignore

from ..interfaces import SolverResult, StandardFormLP
from .base import SolverAdapter


class GurobiSimplexSolver(SolverAdapter):
    """
    Adapter for Gurobi's primal simplex method.
    """

    def __init__(self) -> None:
        super().__init__("gurobi_simplex")

    def _solve_impl(self, problem: StandardFormLP) -> SolverResult:
        env = grb.Env(empty=True)  # Keep solver interaction local and silent.
        env.setParam("OutputFlag", 0)
        env.start()

        model = None
        try:
            model = grb.Model(problem.name or "LP", env=env)
            model.Params.OutputFlag = 0
            model.Params.Method = 0  # primal simplex

            sense = problem.sense.lower()
            model.ModelSense = 1
            if sense.startswith("max"):
                model.ModelSense = -1

            variables = []
            for idx, coef in enumerate(problem.c):
                var = model.addVar(
                    lb=0.0,
                    vtype=grb.GRB.CONTINUOUS,
                    obj=float(coef),
                    name=problem.variable_names[idx] or f"x{idx}",
                )
                variables.append(var)
            model.update()

            A = np.asarray(problem.A, dtype=float)
            b = np.asarray(problem.b, dtype=float)
            for row_idx, rhs in enumerate(b):
                row_coeffs = A[row_idx]
                expr = grb.LinExpr()
                for col_idx, coef in enumerate(row_coeffs):
                    if coef != 0.0:
                        expr.addTerms(float(coef), variables[col_idx])
                model.addConstr(expr == float(rhs), problem.constraint_names[row_idx])

            model.optimize()

            status_map = {
                grb.GRB.OPTIMAL: "optimal",
                grb.GRB.INFEASIBLE: "infeasible",
                grb.GRB.UNBOUNDED: "unbounded",
                grb.GRB.INF_OR_UNBD: "infeasible_or_unbounded",
                grb.GRB.SUBOPTIMAL: "suboptimal",
            }
            status = status_map.get(model.Status, "failed")

            iterations = getattr(model, "IterCount", None)

            if status != "optimal":
                return SolverResult(
                    status=status,
                    objective_value=None,
                    solution=None,
                    runtime=0.0,
                    iterations=iterations,
                    message="Gurobi did not reach optimality.",
                )

            solution = np.array([var.X for var in variables], dtype=float)
            objective = float(model.ObjVal)
            return SolverResult(
                status="optimal",
                objective_value=objective,
                solution=solution,
                runtime=0.0,
                iterations=iterations,
                message=None,
            )
        finally:
            if model is not None:
                model.dispose()
            env.dispose()


def build_solver():
    return GurobiSimplexSolver()
