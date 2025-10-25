from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import lu_factor, lu_solve  # type: ignore

from ..interfaces import SolverResult, StandardFormLP
from .base import SolverAdapter


class PrimalRevisedSimplex(SolverAdapter):
    """
    Self-designed primal simplex implementation backed by dense NumPy tableaux.

    The solver follows the two-phase scheme taught in textbooks:
      1. Phase I adds artificial variables to discover a feasible basis.
      2. Phase II runs the standard primal simplex iterations, pivoting on
         reduced costs until optimality (or unboundedness) is detected.

    The implementation intentionally mirrors the hand-worked tableau method so
    each algebraic step is explicit. NumPy is only used for linear algebra
    primitives (matrix copies, solves, and dot products); all pivot decisions
    are coded directly for transparency.
    """

    def __init__(
        self,
        *,
        tolerance: float = 1e-9,
        max_iterations: int = 200_000,
    ) -> None:
        super().__init__("primal_revised_simplex")
        self.tol = tolerance
        self.max_iterations = max_iterations

    # ------------------------------------------------------------------ public
    def _solve_impl(self, problem: StandardFormLP) -> SolverResult:
        # Copy the incoming tableau data. The copies keep the StandardFormLP
        # immutable and ensure all operations happen in floating point.
        A = np.array(problem.A, dtype=float, copy=False)
        b = np.array(problem.b, dtype=float, copy=False)
        c_original = np.array(problem.c, dtype=float, copy=False)

        # Normalise the RHS so that every constraint has a non-negative RHS.
        # This matches the assumption used for textbook pivots and avoids
        # negative basic values that would immediately trigger Phase I.
        row_signs = np.where(b >= 0.0, 1.0, -1.0)
        A *= row_signs[:, None]
        b *= row_signs

        # The simplex method is written for minimisation models. For a max
        # objective we keep track of the sense and treat the reduced-cost tests
        # accordingly.
        sense = problem.sense.lower()
        if sense not in {"min", "minimize", "max", "maximize"}:
            raise ValueError(f"Unsupported objective sense '{problem.sense}'.")
        maximize = sense.startswith("max")
        c = c_original.copy()

        # If the model carries an explicit basis (for example supplied by a
        # previous solve) we reuse it; otherwise Phase I will build one.
        basis = (
            list(problem.basis)
            if problem.basis is not None and len(problem.basis) == A.shape[0]
            else None
        )

        phase1_iterations = 0
        if not self._has_feasible_basis(A, b, basis):
            # Phase I constructs an auxiliary LP with artificial variables. A
            # feasible basis provides the starting point for Phase II.
            basis, phase1_iterations = self._phase_one(A, b, problem.name)
            if basis is None:
                return SolverResult(
                    status="infeasible",
                    objective_value=None,
                    solution=None,
                    runtime=0.0,
                    iterations=phase1_iterations,
                    message="Phase I failed to produce a feasible basis.",
                )

        # With a feasible basis in hand the main simplex loop handles the
        # original objective.
        solution, final_basis, phase2_iterations, status = self._simplex(
            A,
            b,
            c,
            basis,
            maximize,
            problem_name=problem.name,
            phase_label="Phase II",
        )

        total_iterations = phase1_iterations + phase2_iterations

        if status in {"unbounded", "iteration_limit", "failed"}:
            # Propagate informative status codes for diagnostics.
            return SolverResult(
                status=status,
                objective_value=None,
                solution=None,
                runtime=0.0,
                iterations=total_iterations,
                message={
                    "unbounded": "LP is unbounded in the primal.",
                    "iteration_limit": "Simplex iteration limit reached.",
                    "failed": "Simplex encountered a numerical issue.",
                }.get(status, None),
            )

        if solution is None:
            return SolverResult(
                status="failed",
                objective_value=None,
                solution=None,
                runtime=0.0,
                iterations=total_iterations,
                message="Simplex did not compute a feasible solution.",
            )

        objective_value = float(c_original @ solution)

        # Reconstruct the original variable values if the standard-form
        # conversion tracked how the slack/artificial expansions map back.
        original_solution = None
        if (
            problem.reconstruction_matrix is not None
            and problem.reconstruction_offset is not None
        ):
            original_solution = (
                problem.reconstruction_matrix @ solution
                + problem.reconstruction_offset
            )

        extras = {
            "basis": tuple(final_basis) if final_basis is not None else None,
            "phase1_iterations": phase1_iterations,
            "phase2_iterations": phase2_iterations,
            "objective_constant": float(problem.objective_constant),
            "original_solution": original_solution,
        }

        return SolverResult(
            status=status,
            objective_value=objective_value + float(problem.objective_constant),
            solution=solution,
            runtime=0.0,
            iterations=total_iterations,
            extras=extras,
        )

    # ----------------------------------------------------------------- helpers
    def _has_feasible_basis(
        self, A: np.ndarray, b: np.ndarray, basis: Optional[Sequence[int]]
    ) -> bool:
        """Return True when the supplied basis produces non-negative basic values."""
        if basis is None:
            return False
        try:
            x_B = self._solve_basis(A, b, basis)
        except np.linalg.LinAlgError:
            return False
        return bool(np.all(x_B >= -self.tol))

    def _solve_basis(
        self, A: np.ndarray, b: np.ndarray, basis: Sequence[int]
    ) -> np.ndarray:
        """Solve B x_B = b for the current basis columns."""
        B = A[:, basis]
        return np.linalg.solve(B, b)

    def _phase_one(
        self,
        A: np.ndarray,
        b: np.ndarray,
        problem_name: str,
    ) -> Tuple[Optional[List[int]], int]:
        """
        Build a feasible basis by minimising the sum of artificial variables.

        The auxiliary LP augments the matrix with an identity block. If the
        optimum artificial objective is non-zero the original problem is
        infeasible.
        """
        m, n = A.shape
        identity = np.eye(m)
        artificial_offset = n

        A_phase1 = np.hstack([A, identity])
        c_phase1 = np.concatenate([np.zeros(n), np.ones(m)])
        basis = list(range(artificial_offset, artificial_offset + m))

        solution, basis, iterations, status = self._simplex(
            A_phase1,
            b,
            c_phase1,
            basis,
            maximize=False,
            original_columns=n,
            problem_name=problem_name,
            phase_label="Phase I",
        )

        if status != "optimal" or solution is None:
            return None, iterations

        artificial_values = solution[artificial_offset:]
        if np.any(artificial_values > self.tol):
            return None, iterations

        # Replace artificial basics with structural columns whenever possible.
        for idx, column in enumerate(list(basis)):
            if column >= artificial_offset:
                replacement = self._find_replacement_column(
                    A_phase1, basis, idx, artificial_offset
                )
                if replacement is None:
                    continue
                basis[idx] = replacement

        # Drop any remaining artificial indices from the basis. If we lose rank,
        # back-fill with non-basic structural columns that maintain linear
        # independence.
        basis = [col for col in basis if col < artificial_offset]
        if len(basis) < m:
            candidates = [
                j
                for j in range(n)
                if j not in basis and not np.allclose(A[:, j], 0.0, atol=self.tol)
            ]
            for col in candidates:
                basis.append(col)
                if len(basis) == m:
                    break

        if len(basis) != m:
            return None, iterations

        return basis, iterations

    def _find_replacement_column(
        self,
        A_phase1: np.ndarray,
        basis: Sequence[int],
        basis_position: int,
        artificial_offset: int,
    ) -> Optional[int]:
        """
        Locate a structural column that can replace an artificial basic column.
        """
        B = A_phase1[:, list(basis)]
        try:
            B_inv = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            return None
        pivot_row = B_inv[basis_position]
        total_columns = A_phase1.shape[1]
        for candidate in range(total_columns):
            if candidate in basis or candidate >= artificial_offset:
                continue
            column = A_phase1[:, candidate]
            if np.abs(pivot_row @ column) > self.tol:
                return candidate
        return None

    def _simplex(
        self,
        A: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        basis: List[int],
        maximize: bool,
        original_columns: Optional[int] = None,
        *,
        problem_name: str,
        phase_label: str,
    ) -> Tuple[Optional[np.ndarray], Optional[List[int]], int, str]:
        """
        Execute the primal simplex iteration until convergence.

        Parameters
        ----------
        A, b, c:
            Dense tableau describing the LP in standard form.
        basis:
            Indices of the current basic columns.
        maximize:
            Switch for reduced-cost tests; Phase I is always minimisation.
        original_columns:
            Number of structural columns (excluding artificials). Used so that
            Phase I can prevent artificial variables from re-entering the basis.
        """
        m, n = A.shape
        iterations = 0

        while iterations < self.max_iterations:
            iterations += 1
            if iterations % 100 == 0:
                print(
                    f"[{self.name}] {problem_name} {phase_label} iterations: {iterations}",
                    flush=True,
                )
            B = A[:, basis]
            try:
                lu_factorization = lu_factor(B)
            except np.linalg.LinAlgError:
                return None, None, iterations, "failed"

            try:
                x_B = lu_solve(lu_factorization, b)
            except np.linalg.LinAlgError:
                return None, basis, iterations, "failed"

            if np.any(x_B < -self.tol):
                return None, basis, iterations, "failed"

            x = np.zeros(n)
            x[basis] = x_B

            try:
                y = lu_solve(lu_factorization, c[basis], trans=1)
            except np.linalg.LinAlgError:
                return None, basis, iterations, "failed"

            reduced_costs = c - A.T @ y
            reduced_costs[basis] = 0.0

            if maximize:
                entering_candidates = np.where(reduced_costs > self.tol)[0]
            else:
                entering_candidates = np.where(reduced_costs < -self.tol)[0]

            if entering_candidates.size == 0:
                return x[: original_columns or n], basis, iterations, "optimal"

            if maximize:
                entering = int(
                    entering_candidates[np.argmax(reduced_costs[entering_candidates])]
                )
            else:
                entering = int(
                    entering_candidates[np.argmin(reduced_costs[entering_candidates])]
                )

            if original_columns is not None and entering >= original_columns:
                viable = [
                    idx
                    for idx in entering_candidates
                    if idx < original_columns
                    and (
                        (maximize and reduced_costs[idx] > self.tol)
                        or (not maximize and reduced_costs[idx] < -self.tol)
                    )
                ]
                if viable:
                    if maximize:
                        entering = int(viable[np.argmax(reduced_costs[viable])])
                    else:
                        entering = int(viable[np.argmin(reduced_costs[viable])])

            try:
                direction = lu_solve(lu_factorization, A[:, entering])
            except np.linalg.LinAlgError:
                return None, basis, iterations, "failed"
            if np.all(direction <= self.tol):
                return None, basis, iterations, "unbounded"

            ratios: List[Tuple[float, int]] = []
            for idx, dir_value in enumerate(direction):
                if dir_value > self.tol:
                    ratios.append((x_B[idx] / dir_value, idx))

            if not ratios:
                return None, basis, iterations, "unbounded"

            _, leaving_pos = min(ratios, key=lambda item: (item[0], item[1]))
            basis[leaving_pos] = entering

        return None, basis, iterations, "iteration_limit"


def build_solver() -> PrimalRevisedSimplex:
    """Factory used by evaluator.py to instantiate the solver."""
    return PrimalRevisedSimplex()
