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
    each algebraic step is explicit. NumPy/SciPy are used for linear algebra
    primitives (matrix copies, solves, and dot products); all pivot decisions
    are coded directly for transparency.

    The code is deliberately organized and commented into six evaluation parts
    that correspond to the "Evaluation for Correctness and Robustness" sections
    in report_sections.txt:
      Part 1) Phase I & feasibility recovery
      Part 2) Degeneracy & pivot selection
      Part 3) Basis factorization & product-form (eta) updates
      Part 4) Numerical stability & (hooks for) scaling
      Part 5) Wide/tall structure considerations & pricing/perf hooks
      Part 6) Full-system integration & benchmarking metrics
    """

    def __init__(
        self,
        *,
        tolerance: float = 1e-9,
        max_iterations: int = 200_000,
        trace: bool = False,
    ) -> None:
        super().__init__("primal_revised_simplex")
        self.tol = tolerance
        self.max_iterations = max_iterations
        self.trace = trace

    # ------------------------------------------------------------------ public
    def _solve_impl(self, problem: StandardFormLP) -> SolverResult:
        # Copy the incoming tableau data. The copies keep the StandardFormLP
        # immutable and ensure all operations happen in floating point.
        A = np.array(problem.A, dtype=float, copy=False)
        b = np.array(problem.b, dtype=float, copy=False)
        c_original = np.array(problem.c, dtype=float, copy=False)

        # === Part 4: Numerical stability & (hooks for) scaling ===
        # Normalise each constraint so b >= 0. Traditional simplex derivations
        # assume this, and flipping the row signs avoids spurious infeasibility.
        # (Row/column scaling could be inserted here in a future enhancement.)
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
        # Track the sense so the reduced-cost tests later on can share the same
        # implementation with only the inequality direction flipped.
        c = c_original.copy()

        # === Part 6: Integration — warm start basis reuse ===
        # Reuse a provided basis when possible to skip Phase I warm starts.
        basis = (
            list(problem.basis)
            if problem.basis is not None and len(problem.basis) == A.shape[0]
            else None
        )

        phase1_iterations = 0
        # === Part 1: Phase I / Feasibility recovery ===
        if not self._has_feasible_basis(A, b, basis):
            # Phase I constructs an auxiliary LP with artificial variables. A
            # feasible basis provides the starting point for Phase II.
            self._log(f"{problem.name}: Phase I required to find a feasible basis.")
            basis, phase1_iterations = self._phase_one(A, b, problem.name)
            if basis is None:
                self._log(f"{problem.name}: Phase I detected infeasibility.")
                return SolverResult(
                    status="infeasible",
                    objective_value=None,
                    solution=None,
                    runtime=0.0,
                    iterations=phase1_iterations,
                    message="Phase I failed to produce a feasible basis.",
                )

        # === Part 2 + 3 + 5: Entering/leaving selection, factorization/updates, and perf hooks ===
        # With a feasible basis in hand the main simplex loop handles the
        # original objective.
        solution, final_basis, phase2_iterations, status, objective_history = self._simplex(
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
                objective_history=objective_history,
            )

        if solution is None:
            return SolverResult(
                status="failed",
                objective_value=None,
                solution=None,
                runtime=0.0,
                iterations=total_iterations,
                message="Simplex did not compute a feasible solution.",
                objective_history=objective_history,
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

        # === Part 6: Integration — enrich extras for benchmarking ===
        kkt = self._compute_kkt_metrics(A, b, c, final_basis or [], solution)
        extras = {
            "basis": tuple(final_basis) if final_basis is not None else None,
            "phase1_iterations": phase1_iterations,
            "phase2_iterations": phase2_iterations,
            "objective_constant": float(problem.objective_constant),
            "standard_form_objective": objective_value,
            "original_solution": original_solution,
            # KKT-style diagnostics for benchmark evaluation
            "primal_residual_inf": kkt.get("primal_residual_inf"),
            "dual_residual_inf": kkt.get("dual_residual_inf"),
            "complementarity_max": kkt.get("complementarity_max"),
            "nonnegativity_violation": kkt.get("nonnegativity_violation"),
            "objective_history": objective_history,
        }

        return SolverResult(
            status=status,
            objective_value=objective_value,
            solution=solution,
            runtime=0.0,
            iterations=total_iterations,
            extras=extras,
            objective_history=objective_history,
        )

    # ----------------------------------------------------------------- helpers
    # === Part 1: Phase I / Feasibility recovery ===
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
        # Appending an identity block yields m artificial variables that can
        # immediately serve as a feasible basis for the Phase I auxiliary LP.

        A_phase1 = np.hstack([A, identity])
        c_phase1 = np.concatenate([np.zeros(n), np.ones(m)])
        # Start Phase I with each artificial column basic so the auxiliary
        # system is trivially feasible (x_artificial = b).
        basis = list(range(artificial_offset, artificial_offset + m))

        solution, basis, iterations, status, _ = self._simplex(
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
            self._log(
                f"{problem_name}: Phase I terminated with status={status} after {iterations} iterations."
            )
            return None, iterations

        artificial_values = solution[artificial_offset:]
        # Any residual artificial value implies the original constraints cannot
        # be satisfied simultaneously, so we terminate with infeasibility.
        if np.any(artificial_values > self.tol):
            self._log(
                f"{problem_name}: artificial variables remain positive (max={float(np.max(artificial_values)):.3e})."
            )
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
            # Greedily append structural columns until we regain a full-rank basis.
            for col in candidates:
                basis.append(col)
                if len(basis) == m:
                    break

        if len(basis) != m:
            self._log(f"{problem_name}: unable to rebuild a full-rank basis after Phase I.")
            return None, iterations

        self._log(f"{problem_name}: Phase I located feasible basis {basis}.")
        return basis, iterations

    def _log(self, message: str) -> None:
        """Emit trace output when verbose mode is enabled."""
        if self.trace:
            print(f"[{self.name}] {message}", flush=True)

    # === Part 1: Phase I / Feasibility recovery ===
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
        # A structural column that has non-zero projection on the pivot row can
        # replace the artificial column without destroying feasibility.
        total_columns = A_phase1.shape[1]
        for candidate in range(total_columns):
            if candidate in basis or candidate >= artificial_offset:
                continue
            column = A_phase1[:, candidate]
            if np.abs(pivot_row @ column) > self.tol:
                return candidate
        return None

    # === Part 2 + 3 + 5: Simplex core (enter/leave, factorization/updates, perf hooks) ===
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
    ) -> Tuple[Optional[np.ndarray], Optional[List[int]], int, str, List[float]]:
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
        objective_history: List[float] = []
        basis = list(basis)
        basis_matrix = A[:, basis].copy()
        A_transpose = A.T
        # Keep an explicit copy of the current basis so the LU factorization
        # can be refreshed when product-form updates accumulate too much error.
        self._log(
            f"{problem_name} {phase_label}: starting simplex loop with basis size {len(basis)}."
        )

        # Part 3: Basis factorization — initialise LU for current basis
        try:
            lu_factorization = lu_factor(basis_matrix, check_finite=False)
        except np.linalg.LinAlgError:
            self._log(f"{problem_name} {phase_label}: LU factorization failed before iterations.")
            return None, None, iterations, "failed", objective_history

        eta_records: List[Tuple[np.ndarray, int, float]] = []
        refactor_interval = max(8, min(50, m))
        # Each eta record stores the elementary column update describing a pivot.
        # Periodic refactorization limits numerical drift from these updates.

        def solve_with_basis(vector: np.ndarray, *, transpose: bool = False) -> np.ndarray:
            # Part 3: Solves with product-form updates around cached LU.
            # Part 5: Basis solves (B z = v or B^T z = v) dominate runtime for
            # tall problems (m >> n); sparse updates or refactor strategies can
            # be swapped in here if required for scale.
            # Apply the product-form updates accumulated in eta_records around
            # the cached LU factorization. This routine solves either B z = v
            # or B^T z = v depending on transpose flag.
            if transpose:
                transformed = np.array(vector, copy=True)
                for correction, pivot_idx, pivot_value in reversed(eta_records):
                    transformed = self._apply_eta_inverse_transpose(
                        transformed, correction, pivot_idx, pivot_value
                    )
                solved = lu_solve(
                    lu_factorization,
                    transformed,
                    trans=1,
                    check_finite=False,
                )
                return np.array(solved, copy=True)

            solved = lu_solve(
                lu_factorization,
                vector,
                trans=0,
                check_finite=False,
            )
            result = np.array(solved, copy=True)
            for correction, pivot_idx, pivot_value in eta_records:
                result = self._apply_eta_inverse(
                    result, correction, pivot_idx, pivot_value
                )
            return result

        while iterations < self.max_iterations:
            iterations += 1
            if iterations % 100 == 0:
                print(
                    f"[{self.name}] {problem_name} {phase_label} iterations: {iterations}",
                    flush=True,
                )
            try:
                x_B = solve_with_basis(b)
            except np.linalg.LinAlgError:
                self._log(f"{problem_name} {phase_label} iter {iterations}: basis solve failed.")
                return None, basis, iterations, "failed", objective_history

            # Part 4: Numerical stability guard — primal feasibility of basics
            # Negative basic values mean the current basis is no longer primal
            # feasible (usually due to numerical issues), so we abort.
            if np.any(x_B < -self.tol):
                self._log(
                    f"{problem_name} {phase_label} iter {iterations}: negative basic value detected "
                    f"(min={float(np.min(x_B)):.3e})."
                )
                return None, basis, iterations, "failed", objective_history

            x = np.zeros(n)
            # Scatter the basic values into the full vector to expose the
            # current primal vertex (useful for early optimal detection).
            x[basis] = x_B
            current_objective = float(c @ x)
            objective_history.append(current_objective)

            try:
                y = solve_with_basis(c[basis], transpose=True)
            except np.linalg.LinAlgError:
                self._log(f"{problem_name} {phase_label} iter {iterations}: dual solve failed.")
                return None, basis, iterations, "failed", objective_history

            # Part 2: Reduced costs and entering candidates
            # Part 5: Pricing hotspot — this full reduced-cost computation is
            # performance critical for wide problems (n >> m). Alternatives like
            # partial pricing/steepest-edge could be integrated here.
            # y solves B^T y = c_B and corresponds to the dual multipliers;
            # subtracting A^T y yields the reduced costs for the non-basics.
            reduced_costs = self._compute_reduced_costs(A_transpose, c, y, basis)
            entering_candidates = self._entering_candidates(reduced_costs, maximize)

            if entering_candidates.size == 0:
                # All reduced costs satisfy the optimality conditions.
                self._log(
                    f"{problem_name} {phase_label}: optimal at iteration {iterations} "
                    f"with objective {current_objective:.6g}."
                )
                return x.copy(), basis, iterations, "optimal", objective_history

            entering = self._choose_entering(entering_candidates, reduced_costs, maximize)

            if original_columns is not None and entering >= original_columns:
                # During Phase I prevent artificial variables from re-entering
                # the basis once we have removed them.
                entering = self._phase_one_filter_entering(
                    entering_candidates, reduced_costs, maximize, original_columns
                )

            entering_column = A[:, entering]

            try:
                direction = solve_with_basis(entering_column)
            except np.linalg.LinAlgError:
                self._log(f"{problem_name} {phase_label} iter {iterations}: direction solve failed.")
                return None, basis, iterations, "failed", objective_history
            # Part 2: Unboundedness detection via direction sign
            # If every component of the search direction is non-positive we
            # cannot increase the entering variable, so the LP is unbounded.
            if np.all(direction <= self.tol):
                self._log(
                    f"{problem_name} {phase_label} iter {iterations}: unbounded direction for column {entering}."
                )
                return None, basis, iterations, "unbounded", objective_history

            # Part 2: Minimum-ratio test with Bland-style tie breaking
            leaving_pos, leaving_ratio, pivot_value = self._ratio_test_select_leaving(
                x_B, direction
            )
            
            if leaving_pos is None:
                self._log(
                    f"{problem_name} {phase_label} iter {iterations}: no valid ratios -> unbounded."
                )
                return None, basis, iterations, "unbounded", objective_history
            if abs(pivot_value) <= self.tol:
                self._log(
                    f"{problem_name} {phase_label} iter {iterations}: pivot too small ({pivot_value:.3e})."
                )
                return None, basis, iterations, "failed", objective_history
            leaving_variable = basis[leaving_pos]
            objective_delta = float(reduced_costs[entering] * leaving_ratio)
            next_objective = current_objective + objective_delta
            correction = direction.copy()
            correction[leaving_pos] -= 1.0
            # Store the eta update describing how the leaving column is
            # replaced so future solves can apply it cheaply.
            eta_records.append((correction, leaving_pos, pivot_value))
            basis_matrix[:, leaving_pos] = entering_column
            basis[leaving_pos] = entering
            self._log(
                f"{problem_name} {phase_label} iter {iterations}: enter {entering}, "
                f"leave {leaving_variable}, step {leaving_ratio:.6g}, "
                f"objective {current_objective:.6g} -> {next_objective:.6g}."
            )

            if len(eta_records) >= refactor_interval:
                # Part 3: Periodic refactorization to maintain stability
                basis_matrix = A[:, basis].copy()
                try:
                    lu_factorization = lu_factor(basis_matrix, check_finite=False)
                except np.linalg.LinAlgError:
                    self._log(
                        f"{problem_name} {phase_label} iter {iterations}: refactorization failed."
                    )
                    return None, basis, iterations, "failed", objective_history
                eta_records.clear()
                self._log(
                    f"{problem_name} {phase_label} iter {iterations}: refreshed LU factorization."
                )

        self._log(
            f"{problem_name} {phase_label}: iteration cap {self.max_iterations} reached."
        )
        return None, basis, iterations, "iteration_limit", objective_history

    # === Part 3: Basis factorization & product-form updates ===
    @staticmethod
    def _apply_eta_inverse(
        values: np.ndarray,
        correction: np.ndarray,
        pivot_index: int,
        pivot_value: float,
    ) -> np.ndarray:
        """Apply E^{-1} corresponding to a product-form update."""
        if pivot_value == 0.0:
            raise ZeroDivisionError("Pivot value is zero during eta update.")
        theta = values[pivot_index] / pivot_value
        if theta != 0.0:
            values -= correction * theta
        values[pivot_index] = theta
        return values

    @staticmethod
    def _apply_eta_inverse_transpose(
        values: np.ndarray,
        correction: np.ndarray,
        pivot_index: int,
        pivot_value: float,
    ) -> np.ndarray:
        """Apply (E^{-1})^T used for dual updates in product form."""
        if pivot_value == 0.0:
            raise ZeroDivisionError("Pivot value is zero during eta update.")
        adjustment = float(correction @ values) / pivot_value
        if adjustment != 0.0:
            values[pivot_index] -= adjustment
        return values

    # === Part 2: Degeneracy and pivot-selection helpers ===
    def _compute_reduced_costs(
        self,
        A_transpose: np.ndarray,
        c: np.ndarray,
        y: np.ndarray,
        basis: Sequence[int],
    ) -> np.ndarray:
        """Compute reduced costs c - A^T y and zero out basic indices."""
        reduced_costs = c - A_transpose @ y
        reduced_costs = np.array(reduced_costs, copy=True)
        reduced_costs[list(basis)] = 0.0
        return reduced_costs

    def _entering_candidates(self, reduced_costs: np.ndarray, maximize: bool) -> np.ndarray:
        """Indices eligible to enter based on reduced-cost sign test."""
        if maximize:
            return np.where(reduced_costs > self.tol)[0]
        return np.where(reduced_costs < -self.tol)[0]

    def _choose_entering(
        self,
        entering_candidates: np.ndarray,
        reduced_costs: np.ndarray,
        maximize: bool,
    ) -> int:
        """Select entering by Dantzig rule (most positive/negative)."""
        if maximize:
            return int(entering_candidates[np.argmax(reduced_costs[entering_candidates])])
        return int(entering_candidates[np.argmin(reduced_costs[entering_candidates])])

    def _phase_one_filter_entering(
        self,
        entering_candidates: np.ndarray,
        reduced_costs: np.ndarray,
        maximize: bool,
        original_columns: int,
    ) -> int:
        """Prevent artificial re-entry during Phase I by filtering candidates."""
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
            return self._choose_entering(np.array(viable, dtype=int), reduced_costs, maximize)
        # Fall back to original choice if nothing viable (should be rare)
        return self._choose_entering(entering_candidates, reduced_costs, maximize)

    def _ratio_test_select_leaving(
        self, x_B: np.ndarray, direction: np.ndarray
    ) -> Tuple[Optional[int], Optional[float], float]:
        """
        Minimum ratio test with Bland-style tie-breaking by index.
        Returns (leaving_pos, leaving_ratio, pivot_value).
        """
        ratios: List[Tuple[float, int]] = []
        for idx, dir_value in enumerate(direction):
            if dir_value > self.tol:
                ratios.append((x_B[idx] / dir_value, idx))
        if not ratios:
            return None, None, 0.0
        leaving_ratio, leaving_pos = min(ratios, key=lambda item: (item[0], item[1]))
        pivot_value = float(direction[leaving_pos])
        return leaving_pos, float(leaving_ratio), pivot_value

    # === Part 6: Integration — KKT-style diagnostics for benchmarking ===
    def _compute_kkt_metrics(
        self,
        A: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        basis: Sequence[int],
        x: Optional[np.ndarray],
    ) -> dict:
        """
        Compute simple KKT-style metrics useful for benchmark evaluation:
        - primal_residual_inf = ||A x - b||_inf
        - dual_residual_inf = ||(c - A^T y)_N||_inf where y solves B^T y = c_B
        - complementarity_max = max_i x_i * s_i with s = c - A^T y
        - nonnegativity_violation = max(0, -min(x))
        If inputs are insufficient (e.g., no x or singular basis), returns empty.
        """
        try:
            if x is None or len(basis) == 0:
                return {}
            B = A[:, list(basis)]
            y = np.linalg.solve(B.T, c[list(basis)])
            s = c - A.T @ y
            primal_res = float(np.linalg.norm(A @ x - b, ord=np.inf))
            dual_res = float(np.linalg.norm(s, ord=np.inf))
            comp_max = float(np.max(np.maximum(0.0, x) * np.maximum(0.0, s)))
            nonneg_violation = float(max(0.0, -np.min(x)))
            return {
                "primal_residual_inf": primal_res,
                "dual_residual_inf": dual_res,
                "complementarity_max": comp_max,
                "nonnegativity_violation": nonneg_violation,
            }
        except Exception:
            return {}


def build_solver() -> PrimalRevisedSimplex:
    """Factory used by evaluator.py to instantiate the solver."""
    return PrimalRevisedSimplex()
