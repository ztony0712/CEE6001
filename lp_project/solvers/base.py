from __future__ import annotations

import time

from ..interfaces import SolverBackend, SolverResult, StandardFormLP


class SolverError(RuntimeError):
    """Raised when a solver fails unexpectedly."""


class SolverAdapter(SolverBackend):
    """
    Thin wrapper that measures runtime and normalizes exception handling.
    """

    name: str

    def __init__(self, name: str) -> None:
        self.name = name

    def solve(self, problem: StandardFormLP) -> SolverResult:
        start = time.perf_counter()
        try:
            result = self._solve_impl(problem)
        except SolverError:
            raise
        except Exception as exc:  # pragma: no cover - solver specific
            raise SolverError(f"{self.name} failed: {exc}") from exc

        elapsed = time.perf_counter() - start
        # Normalise runtime reporting.
        if result.runtime != elapsed:
            result.extras.setdefault("reported_runtime", result.runtime)
            result.runtime = elapsed
        result.extras.setdefault("solver", self.name)
        return result

    def _solve_impl(self, problem: StandardFormLP) -> SolverResult:
        raise NotImplementedError


__all__ = [
    "SolverAdapter",
    "SolverError",
]
