from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence

import numpy as np


@dataclass(slots=True)
class StandardFormLP:
    """
    Linear program in standard form suitable for primal simplex implementations.

    The model is expressed as:
        minimize    c^T x
        subject to  A x = b
                    x >= 0
    """

    name: str
    c: np.ndarray
    A: np.ndarray
    b: np.ndarray
    variable_names: Sequence[str]
    constraint_names: Sequence[str]
    basis: Optional[Sequence[int]] = None
    sense: str = "min"
    objective_constant: float = 0.0
    original_variable_names: Sequence[str] = ()
    reconstruction_matrix: Optional[np.ndarray] = None
    reconstruction_offset: Optional[np.ndarray] = None

    def copy(self) -> "StandardFormLP":
        """Return a defensive copy so solvers can mutate their working arrays."""
        return StandardFormLP(
            name=self.name,
            c=self.c.copy(),
            A=self.A.copy(),
            b=self.b.copy(),
            variable_names=tuple(self.variable_names),
            constraint_names=tuple(self.constraint_names),
            basis=None if self.basis is None else tuple(self.basis),
            sense=self.sense,
            objective_constant=float(self.objective_constant),
            original_variable_names=tuple(self.original_variable_names),
            reconstruction_matrix=None
            if self.reconstruction_matrix is None
            else self.reconstruction_matrix.copy(),
            reconstruction_offset=None
            if self.reconstruction_offset is None
            else self.reconstruction_offset.copy(),
        )


@dataclass(slots=True)
class SolverResult:
    """Outcome produced by a solver backend."""

    status: str
    objective_value: Optional[float]
    solution: Optional[np.ndarray]
    runtime: float
    iterations: Optional[int] = None
    message: Optional[str] = None
    extras: Dict[str, object] = field(default_factory=dict)
    objective_history: Optional[List[float]] = None


class SolverBackend(Protocol):
    name: str

    def solve(self, problem: StandardFormLP) -> SolverResult:
        ...
