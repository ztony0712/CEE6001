from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from tqdm.auto import tqdm

from .config import BenchmarkConfig
from .interfaces import SolverBackend, SolverResult, StandardFormLP
from .loader import (
    load_optimal_objectives,
    load_standard_form,
)
from .solvers.gurobi_solver import build_solver as build_gurobi
from .solvers.primal_revised_simplex import PrimalRevisedSimplex


SOLVER_BUILDERS = {
    "primal_revised_simplex": lambda: PrimalRevisedSimplex(trace=True),
    "gurobi_simplex": build_gurobi,
}


@dataclass(slots=True)
class SolverRun:
    solver: str
    status: str
    objective_value: Optional[float]
    objective_gap: Optional[float]
    iterations: Optional[int]
    runtime: float
    message: Optional[str] = None
    objective_history: Optional[List[float]] = None


@dataclass(slots=True)
class ProblemBenchmark:
    name: str
    path: Path
    optimal_value: Optional[float]
    solver_runs: List[SolverRun] = field(default_factory=list)
    load_error: Optional[str] = None

    def add_run(self, run: SolverRun) -> None:
        self.solver_runs.append(run)


def _resolve_problem_paths(data_dir: Path, selection: Sequence[str]) -> Dict[str, Path]:
    """Return a mapping from problem name to MPS path honoring an optional selection."""
    mapping: Dict[str, Path] = {}
    if selection:
        for name in selection:
            normalized = name.lower()
            possible = [data_dir / f"{normalized}.mps", data_dir / f"{name}.mps"]
            chosen = next((path for path in possible if path.exists()), None)
            # if chosen is None:
            #     raise FileNotFoundError(f"MPS file for problem '{name}' not found.")
            mapping[name] = chosen
        return mapping

    for file in data_dir.glob("*.mps"):
        mapping[file.stem] = file
    return dict(sorted(mapping.items()))


def _apply_objective_constant(problem: StandardFormLP, result: SolverResult) -> Optional[float]:
    # if result.objective_value is None:
    #     return None
    return result.objective_value + float(problem.objective_constant)


def _solver_builder_map(names: Iterable[str]) -> Dict[str, Callable[[], SolverBackend]]:
    """Return builder callables for the requested solvers."""
    builders: Dict[str, Callable[[], SolverBackend]] = {}
    for name in names:
        builder = SOLVER_BUILDERS.get(name)
        # if builder is None:
        #     raise KeyError(f"No builder registered for solver '{name}'.")
        builders[name] = builder
    return builders


def _benchmark_single_problem(
    name: str,
    path: Path,
    optimum_values: Dict[str, float],
    solver_builders: Dict[str, Callable[[], SolverBackend]],
) -> ProblemBenchmark:
    record = ProblemBenchmark(
        name=name,
        path=path,
        optimal_value=optimum_values.get(name, optimum_values.get(name.lower())),
    )
    try:
        standard_form = load_standard_form(path)
    except Exception as exc:
        record.load_error = str(exc)
        return record

    for solver_name, builder in solver_builders.items():
        solver = builder()

        try:
            result = solver.solve(standard_form.copy())
        except Exception as exc:  # pragma: no cover - solver dependent
            run = SolverRun(
                solver=solver_name,
                status="error",
                objective_value=None,
                objective_gap=None,
                iterations=None,
                runtime=0.0,
                message=str(exc),
            )
            record.add_run(run)
            continue

        final_objective = _apply_objective_constant(standard_form, result)
        gap = None
        if (final_objective is not None and record.optimal_value is not None):
            gap = abs(final_objective - record.optimal_value)

        run = SolverRun(
            solver=solver_name,
            status=result.status,
            objective_value=final_objective,
            objective_gap=gap,
            iterations=result.iterations,
            runtime=result.runtime,
            message=result.message,
            objective_history=result.objective_history,
        )
        record.add_run(run)

    return record


def run_benchmark(config: BenchmarkConfig) -> List[ProblemBenchmark]:
    """Benchmark the configured solvers across the configured Netlib problems."""
    data_dir = config.dataset.data_dir
    optimum_values = load_optimal_objectives(config.dataset.summary_table)
    problems_mapping = _resolve_problem_paths(data_dir, config.dataset.active_problems)
    selected_items = list(problems_mapping.items())
    solver_builders = _solver_builder_map(config.solvers.enabled_names())
    task_count = len(selected_items)

    benchmarks: List[Optional[ProblemBenchmark]] = [None] * task_count
    with tqdm(total=task_count, desc="Benchmarking problems", unit="problem") as progress:
        for index, (name, path) in enumerate(selected_items):
            record = _benchmark_single_problem(
                name,
                path,
                optimum_values,
                solver_builders,
            )
            benchmarks[index] = record
            progress.update(1)

    return [record for record in benchmarks if record is not None]
