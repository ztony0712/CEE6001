from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from lp_project.config import BenchmarkConfig
from lp_project.evaluator import run_benchmark


def format_float(value: Optional[float], precision: int = 6) -> str:
    if value is None:
        return "-"
    return f"{value:.{precision}g}"


def print_summary(results):
    for record in results:
        header = f"Problem {record.name}"
        if record.optimal_value is not None:
            header += f" (reference={record.optimal_value:.6g})"
        print(header)
        if record.load_error:
            print(f"  load error: {record.load_error}")
            continue
        for run in record.solver_runs:
            runtime = format_float(run.runtime, precision=5)
            gap = format_float(run.objective_gap, precision=5)
            iterations = "-" if run.iterations is None else str(run.iterations)
            objective = format_float(run.objective_value, precision=8)
            message = f" | {run.message}" if run.message else ""
            print(
                f"  {run.solver:24s} status={run.status:12s} "
                f"obj={objective:>12s} gap={gap:>12s} "
                f"time={runtime:>8s}s iters={iterations}{message}"
            )
        print()


def save_json(results, destination: Path) -> None:
    serializable = []
    for record in results:
        entry = {
            "name": record.name,
            "path": str(record.path),
            "optimal_value": record.optimal_value,
            "load_error": record.load_error,
            "runs": [
                {
                    "solver": run.solver,
                    "status": run.status,
                    "objective_value": run.objective_value,
                    "objective_gap": run.objective_gap,
                    "iterations": run.iterations,
                    "runtime": run.runtime,
                    "message": run.message,
                    "objective_history": run.objective_history,
                }
                for run in record.solver_runs
            ],
        }
        serializable.append(entry)
    destination.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def _sanitize_plot_name(problem: str, solver: str) -> str:
    base = f"{problem}_{solver}".replace(" ", "_")
    safe_chars = []
    for ch in base:
        safe_chars.append(ch if ch.isalnum() or ch in "._-" else "_")
    return "".join(safe_chars) + ".png"


def save_objective_plots(results, destination: Path) -> None:
    try:
        from matplotlib import pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "matplotlib is required for --objective-plot-dir but is not installed."
        ) from exc

    destination.mkdir(parents=True, exist_ok=True)
    plot_count = 0
    for record in results:
        for run in record.solver_runs:
            history = run.objective_history
            if not history:
                continue
            plot_count += 1
            iterations = list(range(1, len(history) + 1))
            fig, ax = plt.subplots()
            ax.plot(iterations, history, marker="o", linewidth=1.3)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Objective value")
            ax.set_title(f"{record.name} – {run.solver}")
            ax.grid(True, linestyle="--", alpha=0.4)
            filename = _sanitize_plot_name(record.name, run.solver)
            fig.savefig(destination / filename, dpi=150, bbox_inches="tight")
            plt.close(fig)
    if plot_count:
        print(f"Saved {plot_count} objective plot(s) to {destination}")
    else:
        print("No objective histories available; no plots were generated.")


def run(
    config_path: Path,
    json_output: Optional[Path],
    objective_plot_dir: Optional[Path],
) -> int:
    config = BenchmarkConfig.from_file(config_path)
    results = run_benchmark(config)
    print_summary(results)
    if json_output:
        save_json(results, json_output)
        print(f"Wrote JSON results to {json_output}")
    if objective_plot_dir:
        save_objective_plots(results, objective_plot_dir)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark linear programming solvers on Netlib data."
    )
    parser.add_argument(
        "--config",
        default="benchmark_config.json",
        help="Path to benchmark configuration file (default: benchmark_config.json).",
    )
    parser.add_argument(
        "--json-output",
        help="Optional path to write detailed results as JSON.",
    )
    parser.add_argument(
        "--objective-plot-dir",
        help="Optional directory to save objective-vs-iteration plots (PNG).",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Configuration file not found: {config_path}")
        return 1

    json_output = Path(args.json_output) if args.json_output else None
    plot_dir = Path(args.objective_plot_dir) if args.objective_plot_dir else None
    try:
        return run(config_path, json_output, plot_dir)
    except Exception as exc:
        print(f"Benchmark failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
