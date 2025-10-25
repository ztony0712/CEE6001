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
                }
                for run in record.solver_runs
            ],
        }
        serializable.append(entry)
    destination.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def run(config_path: Path, json_output: Optional[Path]) -> int:
    config = BenchmarkConfig.from_file(config_path)
    results = run_benchmark(config)
    print_summary(results)
    if json_output:
        save_json(results, json_output)
        print(f"Wrote JSON results to {json_output}")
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
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Configuration file not found: {config_path}")
        return 1

    json_output = Path(args.json_output) if args.json_output else None
    try:
        return run(config_path, json_output)
    except Exception as exc:
        print(f"Benchmark failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
