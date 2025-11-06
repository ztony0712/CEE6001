# Linear Programming Benchmark Toolkit

This repo compares a pure-Python primal simplex implementation against optional commercial solvers on Netlib LP benchmarks. The workflow converts MPS files into a consistent standard form, runs each configured solver, and reports status, objective gaps, and iteration counts.

## Project Layout

- `lp_project/` &mdash; Python package with configuration helpers, data loaders, solver adapters, and the in-repo simplex implementation.
- `netlib_lp_data/` &mdash; Netlib MPS instances. Use `download_netlib_lp.sh` after compiling `emps` to populate the directory.
- `tools/summary_to_csv.py` &mdash; Utility that filters `lp_summary_table.txt` into `lp_summary_table.csv`, keeping only problems with matching `.mps` files.
- `test.py` &mdash; CLI entry point that orchestrates a benchmark run using JSON or command-line options.

## Features

- Two-phase primal simplex (dense tableau) solver with extensive inline commentary for educational purposes.
- Optional Gurobi adapter when `gurobipy` and a valid licence are present.
- Configurable benchmark selection covering which Netlib problems and solvers to execute.
- Automatic comparison against reference optimal values pulled from `lp_summary_table.csv`.
- Structured runtime output plus optional JSON export for downstream analysis.

## Getting Started
0. **Download Dataset**
https://drive.google.com/drive/folders/1QISPKz83QvoWoRlMaO1c8ibjMEAs_dxZ?usp=sharing

1. **Install dependencies**
   ```bash
   pip install numpy pulp
   # Optional: pip install gurobipy
   ```
2. **Prepare Netlib data**
   ```bash
   ./download_netlib_lp.sh lp_summary_table.txt netlib_lp_data
   python tools/summary_to_csv.py --table lp_summary_table.txt --data-dir netlib_lp_data
   ```
3. **Run the benchmark**
   ```bash
   python test.py --config benchmark_config.json
   ```
   Append `--json-output results.json` to capture full solver traces.

## Configuration

`benchmark_config.json` controls the dataset and solver selection:

- `data.data_dir` / `data.summary_table` &mdash; Paths to the MPS directory and CSV summary.
- `data.problems` &mdash; Optional list of problem stems (leave empty to include all).
- `data.limit` &mdash; Numeric cap on the number of problems processed.
- `solvers` &mdash; Flags for each registered backend.

Adjust these values manually or supply an alternate JSON file via `--config`.

## Development Notes

- The `lp_project` package is formatted with consistent docstrings and comments to clarify each transformation without obscuring the underlying maths.
- Run `python -m compileall lp_project` or the provided CLI command to verify syntax.
- Regenerate the CSV summary after updating the Netlib dataset to keep the benchmark set aligned with available `.mps` files.

## License

This project is provided for academic and benchmarking purposes. Refer to solver-specific licences (e.g., Gurobi) before enabling optional adapters.
