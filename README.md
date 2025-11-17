# Testing Instructions

This repository benchmarks the custom primal revised simplex solver against reference solvers on a subset of the Netlib LP collection. Follow the steps below to reproduce the tests and inspect their results.

## 0. Set up Gurobi
To run the last three large cases, you need to put Gurobi license file in same directory of this project. This is because Gurobi free version can't be used to solve large LP problem.

## 1. Set up the Python environment
- Install the conda environment: `conda env create -f environment.yml`
- Activate it: `conda activate primal_simplex`
- Install the solver dependencies (and optional GUROBI interface): `pip install -r requirements.txt`

## 2. Run the benchmark test suite
The `test.py` script orchestrates loading the Netlib problems listed in `benchmark_config.json`, calls each solver, and prints a per-problem summary.

```bash
python test.py \
  --config benchmark_config.json \
  --json-output output.json \
  --objective-plot-dir objective_plots
```

- `--config` defaults to `benchmark_config.json`; edit that file to add/remove Netlib problems or solvers.
- `--json-output` writes the structured benchmark results to `output.json` for later analysis (omit if not needed).
- `--objective-plot-dir` saves iteration-vs-objective PNG plots for runs that record objective histories.

## 3. Inspect the results
- Read the console summary to check solver status, objective value, gap, runtime, and iteration counts.
- Review `output.json` for machine-readable records of every solver run.
- If plots were requested, open the PNG files in `objective_plots/` to visualize convergence behavior.

Re-run step 2 after modifying solver implementations (for example, `lp_project/solvers/primal_revised_simplex.py`) to validate changes against the captured benchmarks.
