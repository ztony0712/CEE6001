from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import pulp  # type: ignore

from .standard_form import StandardFormConversionError, convert_pulp_problem


def load_standard_form(path: Path):
    """Load an MPS file via PuLP and convert it into standard form data."""
    problem = pulp.LpProblem.fromMPS(str(path))
    if isinstance(problem, tuple):
        _, problem = problem  # PuLP may return (status, problem) in older versions.

    try:
        return convert_pulp_problem(problem)
    except StandardFormConversionError as exc:
        raise RuntimeError(f"Failed to convert {path.name} to standard form: {exc}")


def load_optimal_objectives(summary_path: Path) -> Dict[str, float]:
    """Return optimal objectives keyed by both original and lowercase names."""
    mapping: Dict[str, float] = {}
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_name = row.get("name", "")
            name = str(raw_name).strip()
            if not name:
                continue

            value_field = row.get("optimal_value")
            value_text = str(value_field).strip() if value_field is not None else ""
            if not value_text:
                continue

            numeric_part = value_text.split()[0].replace("D", "E").replace("d", "E")
            try:
                value = float(numeric_part)
            except ValueError:
                continue

            mapping[name] = value
            mapping[name.lower()] = value

    if not mapping:
        raise ValueError(f"No entries parsed from summary table {summary_path}")
    return mapping

