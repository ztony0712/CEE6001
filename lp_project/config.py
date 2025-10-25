from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass(slots=True)
class SolverSelection:
    """Flags indicating which solver backends should run."""

    primal_revised_simplex: bool = True
    gurobi_simplex: bool = False

    def enabled_names(self) -> List[str]:
        """Return solver identifiers flagged as enabled."""
        return [
            field_name
            for field_name in self.__class__.__dataclass_fields__
            if getattr(self, field_name)
        ]


@dataclass(slots=True)
class DatasetConfig:
    """Configuration for locating Netlib data and selecting problems."""

    data_dir: Path
    summary_table: Path
    problems: List[str] = field(default_factory=list)

    @property
    def active_problems(self) -> List[str]:
        return self.problems


@dataclass(slots=True)
class BenchmarkConfig:
    """Top-level configuration driving a benchmark run."""

    dataset: DatasetConfig
    solvers: SolverSelection

    @classmethod
    def from_dict(cls, data: Dict[str, object], *, base_path: Path) -> "BenchmarkConfig":
        dataset_data = data.get("data") or {}
        solvers_data = data.get("solvers") or {}

        data_dir = Path(dataset_data.get("data_dir", "netlib_lp_data"))
        summary_table = Path(dataset_data.get("summary_table", "lp_summary_table.csv"))
        # if not data_dir.is_absolute():
        #     data_dir = (base_path / data_dir).resolve()
        # if not summary_table.is_absolute():
        #     summary_table = (base_path / summary_table).resolve()

        problems = dataset_data.get("problems", [])
        # if isinstance(problems, str):
        #     problems = [problems]
        # if not isinstance(problems, list):
        #     raise ValueError("Config field 'problems' must be a list of names.")

        dataset = DatasetConfig(
            data_dir=data_dir,
            summary_table=summary_table,
            problems=[str(p).strip() for p in problems if str(p).strip()],
        )

        valid_solver_keys = set(SolverSelection.__dataclass_fields__.keys())
        solver_kwargs = {
            key: bool(value)
            for key, value in solvers_data.items()
            if key in valid_solver_keys
        }
        solver_selection = SolverSelection(**solver_kwargs)

        return cls(
            dataset=dataset,
            solvers=solver_selection,
        )

    @classmethod
    def from_file(cls, path: Path) -> "BenchmarkConfig":
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        return cls.from_dict(data, base_path=path.parent)

