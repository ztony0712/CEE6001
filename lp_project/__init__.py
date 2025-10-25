"""
Linear programming benchmarking toolkit for Netlib dataset evaluation.

Exposes shared dataclasses and loader utilities that sit on top of the Netlib
MPS collection bundled with this project.
"""

# Re-export to avoid repetitive imports in the CLI and tests.
from .interfaces import SolverResult

__all__ = ["SolverResult"]
