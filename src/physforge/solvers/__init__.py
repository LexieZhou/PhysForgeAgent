"""Solver backends (they see only the SolverView)."""

from physforge.solvers.base import Oracle, SolverBackend
from physforge.solvers.native import NativeSolver

__all__ = ["NativeSolver", "Oracle", "SolverBackend"]
