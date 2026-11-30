"""S3: render the challenge with the solver (Run A and Run B).

Run A: setup + challenge question -> the final answer function.
Run B: one conversation over cp1..cpN then final; after each item the solver is told the *value*
of its standard answer (oracle carryover), never the reference derivation.

Writes ``solver_view.json`` (exactly what the solver saw) and both trajectories before returning.
"""

from __future__ import annotations

from dataclasses import dataclass

from physforge.pipeline.artifacts import RoundPaths, save_trajectory, write_json
from physforge.schemas.challenge import (
    Challenge,
    FunctionItem,
    NumericSpec,
    RubricItem,
    SetItem,
    SymbolicSpec,
)
from physforge.schemas.run import Trajectory
from physforge.schemas.values import Complex, NumericValue
from physforge.solvers.base import Oracle, SolverBackend


class OracleError(ValueError):
    """The rubric item has no value that can be shown to the solver."""


def format_number(value: NumericValue) -> str:
    if isinstance(value, Complex):
        return f"{value.re!r}{value.im:+}j" if value.im else repr(value.re)
    if isinstance(value, list):
        return "[" + ", ".join(format_number(v) for v in value) + "]"
    return repr(float(value))


def _format_spec(spec: NumericSpec | SymbolicSpec) -> str:
    if isinstance(spec, SymbolicSpec):
        return spec.standard_answer
    return format_number(spec.standard_answer)


def oracle_value(item: RubricItem) -> str:
    """The standard answer's value as text: numbers, an expression, or reference values."""
    if isinstance(item, SetItem):
        return "[" + ", ".join(_format_spec(e) for e in item.elements) + "]"
    if isinstance(item, FunctionItem):
        if item.expected_outputs is None:
            raise OracleError(f"{item.item_id}: expected_outputs not computed")
        rows = []
        for kwargs, out in zip(item.test_inputs, item.expected_outputs, strict=True):
            args = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
            rows.append(f"{item.function_name}({args}) = {format_number(out)}")
        return "reference values:\n" + "\n".join(rows)
    return _format_spec(item)


def make_oracle(challenge: Challenge) -> Oracle:
    def oracle(item_id: str) -> str:
        return oracle_value(challenge.rubric.get(item_id))

    return oracle


@dataclass
class RenderResult:
    run_a: Trajectory
    run_b: Trajectory


async def render_challenge(
    challenge: Challenge, solver: SolverBackend, paths: RoundPaths
) -> RenderResult:
    view = challenge.solver_view()
    write_json(paths.solver_view, view)
    run_a = await solver.run_whole(view)
    save_trajectory(paths.run_a, run_a)
    run_b = await solver.run_checkpoints(view, make_oracle(challenge))
    save_trajectory(paths.run_b, run_b)
    return RenderResult(run_a=run_a, run_b=run_b)
