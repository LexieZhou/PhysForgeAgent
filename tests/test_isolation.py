"""Information isolation: the solver sees the task prompt and nothing else."""

from __future__ import annotations

import types
import typing
from typing import Any, get_args, get_origin

import pytest
from pydantic import BaseModel, ValidationError

from physforge.schemas import (
    Anchor,
    Challenge,
    PaperIndex,
    ReferenceSolution,
    Rubric,
    SolverView,
)
from physforge.schemas.challenge import (
    FunctionItem,
    NumericItem,
    PaperConsistencyCheck,
    SetItem,
    SymbolicItem,
)
from tests.factories import SECRET_ANSWER, SECRET_PAPER, SECRET_STEP, make_challenge

FORBIDDEN_TYPES: set[type] = {
    Anchor,
    Challenge,
    PaperIndex,
    ReferenceSolution,
    Rubric,
    NumericItem,
    SymbolicItem,
    FunctionItem,
    SetItem,
    PaperConsistencyCheck,
}


def _model_types(annotation: Any, seen: set[type]) -> None:
    """Collect every BaseModel type reachable from an annotation."""
    if isinstance(annotation, typing.TypeAliasType):
        annotation = annotation.__value__
    origin = get_origin(annotation)
    if origin is not None or isinstance(annotation, types.UnionType):
        for arg in get_args(annotation):
            _model_types(arg, seen)
        return
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        if annotation in seen:
            return
        seen.add(annotation)
        for field in annotation.model_fields.values():
            _model_types(field.annotation, seen)


def test_solver_view_has_no_hidden_types() -> None:
    reachable: set[type] = set()
    _model_types(SolverView, reachable)
    leaked = reachable & FORBIDDEN_TYPES
    assert not leaked, f"SolverView can reach hidden types: {leaked}"


def test_serialized_view_contains_no_hidden_content() -> None:
    challenge = make_challenge()
    dumped = challenge.solver_view().model_dump_json()
    for marker in (SECRET_ANSWER, SECRET_STEP, SECRET_PAPER):
        assert marker not in dumped
    for key in ("standard_answer", "reference", "rubric", "consistency_check", "expected_outputs"):
        assert f'"{key}"' not in dumped


def test_view_matches_task_prompt() -> None:
    challenge = make_challenge(n_checkpoints=3)
    view = challenge.solver_view()
    assert view.model_dump() == challenge.task.model_dump()


def test_direct_construction_blocked() -> None:
    task = make_challenge().task
    with pytest.raises(ValidationError, match="from_task"):
        SolverView(**task.model_dump())
    with pytest.raises(ValidationError, match="from_task"):
        SolverView.model_validate(task.model_dump())


def test_view_is_frozen() -> None:
    view = make_challenge().solver_view()
    with pytest.raises(ValidationError):
        view.setup = "changed"  # type: ignore[misc]


def test_solver_backends_receive_only_the_view() -> None:
    """Solver entry points take a SolverView (and a value-only oracle), never hidden types."""
    from physforge.solvers import NativeSolver
    from physforge.solvers.base import SolverBackend

    for cls in (SolverBackend, NativeSolver):
        for method in ("run_whole", "run_checkpoints"):
            hints = typing.get_type_hints(getattr(cls, method))
            assert hints.pop("view") is SolverView
            reachable: set[type] = set()
            for annotation in hints.values():
                _model_types(annotation, reachable)
            assert not reachable & FORBIDDEN_TYPES, (cls, method, reachable)
