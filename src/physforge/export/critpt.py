"""Export a pool as CritPt-style rows (JSONL, loadable with ``datasets.load_dataset("json")``).

Schema checked against the public ``CritPt-Benchmark/CritPt`` dataset on 2026-12-03 (70 rows,
parquet): columns ``problem_id, problem_type, problem_index, problem_description, code_template,
answer_code, answer_only_code, testcases, metadata_notebook_path, metadata_problem_setup,
metadata_tag``. Every public row is a ``main`` problem; the description is ``# Problem setup:``
followed by ``# Main problem:``; the template is ``def answer(...)`` with an r-docstring
(Inputs / Outputs) and a "FILL IN YOUR RESULTS BELOW" block; the public release withholds answers
(``answer_code`` equals the template, ``answer_only_code`` and ``testcases`` are empty).

We write one row per graded item: ``main`` for the final question and ``checkpoint`` rows
(``problem_index`` = k) for checkpoints (our extension: the public set has no checkpoint rows).

- **public**: CritPt's columns only, answers withheld exactly as CritPt does; no anchor paper or
  reference solution (they would let a model look the answer up).
- **internal**: ``answer_code`` = the reference implementation with an ``answer()`` wrapper,
  ``answer_only_code`` = the standard answer alone, ``testcases`` = the grading spec (JSON), plus
  ``metadata_*`` columns: quality, difficulty, rescue flag, cross-check, anchor, problem types,
  the reference solution with citations, and the challenge id.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from physforge.schemas.base import FINAL_ITEM_ID, checkpoint_index
from physforge.schemas.challenge import (
    AnswerTemplate,
    Challenge,
    FunctionItem,
    NumericSpec,
    RubricItem,
    SetItem,
    SymbolicSpec,
)
from physforge.schemas.final import FinalRecord
from physforge.schemas.labels import AnswerForm
from physforge.solvers.native import template_params

CRITPT_COLUMNS = (
    "problem_id",
    "problem_type",
    "problem_index",
    "problem_description",
    "code_template",
    "answer_code",
    "answer_only_code",
    "testcases",
    "metadata_notebook_path",
    "metadata_problem_setup",
    "metadata_tag",
)
FILL_IN = "    # ------------------ FILL IN YOUR RESULTS BELOW ------------------"
FILL_END = "    # ---------------------------------------------------------------"
OUTPUT_HINT = {
    AnswerForm.NUMERIC: "float (or list of floats / complex numbers, as described above)",
    AnswerForm.SYMBOLIC: "sympy expression (or a string sympy parses) in the symbols named above",
    AnswerForm.FUNCTION: "float, the value of the requested quantity at the given inputs",
    AnswerForm.SET: "list, the requested quantities in the order given above",
}


@dataclass
class ExportResult:
    public: list[dict[str, Any]]
    internal: list[dict[str, Any]]
    challenge_ids: list[str]


# --- text ------------------------------------------------------------------------------------


def problem_setup(ch: Challenge) -> str:
    c = ch.task.conventions
    conv = [f"- Units: {c.units}", f"- Signs: {c.signs}", f"- Normalization: {c.normalization}"]
    conv += [f"- {o}" for o in c.other]
    return "\n\n# Problem setup:\n" + ch.task.setup.strip() + "\n\nConventions:\n" + "\n".join(conv)


def problem_description(ch: Challenge, item_id: str) -> str:
    setup = problem_setup(ch)
    k = checkpoint_index(item_id)
    if k is None:
        return f"{setup}\n\n# Main problem:\n\n{ch.task.challenge_question.strip()}\n"
    question = next(cp.question for cp in ch.task.checkpoints if cp.item_id == item_id)
    return f"{setup}\n\n# Checkpoint {k}:\n\n{question.strip()}\n"


def code_template(t: AnswerTemplate) -> str:
    sig = t.signature.strip().replace(f"def {t.function_name}(", "def answer(", 1)
    params = template_params(t)
    inputs = "\n".join(f"    {p}" for p in params) if params else "    None"
    body = "\n".join(f"    {line}".rstrip() for line in t.docstring.strip().splitlines())
    return (
        f'{sig}\n    r"""\n{body}\n\n    Inputs\n    ----------\n{inputs}\n\n'
        f"    Outputs\n    ----------\n    result: {OUTPUT_HINT[t.answer_form]}\n"
        f'    """\n{FILL_IN}\n    result = ...\n{FILL_END}\n\n    return result\n'
    )


# --- answers (internal only) -----------------------------------------------------------------


def py_literal(value: Any) -> str:
    """A JSON-dumped numeric value as Python source; complex {"re", "im"} -> complex(re, im)."""
    if isinstance(value, dict):
        return f"complex({float(value['re'])!r}, {float(value['im'])!r})"
    if isinstance(value, list):
        return "[" + ", ".join(py_literal(v) for v in value) + "]"
    return repr(float(value))


def _spec_code(spec: NumericSpec | SymbolicSpec) -> str:
    if isinstance(spec, SymbolicSpec):
        return f"sympy.sympify({spec.standard_answer!r})"
    return py_literal(spec.model_dump(mode="json")["standard_answer"])


def _wrapper(name: str) -> str:
    return f"\n\n\ndef answer(*args, **kwargs):\n    return {name}(*args, **kwargs)\n"


def answer_only_code(item: RubricItem) -> str:
    if isinstance(item, FunctionItem):
        return item.reference_impl.rstrip() + _wrapper(item.function_name)
    if isinstance(item, SetItem):
        value = "[" + ", ".join(_spec_code(e) for e in item.elements) + "]"
    else:
        assert isinstance(item, NumericSpec | SymbolicSpec)
        value = _spec_code(item)
    head = "import sympy\n\n\n" if "sympy." in value else ""
    return f"{head}def answer():\n    return {value}\n"


def answer_code(ch: Challenge, t: AnswerTemplate) -> str:
    return ch.reference.answer_code.rstrip() + _wrapper(t.function_name)


def testcases(item: RubricItem) -> str:
    data = item.model_dump(mode="json", exclude_none=True)
    for k in ("item_id", "description", "cross_checked", "cross_check_method", "reference_impl"):
        data.pop(k, None)
    return json.dumps(data, ensure_ascii=False)


# --- rows ------------------------------------------------------------------------------------


def _ordered(row: dict[str, Any]) -> dict[str, Any]:
    """CritPt's columns first, in CritPt's order, then our ``metadata_*`` extras."""
    extra = [k for k in row if k not in CRITPT_COLUMNS]
    return {k: row[k] for k in (*CRITPT_COLUMNS, *extra)}


def _problem_id(cid: str, item_id: str) -> str:
    k = checkpoint_index(item_id)
    return f"{cid}_main" if k is None else f"{cid}_checkpoint_{k}"


def rows_for(
    final: FinalRecord, *, subfield: str = "", source: str = ""
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ch = final.challenge
    public: list[dict[str, Any]] = []
    internal: list[dict[str, Any]] = []
    order = [FINAL_ITEM_ID] + [cp.item_id for cp in ch.task.checkpoints]
    reference = json.dumps(
        {
            "steps": [s.model_dump(mode="json", exclude_none=True) for s in ch.reference.steps],
            "answer_steps": ch.reference.answer_steps,
            "consistency_check": ch.reference.consistency_check.model_dump(mode="json"),
        },
        ensure_ascii=False,
    )
    for item_id in order:
        t = ch.task.template(item_id)
        item = ch.rubric.get(item_id)
        template = code_template(t)
        ast.parse(template)  # a malformed template is a bug, never exported
        k = checkpoint_index(item_id)
        base = {
            "problem_id": _problem_id(ch.challenge_id, item_id),
            "problem_type": "main" if k is None else "checkpoint",
            "problem_index": k,
            "problem_description": problem_description(ch, item_id),
            "code_template": template,
            "metadata_problem_setup": problem_setup(ch),
            "metadata_tag": subfield,
        }
        public.append(
            _ordered(
                base
                | {
                    "answer_code": template,  # withheld, as in the public CritPt release
                    "answer_only_code": None,
                    "testcases": None,
                    "metadata_notebook_path": "",
                }
            )
        )
        internal.append(
            _ordered(
                base
                | {
                    "answer_code": answer_code(ch, t),
                    "answer_only_code": answer_only_code(item),
                    "testcases": testcases(item),
                    "metadata_notebook_path": source,
                    "metadata_challenge_id": ch.challenge_id,
                    "metadata_item_id": item_id,
                    "metadata_answer_form": str(t.answer_form),
                    "metadata_quality": str(final.quality),
                    "metadata_difficulty": str(final.difficulty),
                    "metadata_rescued_by_strong_solver": final.rescued_by_strong_solver,
                    "metadata_cross_checked": item.cross_checked,
                    "metadata_cross_check_method": item.cross_check_method,
                    "metadata_anchor": ch.anchor_ids,
                    "metadata_problem_types": [str(p) for p in ch.problem_types],
                    "metadata_rounds_used": final.rounds_used,
                    "metadata_reference_solution": reference,
                }
            )
        )
    return public, internal


def subfield_of(final: FinalRecord, runs_dir: Path | None) -> str:
    if runs_dir is None:
        return ""
    req = runs_dir / final.challenge.request_id / "request.json"
    if req.is_file():
        return str(json.loads(req.read_text()).get("subfield", ""))
    return ""


def export_pool(pool_dir: Path, *, runs_dir: Path | None = None) -> ExportResult:
    public: list[dict[str, Any]] = []
    internal: list[dict[str, Any]] = []
    ids: list[str] = []
    for path in sorted(Path(pool_dir).glob("*.json")):
        final = FinalRecord.model_validate_json(path.read_text(encoding="utf-8"))
        pub, inn = rows_for(final, subfield=subfield_of(final, runs_dir), source=str(path))
        public += pub
        internal += inn
        ids.append(final.challenge.challenge_id)
    return ExportResult(public, internal, ids)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


DATASET_CARD = """---
license: other
configs:
- config_name: public
  data_files: public.jsonl
- config_name: internal
  data_files: internal.jsonl
---

# PhysForge export ({pool} pool, {n_challenges} challenges, {n_rows} rows)

CritPt-style research physics problems synthesized by PhysForge from arXiv papers.
Columns follow the public `CritPt-Benchmark/CritPt` dataset: {columns}.

- `public.jsonl`: answers withheld exactly as in the public CritPt release (`answer_code` is the
  template; `answer_only_code` and `testcases` are empty). No source paper is named.
- `internal.jsonl` (keep private): runnable `answer_code`, `answer_only_code`, the grading spec in
  `testcases`, and `metadata_*` columns (quality, difficulty, anchor paper, reference solution).

One row per graded item: `problem_type` is `main` for the final question and `checkpoint`
(with `problem_index`) for checkpoints — an extension, the public CritPt set has main rows only.
Every answer function is `answer(...)`; grading is deterministic (see `testcases`).

```python
from datasets import load_dataset
ds = load_dataset("json", data_files="public.jsonl", split="train")
```

Exported {created}. Challenges: {ids}.
"""


def write_export(result: ExportResult, out_dir: Path, *, pool: str, created: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pub, inn = out_dir / "public.jsonl", out_dir / "internal.jsonl"
    write_jsonl(pub, result.public)
    write_jsonl(inn, result.internal)
    card = out_dir / "README.md"
    card.write_text(
        DATASET_CARD.format(
            pool=pool,
            n_challenges=len(result.challenge_ids),
            n_rows=len(result.public),
            columns=", ".join(f"`{c}`" for c in CRITPT_COLUMNS),
            created=created,
            ids=", ".join(result.challenge_ids) or "none",
        ),
        encoding="utf-8",
    )
    return [pub, inn, card]
