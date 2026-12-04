"""CritPt export: exact public schema, no answer leaks, runnable internal answers."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest
import sympy

from physforge.export.critpt import CRITPT_COLUMNS, export_pool, rows_for, write_export
from physforge.pipeline.artifacts import write_json
from physforge.pipeline.validation import answers_in_text
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.schemas.final import FinalRecord
from physforge.solvers.native import template_params
from tests.golden import load_golden

GOLDEN = ["g1_coupled_oscillators", "g2_spin1_chain", "g3_trapped_bec"]  # numeric, symbolic,
# function (g2 cp2) and set (g3 final) items


PRINT_ONE = "print(json.dumps(str(v) if isinstance(v, sympy.Basic) else v, default=str))"
PRINT_SET = "print(json.dumps([str(x) if isinstance(x, sympy.Basic) else x for x in v]))"


def final(name: str) -> FinalRecord:
    return FinalRecord(
        challenge=load_golden(name),
        quality="validated",
        difficulty="hard",
        rounds_used=1,
        reference_agrees_with_paper=True,
    )


@pytest.fixture
def pool(tmp_path: Path) -> Path:
    d = tmp_path / "pools" / "validated"
    for name in GOLDEN:
        write_json(d / f"{name}.json", final(name))
    req = tmp_path / "runs" / "golden" / "request.json"
    req.parent.mkdir(parents=True)
    req.write_text(json.dumps({"subfield": "quant-ph"}))
    return d


def test_public_rows_match_critpt_exactly(pool: Path, tmp_path: Path):
    res = export_pool(pool, runs_dir=tmp_path / "runs")
    assert res.challenge_ids == GOLDEN
    n_items = sum(len(load_golden(n).task.item_ids) for n in GOLDEN)
    assert len(res.public) == len(res.internal) == n_items
    for row in res.public:
        assert tuple(row) == CRITPT_COLUMNS
        assert row["answer_code"] == row["code_template"]  # withheld, like the public CritPt
        assert row["answer_only_code"] is None and row["testcases"] is None
        assert row["metadata_notebook_path"] == "" and row["metadata_tag"] == "quant-ph"
        assert row["problem_description"].startswith("\n\n# Problem setup:\n")
    g1 = [r for r in res.public if r["problem_id"].startswith("g1_")]
    assert [(r["problem_id"], r["problem_type"], r["problem_index"]) for r in g1] == [
        ("g1_coupled_oscillators_main", "main", None),
        ("g1_coupled_oscillators_checkpoint_1", "checkpoint", 1),
        ("g1_coupled_oscillators_checkpoint_2", "checkpoint", 2),
    ]
    assert "# Main problem:" in g1[0]["problem_description"]
    assert "# Checkpoint 2:" in g1[2]["problem_description"]


@pytest.mark.parametrize("name", GOLDEN)
def test_public_rows_leak_no_answers_or_sources(name: str):
    fr = final(name)
    public, _ = rows_for(fr)
    text = json.dumps(public, ensure_ascii=False)
    for item in fr.challenge.rubric.items:
        assert answers_in_text(item, text) == [], item.item_id
        if getattr(item, "expected_outputs", None):
            assert json.dumps(item.model_dump(mode="json")["expected_outputs"][0]) not in text
    assert fr.challenge.reference.answer_code.strip()[:80] not in text
    assert "metadata_anchor" not in text and fr.challenge.anchor_ids[0] not in text


@pytest.mark.parametrize("name", GOLDEN)
def test_templates_are_valid_answer_functions(name: str):
    ch = load_golden(name)
    public, _ = rows_for(final(name))
    for row, item_id in zip(
        public, ["final"] + [c.item_id for c in ch.task.checkpoints], strict=True
    ):
        tree = ast.parse(row["code_template"])
        [fn] = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        assert fn.name == "answer"
        want = template_params(ch.task.template(item_id))
        assert [a.arg for a in fn.args.args] == want
        assert "FILL IN YOUR RESULTS BELOW" in row["code_template"]


@pytest.mark.skipif(not LocalSandbox.can_block_network(), reason="needs macOS sandbox-exec")
@pytest.mark.parametrize("name", GOLDEN)
async def test_internal_answers_reproduce_the_standard_answers(name: str):
    ch = load_golden(name)
    _, internal = rows_for(final(name))
    async with LocalSandbox(network=False) as sb:  # our own golden code: trusted
        for row in internal:
            item = ch.rubric.get(row["metadata_item_id"])
            spec = json.loads(row["testcases"])
            for field in ("answer_only_code", "answer_code"):
                call = "answer()"
                if spec["form"] == "function":
                    call = f"[answer(**kw) for kw in {spec['test_inputs']!r}]"
                printer = PRINT_SET if spec["form"] == "set" else PRINT_ONE
                code = row[field] + f"\nimport json, sympy\nv = {call}\n" + printer
                res = await sb.run_python(code, timeout_s=60)
                assert res.ok, (row["problem_id"], field, res.stderr[-500:])
                got = json.loads(res.stdout.strip().splitlines()[-1])
                _check(item.form, spec, got, (row["problem_id"], field))


def _close(a: float, b: float, spec: dict) -> bool:  # type: ignore[type-arg]
    return math.isclose(
        a, b, rel_tol=max(spec.get("rtol", 1e-6), 1e-9), abs_tol=spec.get("atol", 0)
    )


def _check(form: str, spec: dict, got: object, where: object) -> None:  # type: ignore[type-arg]
    if form == "numeric":
        want = spec["standard_answer"]
        if isinstance(want, list):
            assert all(_close(x, y, spec) for x, y in zip(got, want, strict=True)), where  # type: ignore[arg-type]
        else:
            assert _close(float(got), float(want), spec), where  # type: ignore[arg-type]
    elif form == "symbolic":
        assert sympy.simplify(sympy.sympify(got) - sympy.sympify(spec["standard_answer"])) == 0, (
            where
        )
    elif form == "function":
        assert all(
            _close(x, y, spec) for x, y in zip(got, spec["expected_outputs"], strict=True)
        ), where  # type: ignore[arg-type]
    else:
        for x, e in zip(got, spec["elements"], strict=True):  # type: ignore[arg-type]
            _check(e["form"], e, x, where)


def test_write_export_files(pool: Path, tmp_path: Path):
    res = export_pool(pool)
    out = tmp_path / "exp"
    paths = write_export(res, out, pool="validated", created="2026-12-03T00:00:00")
    assert [p.name for p in paths] == ["public.jsonl", "internal.jsonl", "README.md"]
    lines = (out / "public.jsonl").read_text().splitlines()
    assert len(lines) == len(res.public) and json.loads(lines[0])["problem_type"] == "main"
    card = (out / "README.md").read_text()
    assert "config_name: public" in card and "g3_trapped_bec" in card
