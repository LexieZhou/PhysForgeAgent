"""Live S3 + S4 on the sound golden challenges with the configured solver (costs money).

    PHYSFORGE_CONFIG=configs/dev.yaml uv run pytest -m live tests/stages -s

Uses the configured sandbox backend (docker or e2b; never local, since solver code is untrusted).
Artifacts are kept under runs/live-golden-<time>/ for inspection.
"""

from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

from physforge.config import load_config
from physforge.llm import BudgetTracker, CallLogger
from physforge.llm.registry import client_for_role
from physforge.pipeline.artifacts import RunPaths, load_trajectory, write_json
from physforge.sandbox import Sandbox, create_sandbox
from physforge.schemas.base import utcnow
from physforge.solvers import NativeSolver
from physforge.stages.s3_render import render_challenge
from physforge.stages.s4_score import score_runs
from tests.golden import SOUND, load_golden

pytestmark = pytest.mark.live
load_dotenv()

CFG = load_config()
MAX_COST_PER_CHALLENGE = 3.0
RUN = RunPaths(CFG.paths.runs_dir / f"live-golden-{utcnow().strftime('%Y%m%dT%H%M%S')}")
KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}


@pytest.mark.parametrize("name", SOUND)
async def test_solver_renders_and_scores_golden(name: str):
    env = KEY_ENV.get(CFG.roles.solver.model.split("/", 1)[0])
    if env and not os.environ.get(env):
        pytest.skip(f"{env} not set")
    if CFG.sandbox.backend == "local":
        pytest.skip("solver code needs an isolating sandbox (docker or e2b)")

    ch = load_golden(name)
    paths = RUN.round(ch.challenge_id, 0)
    write_json(paths.challenge, ch)
    budget = BudgetTracker(MAX_COST_PER_CHALLENGE)
    client = client_for_role(CFG, "solver", budget=budget, call_log=CallLogger(RUN.llm_calls))

    def factory() -> Sandbox:
        return create_sandbox(CFG.sandbox, network=False)

    solver = NativeSolver(
        client,
        factory,
        max_turns=CFG.pipeline.solver_max_turns,
        code_timeout_s=CFG.sandbox.timeout_s,
        grading_timeout_s=CFG.sandbox.timeout_s,
    )
    rendered = await render_challenge(ch, solver, paths)
    report = await score_runs(
        ch, rendered.run_a, rendered.run_b, sandbox_factory=factory, paths=paths
    )
    print(
        f"\n{name}: difficulty={report.difficulty()} unsatisfied={report.unsatisfied_items()} "
        f"cost=${budget.spent:.4f} turns A/B="
        f"{sum(m.role == 'assistant' for m in rendered.run_a.messages)}/"
        f"{sum(m.role == 'assistant' for m in rendered.run_b.messages)}"
    )
    for s in report.scores:
        print(f"  {s.run}:{s.item_id:6s} {'PASS' if s.passed else 'FAIL'}  {s.detail[:100]}")

    assert budget.spent < MAX_COST_PER_CHALLENGE
    for p in (paths.solver_view, paths.run_a, paths.run_b, paths.scores):
        assert p.exists()
    view_text = paths.solver_view.read_text()
    for key in ("standard_answer", "reference", "rubric", "expected_outputs", "consistency_check"):
        assert f'"{key}"' not in view_text
    assert load_trajectory(paths.run_b).run == "B"
    assert rendered.run_a.submissions or rendered.run_a.stop_reason == "max_turns"
