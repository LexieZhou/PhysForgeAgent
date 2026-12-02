"""Phase 8 live acceptance: S2 challenge construction from Phase 7 anchors (costs money).

    uv run python -m tests.eval_construct -c configs/default.yaml --backend docker \
        [--run runs/anchor_eval/<request_id> ...] [--per-subfield 2]

Without ``--run`` it takes the first ``--per-subfield`` runs of each subfield from the latest
S1 eval batch in ``<runs_dir>/anchor_eval/``. Each challenge is written into its anchor's run
directory (``challenge_<cid>/``) and recorded in the eval lineage DB
(``<runs_dir>/anchor_eval/lineage.db``). A Markdown review summary (full task prompts, answers,
consistency checks, refused attempts) goes to ``<runs_dir>/anchor_eval/construct-summary-*.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from physforge.config import Config, load_config
from physforge.llm import BudgetTracker, CallLogger
from physforge.llm.registry import client_for_role
from physforge.memory.lineage import LineageDB
from physforge.pipeline.artifacts import RunPaths, read_model, write_json
from physforge.sandbox import Sandbox, create_sandbox
from physforge.schemas import SynthesisRequest
from physforge.schemas.base import utcnow
from physforge.stages.s1_anchors import load_discovery
from physforge.stages.s2_construct import ConstructionResult, construct_challenge

TARGET_USD = 20.0  # the per-challenge cap; S2 is one part of it


@dataclass
class Row:
    run: Path
    challenge_id: str
    anchor: str
    result: ConstructionResult | None
    cost: float
    error: str | None = None


def default_runs(root: Path, per_subfield: int) -> list[Path]:
    batches = sorted(
        {
            m.group(1)
            for p in root.glob("s1eval-*")
            if (m := re.match(r"s1eval-(\d{8}T\d{6})-", p.name))
        }
    )
    if not batches:
        raise SystemExit(f"no S1 eval runs in {root}")
    latest = batches[-1]
    out: list[Path] = []
    for sub in ("quant-ph", "stat-mech"):
        out += sorted(root.glob(f"s1eval-{latest}-{sub}-*"))[:per_subfield]
    return out


async def one(cfg: Config, run_dir: Path, lineage: LineageDB, k: int) -> Row:
    run = RunPaths(run_dir)
    found = load_discovery(run)
    if found is None or found.anchor is None or found.parsed is None:
        return Row(run_dir, "-", "-", None, 0.0, "no S1 anchor in this run")
    request = read_model(run.request, SynthesisRequest)
    cid = f"c{utcnow():%m%d%H%M%S}{k}"
    budget = BudgetTracker(cfg.budget.max_usd_per_challenge)
    client = client_for_role(cfg, "constructor", budget=budget, call_log=CallLogger(run.llm_calls))

    def factory() -> Sandbox:
        return create_sandbox(cfg.sandbox, network=False)

    anchor = f"{found.anchor.arxiv_id}v{found.anchor.version}"
    try:
        result = await construct_challenge(
            request,
            found.anchor,
            found.parsed,
            client=client,
            sandbox_factory=factory,
            challenge_id=cid,
            cfg=cfg.construction,
            min_checkpoints=cfg.pipeline.min_checkpoints,
            max_checkpoints=cfg.pipeline.max_checkpoints,
            claim=found.claim,
            description=cfg.subfield(request.subfield).description,
            lineage=lineage,
            run=run,
            max_turns=cfg.pipeline.agent_max_turns,
            code_timeout_s=cfg.sandbox.timeout_s,
        )
        return Row(run_dir, cid, anchor, result, budget.spent)
    except Exception as e:  # report and continue with the next anchor
        return Row(run_dir, cid, anchor, None, budget.spent, f"{type(e).__name__}: {e}")
    finally:
        write_json(run.challenge_dir(cid) / "cost.json", budget.summary())


def _answer(item: object) -> str:
    data = item.model_dump(mode="json", exclude_none=True)  # type: ignore[attr-defined]
    for k in ("item_id", "description", "cross_checked", "cross_check_method"):
        data.pop(k, None)
    if data.get("form") == "function":
        data["reference_impl"] = "<code>"
    return json.dumps(data, ensure_ascii=False)


def summary(rows: list[Row], model: str) -> str:
    lines = [
        f"# S2 construction eval ({utcnow():%Y-%m-%d}, constructor {model})",
        "",
        "| run | challenge | anchor | outcome | types | items | cross-checked | attempts | cost |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.result is None:
            lines.append(
                f"| {r.run.name} | {r.challenge_id} | {r.anchor} | failed | | | | | ${r.cost:.2f} |"
            )
            continue
        rec, ch = r.result.record, r.result.challenge
        lines.append(
            f"| {r.run.name} | {r.challenge_id} | {r.anchor} | {rec.outcome} | "
            f"{', '.join(rec.problem_types)} | {len(ch.task.item_ids)} | "
            f"{', '.join(rec.cross_checked) or '-'} | {rec.attempts} | ${r.cost:.2f} |"
        )
    ok = [r for r in rows if r.result is not None]
    lines += [
        "",
        f"- passed static validation: {len(ok)}/{len(rows)}",
        f"- total cost: ${sum(r.cost for r in rows):.2f}",
    ]
    for r in rows:
        lines += ["", f"## {r.challenge_id} from {r.anchor} ({r.run.name})", ""]
        if r.result is None:
            lines.append(f"FAILED: {r.error}")
            continue
        rec, ch = r.result.record, r.result.challenge
        t = ch.task
        lines += [
            f"**Type**: {', '.join(rec.problem_types)} — {rec.problem_type_rationale}",
            f"**Checked against the paper**: {rec.paper_check_rationale}",
            f"**Scenario**: {rec.scenario_summary}",
            "",
            "### Task prompt (what the solver sees)",
            "",
            f"**Setup.** {t.setup}",
            "",
            f"**Conventions.** units: {t.conventions.units}; signs: {t.conventions.signs}; "
            f"normalization: {t.conventions.normalization}"
            + "".join(f"; {o}" for o in t.conventions.other),
            "",
        ]
        for cp in t.checkpoints:
            lines.append(f"- **{cp.item_id}.** {cp.question}")
        lines += [f"- **final.** {t.challenge_question}", "", "Answer templates:"]
        for tm in t.answer_templates:
            lines.append(f"- `{tm.signature}` ({tm.answer_form}) {tm.docstring}")
        lines += ["", "### Rubric and reference (hidden)", ""]
        for item in ch.rubric.items:
            cc = f" — cross-checked: {item.cross_check_method}" if item.cross_checked else ""
            lines.append(f"- {item.item_id}: {_answer(item)}{cc}")
        lines.append("")
        for s in ch.reference.steps:
            cites = "; ".join(
                ", ".join(f"{k} {v}" for k, v in c.model_dump(exclude_none=True).items())
                for c in s.citations
            )
            lines.append(f"- {s.step_id}: {s.description}" + (f" [cites {cites}]" if cites else ""))
        cc = ch.reference.consistency_check
        lines += ["", f"Consistency check: {cc.description} (paper: {cc.paper_target})"]
        if rec.rejected_attempts:
            lines += ["", "Refused submissions:"]
            lines += [f"- {a[:600]}" for a in rec.rejected_attempts]
    return "\n".join(lines) + "\n"


async def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, default=None)
    ap.add_argument("--run", type=Path, action="append", default=None)
    ap.add_argument("--per-subfield", type=int, default=2)
    ap.add_argument("--backend", choices=["e2b", "docker"], default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.backend:
        cfg = cfg.model_copy(
            update={"sandbox": cfg.sandbox.model_copy(update={"backend": args.backend})}
        )
    root = cfg.paths.runs_dir / "anchor_eval"
    runs = args.run or default_runs(root, args.per_subfield)
    rows: list[Row] = []
    with LineageDB(root / "lineage.db") as lineage:
        for k, run_dir in enumerate(runs):
            print(f"--- {run_dir.name}", flush=True)
            row = await one(cfg, run_dir, lineage, k)
            what = row.error if row.result is None else row.result.record.scenario_summary
            print(f"    {row.challenge_id} ${row.cost:.3f}: {what}", flush=True)
            rows.append(row)
    text = summary(rows, cfg.roles.constructor.model)
    out = root / f"construct-summary-{utcnow():%Y%m%dT%H%M%S}.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"summary: {out}")


if __name__ == "__main__":
    asyncio.run(main())
