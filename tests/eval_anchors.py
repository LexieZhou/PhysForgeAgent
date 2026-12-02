"""Phase 7 live acceptance: S1 anchor discovery, N runs per subfield (costs money).

    uv run python -m tests.eval_anchors -c configs/default.yaml [--n 3] [--subfield quant-ph]

Runs are sequential and share one lineage DB (``<runs_dir>/anchor_eval/lineage.db``, NOT the
pilot's ``data/lineage.db``), so each run must avoid the papers chosen by the earlier ones.
Each run gets its own budget tracker; the acceptance target is < $2 per run. Writes every run's
artifacts under ``<runs_dir>/anchor_eval/<request_id>/`` and a Markdown summary to
``<runs_dir>/anchor_eval/summary.md``.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from physforge.config import Config, load_config
from physforge.llm import BudgetTracker, CallLogger
from physforge.llm.registry import client_for_role
from physforge.memory.lineage import LineageDB
from physforge.pipeline.artifacts import RunPaths, write_json
from physforge.sandbox import Sandbox, create_sandbox
from physforge.schemas import SynthesisRequest
from physforge.schemas.base import utcnow
from physforge.sources.arxiv import ArxivClient
from physforge.stages.s1_anchors import (
    AnchorDiscoveryResult,
    default_instruction,
    discover_anchor,
    make_searcher,
)

TARGET_USD = 2.0


@dataclass
class Row:
    subfield: str
    request_id: str
    result: AnchorDiscoveryResult | None
    cost: float
    error: str | None = None


async def one(
    cfg: Config, subfield: str, rid: str, root: Path, arxiv: ArxivClient, lineage: LineageDB
) -> Row:
    sub = cfg.subfield(subfield)
    run = RunPaths(root / rid)
    req = SynthesisRequest(
        request_id=rid,
        subfield=subfield,
        arxiv_categories=sub.arxiv_categories,
        instruction=default_instruction(subfield),
        tools=["arxiv_search", "arxiv_fetch", "read_section", "code_exec"],
    )
    write_json(run.request, req)
    budget = BudgetTracker(cfg.budget.max_usd_per_challenge)
    client = client_for_role(cfg, "constructor", budget=budget, call_log=CallLogger(run.llm_calls))

    def factory() -> Sandbox:
        return create_sandbox(cfg.sandbox, network=False)

    try:
        result = await discover_anchor(
            req,
            client=client,
            arxiv=arxiv,
            sandbox_factory=factory,
            cfg=cfg.anchors,
            searcher=make_searcher(cfg.anchors, cfg.sources, arxiv),
            description=sub.description,
            lineage=lineage,
            run=run,
            max_attempts=cfg.pipeline.max_search_attempts,
            max_turns=cfg.pipeline.agent_max_turns,
            code_timeout_s=cfg.sandbox.timeout_s,
        )
        return Row(subfield, rid, result, budget.spent)
    except Exception as e:  # report and keep going with the next run
        return Row(subfield, rid, None, budget.spent, f"{type(e).__name__}: {e}")
    finally:
        write_json(run.cost, budget.summary())


def summary(rows: list[Row], model: str) -> str:
    lines = [
        f"# S1 anchor eval ({utcnow():%Y-%m-%d}, constructor {model})",
        "",
        "| subfield | request | outcome | anchor | title | attempts | turns | rejected | cost |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.result is None:
            lines.append(
                f"| {r.subfield} | {r.request_id} | error | | {r.error} | | | | ${r.cost:.2f} |"
            )
            continue
        d = r.result.discovery
        sel = d.selected
        title = (sel.title[:70] if sel else d.failure_reason or "")[:90].replace("|", "/")
        lines.append(
            f"| {r.subfield} | {r.request_id} | {d.outcome} | {sel.arxiv_id if sel else '-'} | "
            f"{title} | {d.attempts}/{d.max_attempts} | {d.turns} | "
            f"{len(d.rejected_candidates)} | ${r.cost:.2f} |"
        )
    picked = [
        r.result.discovery.selected.arxiv_id
        for r in rows
        if r.result and r.result.found and r.result.discovery.selected
    ]
    ok = [r for r in rows if r.result and r.result.found and r.cost < TARGET_USD]
    lines += [
        "",
        f"- found an anchor passing all checks for < ${TARGET_USD:.0f}: {len(ok)}/{len(rows)}",
        f"- distinct anchors: {len(set(picked))}/{len(picked)}",
        f"- total cost: ${sum(r.cost for r in rows):.2f}",
    ]
    for r in rows:
        if r.result and r.result.discovery.selected:
            sel = r.result.discovery.selected
            lines += ["", f"## {r.request_id}: {sel.arxiv_id} — {sel.title}", ""]
            lines += [
                f"- {name}: {'PASS' if c.passed else 'FAIL'} ({c.basis}) — {c.reason}"
                for name, c in sel.checks.results.items()
            ]
            if sel.solvability:
                s = sel.solvability
                lines.append(
                    f"- target: {s.target_result} ({s.citation.model_dump(exclude_none=True)})"
                )
                lines.append(f"- sketch: {s.method_sketch}")
            lines.append(f"- why: {r.result.discovery.selection_reason}")
            for c in r.result.discovery.rejected_candidates:
                lines.append(f"- rejected {c.arxiv_id} ({c.status}, {c.stage}): {c.reason[:200]}")
    return "\n".join(lines) + "\n"


async def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, default=None)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--subfield", action="append", default=None)
    ap.add_argument("--backend", choices=["e2b", "docker"], default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.backend:
        cfg = cfg.model_copy(
            update={"sandbox": cfg.sandbox.model_copy(update={"backend": args.backend})}
        )
    root = cfg.paths.runs_dir / "anchor_eval"
    root.mkdir(parents=True, exist_ok=True)
    stamp = utcnow().strftime("%Y%m%dT%H%M%S")
    rows: list[Row] = []
    with (
        ArxivClient(cfg.paths.cache_dir, cfg.sources) as arxiv,
        LineageDB(root / "lineage.db") as lineage,
    ):
        for subfield in args.subfield or ["quant-ph", "stat-mech"]:
            for k in range(1, args.n + 1):
                rid = f"s1eval-{stamp}-{subfield}-{k}"
                print(f"--- {rid}", flush=True)
                row = await one(cfg, subfield, rid, root, arxiv, lineage)
                d = row.result.discovery if row.result else None
                if d is None:
                    what = f"error {row.error}"
                elif d.selected is not None:
                    what = f"anchor {d.selected.arxiv_id}"
                else:
                    what = f"{d.outcome}: {d.failure_reason}"
                print(f"    {what} ${row.cost:.3f}", flush=True)
                rows.append(row)
    text = summary(rows, cfg.roles.constructor.model)
    (root / f"summary-{stamp}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    asyncio.run(main())
