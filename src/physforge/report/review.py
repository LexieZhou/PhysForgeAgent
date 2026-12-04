"""Human review page for one request: ``physforge report runs/<request_id>`` -> ``report.html``.

Reads only what the run left on disk (nothing is recomputed, no API calls) and renders one
self-contained HTML page (MathJax from a CDN for the LaTeX): the anchor and its six checks, the
challenge exactly as the solver saw it, the rubric and the hidden reference solution with every
citation resolved against the paper's index (the cited equation's LaTeX is shown next to the
claim, with a link to the arXiv version), each round's solver submissions and scores, attribution,
repair and rescue records, the final labels, cost and the state timeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

import jinja2

from physforge.pipeline.artifacts import RoundPaths, RunPaths, load_trajectory, read_model
from physforge.pipeline.state import RequestState, load_state
from physforge.schemas.anchor import Anchor, ParsedPaper
from physforge.schemas.attribution import AttributionReport
from physforge.schemas.challenge import (
    Challenge,
    Citation,
    FunctionItem,
    NumericSpec,
    RubricItem,
    SetItem,
    SymbolicSpec,
)
from physforge.schemas.construction import ConstructionRecord
from physforge.schemas.discovery import AnchorDiscovery
from physforge.schemas.final import FinalRecord
from physforge.schemas.repair import RepairRecord
from physforge.schemas.request import SynthesisRequest
from physforge.schemas.run import ScoreReport, Trajectory
from physforge.sources.citations import CitationStatus, check_citation

REPORT_FILE = "report.html"
MAX_TEXT = 4000


class ReportError(RuntimeError):
    """The directory is not a PhysForge run."""


# --- views ------------------------------------------------------------------------------------


@dataclass
class CitationView:
    text: str
    status: str  # ok / error / unverifiable / no paper
    section_title: str | None = None
    equation_latex: str | None = None
    errors: list[str] = field(default_factory=list)


@dataclass
class RunSummary:
    label: str
    model: str
    turns: int
    code_execs: int
    stop_reason: str
    cost_usd: float
    submissions: dict[str, str]
    final_text: str


@dataclass
class RoundView:
    k: int
    challenge: Challenge | None
    scores: ScoreReport | None
    attribution: AttributionReport | None
    repair: RepairRecord | None
    runs: list[RunSummary]
    rescue_scores: ScoreReport | None = None
    rescue_runs: list[RunSummary] = field(default_factory=list)


@dataclass
class ReviewData:
    run_dir: Path
    request: SynthesisRequest
    state: RequestState | None
    discovery: AnchorDiscovery | None
    anchor: Anchor | None
    parsed: ParsedPaper | None
    construction: ConstructionRecord | None
    rounds: list[RoundView]
    final: FinalRecord | None
    cost: dict[str, Any] | None

    @property
    def arxiv_url(self) -> str | None:
        if self.anchor is None:
            return None
        vid = f"{self.anchor.arxiv_id}v{self.anchor.version}" if self.anchor.version else ""
        return f"https://arxiv.org/abs/{vid or self.anchor.arxiv_id}"

    @property
    def latest(self) -> Challenge | None:
        for r in reversed(self.rounds):
            if r.challenge is not None:
                return r.challenge
        return None


# --- loading ----------------------------------------------------------------------------------


def _opt[M](path: Path, model: type[M]) -> M | None:
    return read_model(path, model) if path.is_file() else None  # type: ignore[type-var]


def summarize(traj: Trajectory, label: str) -> RunSummary:
    turns = sum(1 for m in traj.messages if m.role == "assistant")
    execs = sum(1 for m in traj.messages for c in m.tool_calls if c.name == "code_exec")
    final_text = ""
    for m in reversed(traj.messages):
        if m.role == "assistant" and m.content:
            final_text = m.content[:MAX_TEXT]
            break
    return RunSummary(
        label=label,
        model=traj.model,
        turns=turns,
        code_execs=execs,
        stop_reason=traj.stop_reason or "-",
        cost_usd=traj.usage.cost_usd,
        submissions=traj.submissions,
        final_text=final_text,
    )


def _runs(paths: RoundPaths) -> list[RunSummary]:
    out = []
    for label, p in (("Run A (whole problem)", paths.run_a), ("Run B (checkpoints)", paths.run_b)):
        if p.is_file():
            out.append(summarize(load_trajectory(p), label))
    return out


def load_review(run_dir: Path) -> ReviewData:
    run = RunPaths(Path(run_dir))
    if not run.request.is_file():
        raise ReportError(f"{run_dir}: no request.json (not a PhysForge run directory)")
    request = read_model(run.request, SynthesisRequest)
    state = load_state(run.root)
    discovery = _opt(run.discovery, AnchorDiscovery)
    anchor = parsed = None
    if discovery is not None and discovery.selected and discovery.selected.facts:
        ap = run.anchor_dir(discovery.selected.facts.arxiv_id)
        anchor, parsed = _opt(ap.anchor, Anchor), _opt(ap.parsed, ParsedPaper)
    cid = state.challenge_id if state else None
    if cid is None:  # S2-only runs (physforge construct) have no state.json
        dirs = sorted(run.root.glob("challenge_*"))
        cid = dirs[0].name.removeprefix("challenge_") if dirs else None
    rounds: list[RoundView] = []
    construction = final = None
    if cid is not None:
        construction = _opt(run.construction(cid), ConstructionRecord)
        final = _opt(run.final(cid), FinalRecord)
        k = 0
        while run.round(cid, k).dir.is_dir():
            paths = run.round(cid, k)
            rescue = RoundPaths(paths.dir / "rescue")
            rounds.append(
                RoundView(
                    k=k,
                    challenge=_opt(paths.challenge, Challenge),
                    scores=_opt(paths.scores, ScoreReport),
                    attribution=_opt(paths.attribution, AttributionReport),
                    repair=_opt(paths.repair, RepairRecord),
                    runs=_runs(paths),
                    rescue_scores=_opt(rescue.scores, ScoreReport),
                    rescue_runs=_runs(rescue) if rescue.dir.is_dir() else [],
                )
            )
            k += 1
    cost = json.loads(run.cost.read_text()) if run.cost.is_file() else None
    return ReviewData(
        run.root, request, state, discovery, anchor, parsed, construction, rounds, final, cost
    )


# --- formatting helpers (used by the template) ------------------------------------------------


def citation_view(c: Citation, parsed: ParsedPaper | None) -> CitationView:
    parts = []
    if c.section:
        parts.append(f"Sec. {c.section}")
    if c.equation_number:
        parts.append(f"Eq. ({c.equation_number.strip('()')})")
    if c.equation_label:
        parts.append(f"label {c.equation_label}")
    text = ", ".join(parts) + (f" — {c.note}" if c.note else "")
    if parsed is None:
        return CitationView(text, "no paper")
    chk = check_citation(c, parsed.index, parsed.source_type)
    sec = chk.section
    title = f"{sec.number or ''} {sec.title}".strip() if sec else None
    eq = chk.equation
    return CitationView(
        text,
        str(chk.status) if chk.status != CitationStatus.OK else "ok",
        section_title=title,
        equation_latex=display_latex(eq.latex) if eq else None,
        errors=chk.errors,
    )


def display_latex(latex: str) -> str:
    """Equation rows from align/eqnarray keep their ``&``/``\\\\``: wrap them so they render."""
    body = latex.strip()
    if "&" in body or "\\\\" in body:
        return "\\begin{aligned}" + body + "\\end{aligned}"
    return body


def sympy_latex(expr: str) -> str | None:
    try:
        import sympy
        from sympy.parsing.sympy_parser import parse_expr

        return str(sympy.latex(parse_expr(expr)))
    except Exception:  # display only: fall back to the raw string
        return None


def spec_rows(item: RubricItem) -> list[dict[str, Any]]:
    """One row per answer component: form, answer (text + LaTeX), tolerance."""
    specs: list[NumericSpec | SymbolicSpec] = (
        list(item.elements)
        if isinstance(item, SetItem)
        else [item]
        if isinstance(item, NumericSpec | SymbolicSpec)
        else []
    )
    rows = []
    for s in specs:
        if isinstance(s, SymbolicSpec):
            vars_ = ", ".join(f"{v.name}∈[{v.low:g}, {v.high:g}]" for v in s.variables)
            rows.append(
                {
                    "form": "symbolic",
                    "answer": s.standard_answer,
                    "latex": sympy_latex(s.standard_answer),
                    "tol": f"simplify, else {s.n_points} random points (rtol {s.rtol:g})",
                    "extra": vars_,
                }
            )
        else:
            rows.append(
                {
                    "form": "numeric",
                    "answer": json.dumps(s.model_dump(mode="json")["standard_answer"]),
                    "latex": None,
                    "tol": f"rtol {s.rtol:g}, atol {s.atol:g}",
                    "extra": "",
                }
            )
    return rows


def function_rows(item: RubricItem) -> list[tuple[str, str]]:
    if not isinstance(item, FunctionItem):
        return []
    outs = item.model_dump(mode="json")["expected_outputs"] or [None] * len(item.test_inputs)
    return [
        (", ".join(f"{k}={v!r}" for k, v in args.items()), json.dumps(out))
        for args, out in zip(item.test_inputs, outs, strict=True)
    ]


def question_of(ch: Challenge, item_id: str) -> str:
    for cp in ch.task.checkpoints:
        if cp.item_id == item_id:
            return cp.question
    return ch.task.challenge_question


def _env() -> jinja2.Environment:
    def load(name: str) -> str:
        return files("physforge.report").joinpath(name).read_text(encoding="utf-8")

    env = jinja2.Environment(
        loader=jinja2.FunctionLoader(load),
        autoescape=True,
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.globals.update(
        citation_view=citation_view,
        spec_rows=spec_rows,
        function_rows=function_rows,
        question_of=question_of,
    )
    env.filters["money"] = lambda x: f"${float(x or 0):.2f}"
    env.filters["pretty"] = lambda x: json.dumps(x, indent=1, ensure_ascii=False, default=str)
    return env


def render_review(data: ReviewData) -> str:
    return _env().get_template("review.html.j2").render(d=data)


def write_report(run_dir: Path, out: Path | None = None) -> Path:
    data = load_review(run_dir)
    target = out or data.run_dir / REPORT_FILE
    target.write_text(render_review(data), encoding="utf-8")
    return target
