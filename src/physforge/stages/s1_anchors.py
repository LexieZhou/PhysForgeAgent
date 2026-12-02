"""S1: find one anchor paper that passes the six checks (search <-> judge loop, constructor model).

The constructor gets the request, the subfield description and lineage memory, and works with
``arxiv_search`` / ``arxiv_fetch`` / ``read_section`` / ``code_exec``. For each candidate it
calls ``judge_candidate`` with its judgments; code computes the deterministic halves of the
checks (:mod:`physforge.stages.anchor_checks`) and combines them. ``finish`` ends the search with
an accepted candidate or an honest failure. Each ``arxiv_search`` and ``arxiv_fetch`` counts as
one attempt, up to ``max_attempts``.

Outputs (``runs/<request_id>/anchors/``): ``discovery.json`` (outcome, selected candidate with all
six checks, ``rejected_candidates``, ``search_log``; written on success, failure and error) and
the trajectory; for the selected anchor ``<id>/source/``, ``parsed.json``, ``checks.json``
(its candidate record) and ``anchor.json``. The selected anchor is recorded in lineage memory
right away (so the next request cannot pick it), and judged rejections are logged there too.
"""

from __future__ import annotations

import asyncio
import shutil
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from physforge.agent import Tool, ToolError, run_agent
from physforge.config import AnchorsConfig, SourcesConfig
from physforge.llm.base import LLMClient
from physforge.memory.lineage import LineageDB
from physforge.pipeline.artifacts import RunPaths, read_model, save_trajectory, write_json
from physforge.prompts import render
from physforge.sandbox.base import Sandbox
from physforge.schemas.anchor import Anchor, AnchorCheck, CheckName, CheckResult, ParsedPaper
from physforge.schemas.base import utcnow
from physforge.schemas.discovery import (
    AnchorDiscovery,
    CandidateFacts,
    CandidateRecord,
    Judgment,
    SearchLogEntry,
    SolvabilityClaim,
)
from physforge.schemas.request import SynthesisRequest
from physforge.schemas.run import Message, Trajectory
from physforge.solvers.native import CodeExecArgs, format_exec_result
from physforge.sources.arxiv import (
    ArxivClient,
    ArxivError,
    PaperMeta,
    SourceUnavailable,
    split_arxiv_id,
)
from physforge.sources.citations import find_equation_by_number, find_section
from physforge.sources.openalex import OpenAlexError, OpenAlexSearch
from physforge.sources.paper import LoadedPaper, load_paper
from physforge.sources.pdf import PdfError
from physforge.sources.search import ArxivSearch, PaperSearch, SearchHit
from physforge.stages import anchor_checks as checks

SandboxFactory = Callable[[], Sandbox]
FINISH_TOOL = "finish"
STAGE = "s1"
MAX_ABSTRACT_CHARS = 450
MAX_CONTENTS_LINES = 60


# --- tool arguments ---------------------------------------------------------------------------


class SearchArgs(BaseModel):
    keywords: list[str] = Field(
        min_length=1, max_length=6, description="keywords or short phrases describing the physics"
    )
    max_results: int = Field(default=15, ge=1, le=100)
    sort_by: Literal["relevance", "submitted", "updated"] = "relevance"
    from_year: int | None = Field(
        default=None, ge=1990, le=2100, description="only papers from this year on"
    )


class FetchArgs(BaseModel):
    arxiv_id: str = Field(min_length=1, description="e.g. 2412.08724 or 2412.08724v2")


class ReadArgs(BaseModel):
    arxiv_id: str = Field(min_length=1)
    section: str | None = Field(default=None, description="section number, title or label")
    equation: str | None = Field(default=None, description="printed equation number, e.g. 12")
    offset: int = Field(default=0, ge=0, description="character offset for paging")


class JudgeArgs(BaseModel):
    arxiv_id: str = Field(min_length=1)
    subfield_fit: Judgment
    substance: Judgment
    veracity: Judgment | None = Field(
        default=None, description="required when the paper is unpublished"
    )
    novelty: Judgment
    solvability: Judgment
    solvability_claim: SolvabilityClaim | None = Field(
        default=None, description="required when solvability.passed is true"
    )


class FinishArgs(BaseModel):
    outcome: Literal["anchor", "no_anchor"]
    arxiv_id: str | None = Field(default=None, description="the accepted anchor (outcome=anchor)")
    reason: str = Field(min_length=1, description="why this anchor / why none was found")


# --- state ------------------------------------------------------------------------------------


@dataclass
class _Candidate:
    loaded: LoadedPaper | None
    facts: CandidateFacts | None
    record: CandidateRecord
    persist_rejection: bool = True  # log a rejection in lineage memory

    @property
    def parsed(self) -> ParsedPaper | None:
        return self.loaded.parsed if self.loaded else None


@dataclass
class AnchorDiscoveryResult:
    discovery: AnchorDiscovery
    anchor: Anchor | None = None
    parsed: ParsedPaper | None = None
    trajectory: Trajectory | None = None

    @property
    def found(self) -> bool:
        return self.discovery.outcome == "anchor"

    @property
    def claim(self) -> SolvabilityClaim | None:
        sel = self.discovery.selected
        return sel.solvability if sel else None


class _LazySandbox:
    """Start the sandbox on the first ``code_exec`` only (most searches never need it)."""

    def __init__(self, factory: SandboxFactory) -> None:
        self._factory = factory
        self._sb: Sandbox | None = None

    async def get(self) -> Sandbox:
        if self._sb is None:
            sb = self._factory()
            await sb.__aenter__()
            self._sb = sb
        return self._sb

    async def close(self) -> None:
        if self._sb is not None:
            sb, self._sb = self._sb, None
            await sb.__aexit__(None, None, None)


# --- formatting -------------------------------------------------------------------------------


def _short(text: str | None, n: int) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[: n - 3] + "..."


def _authors(names: list[str], k: int = 4) -> str:
    if not names:
        return "?"
    return ", ".join(names[:k]) + (f" (+{len(names) - k})" if len(names) > k else "")


def _ranges(numbers: list[str]) -> str:
    if not numbers:
        return ""
    return f"eq {numbers[0]}" if len(numbers) == 1 else f"eqs {numbers[0]}-{numbers[-1]}"


def contents_lines(parsed: ParsedPaper) -> list[str]:
    by_sec: dict[str | None, list[str]] = defaultdict(list)
    for e in parsed.numbered_equations:
        by_sec[e.section_id].append(e.number or "")
    lines: list[str] = []
    if by_sec.get(None):
        where = "before the first section" if parsed.index.sections else "no sections"
        lines.append(f"({where}) [{_ranges(by_sec[None])}, {len(by_sec[None])}]")
    for s in parsed.index.sections:
        eqs = by_sec.get(s.section_id, [])
        tag = f"  [{_ranges(eqs)}, {len(eqs)}]" if eqs else ""
        lines.append(f"{'  ' * s.level}{s.number or '-'} {_short(s.title, 90)}{tag}")
    if len(lines) > MAX_CONTENTS_LINES:
        cut = len(lines) - MAX_CONTENTS_LINES
        lines = [*lines[:MAX_CONTENTS_LINES], f"... ({cut} more)"]
    return lines


def format_checks(results: dict[CheckName, CheckResult]) -> list[str]:
    return [
        f"  {c}: {'PASS' if r.passed else 'FAIL'} — {r.reason}"
        for c in CheckName
        if (r := results.get(c)) is not None
    ]


def format_candidate(
    facts: CandidateFacts, meta: PaperMeta, parsed: ParsedPaper, code: dict[CheckName, CheckResult]
) -> str:
    nums = [e.number for e in parsed.numbered_equations if e.number]
    lines = [
        f"{facts.versioned_id} — {facts.title}",
        f"authors: {_authors(facts.authors, 8)}",
        f"primary category: {facts.primary_category}; categories: {', '.join(facts.categories)}",
        f"journal-ref: {facts.journal_ref or '-'}; doi: {facts.doi or '-'}"
        + (
            f"; cited by {facts.cited_by_count} (OpenAlex)"
            if facts.cited_by_count is not None
            else ""
        ),
        f"comment: {facts.comment or '-'}",
        f"published: {facts.published.date() if facts.published else '-'}",
        f"source: {facts.source_type} (main file {parsed.main_file or '-'}); "
        f"{len(nums)} numbered equations{f' ({nums[0]} .. {nums[-1]})' if nums else ''}; "
        f"{facts.n_sections} sections",
    ]
    lines += [f"parse warning: {w}" for w in facts.parse_warnings[:5]]
    lines += ["", f"abstract: {meta.abstract}", "", "contents:"]
    lines += ["  " + x for x in contents_lines(parsed)] or ["  (none)"]
    lines += ["", "code halves of the checks (solvability is checked when you judge):"]
    lines += format_checks(code)
    return "\n".join(lines)


def _window(text: str, center: int, size: int) -> tuple[int, int]:
    start = max(0, center - size // 2)
    return start, min(len(text), start + size)


# --- the session ------------------------------------------------------------------------------


class _Session:
    def __init__(
        self,
        request: SynthesisRequest,
        *,
        arxiv: ArxivClient,
        searcher: PaperSearch,
        lineage: LineageDB | None,
        cfg: AnchorsConfig,
        max_attempts: int,
        exclude: Collection[str],
        sandbox: _LazySandbox,
        code_timeout_s: float,
    ) -> None:
        self.request = request
        self.arxiv = arxiv
        self.searcher = searcher
        self.hits: dict[str, SearchHit] = {}  # base id -> latest search hit (citation counts)
        self.lineage = lineage
        self.cfg = cfg
        self.max_attempts = max_attempts
        self.exclude = {split_arxiv_id(x)[0] for x in exclude}
        self.sandbox = sandbox
        self.code_timeout_s = code_timeout_s
        self.attempts = 0
        self.candidates: dict[str, _Candidate] = {}  # base id -> candidate
        self.log: list[SearchLogEntry] = []
        self.selected: str | None = None
        self.selection_reason: str | None = None
        self.failure_reason: str | None = None

    # --- helpers -------------------------------------------------------------------------

    def _base(self, arxiv_id: str) -> str:
        try:
            return split_arxiv_id(arxiv_id)[0]
        except ValueError:
            raise ToolError(f"not an arXiv id: {arxiv_id!r}") from None

    def _use_attempt(self) -> None:
        if self.attempts >= self.max_attempts:
            raise ToolError(
                f"attempt limit reached ({self.max_attempts}). Judge a candidate you already "
                "fetched, or call finish(outcome='no_anchor', reason=...) and say what you tried."
            )
        self.attempts += 1

    def _fetched(self, arxiv_id: str) -> _Candidate:
        cand = self.candidates.get(self._base(arxiv_id))
        if cand is None or cand.loaded is None:
            raise ToolError(f"{arxiv_id} has not been fetched; call arxiv_fetch first")
        return cand

    def _code_checks(self, facts: CandidateFacts) -> dict[CheckName, CheckResult]:
        return checks.code_checks(
            facts,
            categories=self.request.arxiv_categories,
            cfg=self.cfg,
            lineage=self.lineage,
            exclude=self.exclude,
        )

    def _flags(self, base: str) -> list[str]:
        flags: list[str] = []
        if base in self.exclude:
            flags.append("EXCLUDED for this request")
        if self.lineage is not None:
            if self.lineage.is_used(arxiv_id=base):
                flags.append("USED (in lineage memory)")
            for r in self.lineage.rejections(base)[-1:]:
                flags.append(f"rejected by an earlier search: {_short(r.reason, 160)}")
        cand = self.candidates.get(base)
        if cand is not None:
            flags.append(
                f"evaluated in this run: {cand.record.status} — {_short(cand.record.reason, 160)}"
            )
        return flags

    def _refuse_before_fetch(self, arxiv_id: str, base: str, why: str) -> None:
        result = CheckResult(passed=False, reason=why, basis="code")
        self.candidates[base] = _Candidate(
            loaded=None,
            facts=None,
            record=CandidateRecord(
                arxiv_id=arxiv_id,
                status="rejected",
                stage="fetch",
                checks=AnchorCheck(results={CheckName.NOVELTY: result}),
                reason=f"novelty: {why}",
            ),
            persist_rejection=False,
        )
        raise ToolError(f"{arxiv_id}: {why}; novelty fails, pick another paper")

    # --- tools ---------------------------------------------------------------------------

    async def search(self, args: BaseModel) -> str:
        assert isinstance(args, SearchArgs)
        self._use_attempt()
        n = min(args.max_results, self.cfg.search_max_results)
        try:
            results = await asyncio.to_thread(
                self.searcher.search,
                self.request.arxiv_categories,
                args.keywords,
                max_results=n,
                sort_by=args.sort_by,
                from_year=args.from_year,
            )
        except SourceUnavailable:
            raise  # infrastructure: fail the stage, do not let the agent burn attempts on it
        except (ArxivError, OpenAlexError, ValueError) as e:
            raise ToolError(f"search failed: {e}") from None
        if not results:
            return f"no results for {args.keywords}"
        out = [
            f"{len(results)} results from {self.searcher.name} "
            f"(attempt {self.attempts}/{self.max_attempts}):"
        ]
        targets = set(self.request.arxiv_categories)
        for i, h in enumerate(results, 1):
            self.hits[h.arxiv_id] = h
            vid = f"{h.arxiv_id}v{h.version}" if h.version else h.arxiv_id
            if h.primary_category:
                cross = [c for c in h.categories if c != h.primary_category]
                off = "" if h.primary_category in targets else " NOT A TARGET CATEGORY"
                cat = f"[{h.primary_category}{'; also ' + ', '.join(cross) if cross else ''}{off}]"
            else:
                cat = "[arXiv category checked on fetch]"
            out.append(f"{i}. {vid} {cat} {h.title} — {_authors(h.authors)} ({h.published or '?'})")
            meta = []
            if h.topic:
                meta.append(f"topic: {h.topic}")
            if h.venue or h.doi:
                meta.append(f"published: {h.venue or 'doi:' + (h.doi or '')}")
            if h.cited_by_count is not None:
                meta.append(f"cited by {h.cited_by_count}")
            if h.comment:
                meta.append(f"comment: {_short(h.comment, 120)}")
            if meta:
                out.append("   " + " | ".join(meta))
            out.append(f"   abstract: {_short(h.abstract, MAX_ABSTRACT_CHARS)}")
            for flag in self._flags(h.arxiv_id):
                out.append(f"   !! {flag}")
        return "\n".join(out)

    async def fetch(self, args: BaseModel) -> str:
        assert isinstance(args, FetchArgs)
        base = self._base(args.arxiv_id)
        cand = self.candidates.get(base)
        if cand is not None and cand.loaded is not None and cand.facts is not None:
            return format_candidate(
                cand.facts,
                cand.loaded.fetched.meta,
                cand.loaded.parsed,
                self._code_checks(cand.facts),
            )
        if cand is not None:  # refused or failed before
            raise ToolError(f"{args.arxiv_id} was already refused: {cand.record.reason}")
        if base in self.exclude:
            self._refuse_before_fetch(args.arxiv_id, base, "excluded for this request")
        if self.lineage is not None and self.lineage.is_used(arxiv_id=base):
            self._refuse_before_fetch(
                args.arxiv_id, base, "already used as an anchor (lineage memory)"
            )
        self._use_attempt()
        try:
            loaded = await asyncio.to_thread(load_paper, self.arxiv, args.arxiv_id)
        except SourceUnavailable:
            raise
        except (ArxivError, PdfError, ValueError, OSError) as e:
            self.candidates[base] = _Candidate(
                loaded=None,
                facts=None,
                record=CandidateRecord(
                    arxiv_id=args.arxiv_id,
                    status="rejected",
                    stage="fetch",
                    reason=f"download or parse failed (withdrawn or unavailable?): {e}",
                ),
            )
            raise ToolError(f"{args.arxiv_id}: download or parse failed: {e}") from None
        facts = checks.candidate_facts(loaded.fetched, loaded.parsed)
        hit = self.hits.get(base)
        if hit is not None and hit.cited_by_count is not None:
            facts = facts.model_copy(update={"cited_by_count": hit.cited_by_count})
        code = self._code_checks(facts)
        self.candidates[base] = _Candidate(
            loaded=loaded,
            facts=facts,
            record=CandidateRecord(
                arxiv_id=facts.versioned_id,
                title=facts.title,
                status="rejected",
                stage="not_judged",
                facts=facts,
                checks=AnchorCheck(results=code),
                reason="fetched but never judged",
            ),
        )
        header = f"(attempt {self.attempts}/{self.max_attempts})\n"
        return header + format_candidate(facts, loaded.fetched.meta, loaded.parsed, code)

    async def read(self, args: BaseModel) -> str:
        assert isinstance(args, ReadArgs)
        cand = self._fetched(args.arxiv_id)
        parsed = cand.parsed
        assert parsed is not None
        size = self.cfg.max_section_chars
        text = parsed.text
        if args.section and args.equation:
            raise ToolError("give either section or equation, not both")
        if args.equation:
            eq = find_equation_by_number(args.equation, parsed.index)
            if eq is None or eq.number is None:
                nums = [e.number for e in parsed.numbered_equations]
                span = f" (equations run {nums[0]}..{nums[-1]})" if nums else ""
                raise ToolError(f"equation {args.equation!r} not found{span}")
            pos = -1
            for needle in (f"\\tag{{{eq.number}}}", f"({eq.number})"):
                pos = text.find(needle)
                if pos >= 0:
                    break
            if pos < 0:
                return f"Eq. ({eq.number}) [section {eq.section_id or '-'}]:\n{eq.latex}"
            start, end = _window(text, pos, size)
            return (
                f"[text around Eq. ({eq.number}), characters {start}-{end} of {len(text)}]\n"
                + text[start:end]
            )
        label = "the paper from the start"
        if args.section:
            sec = find_section(args.section, parsed.index)
            if sec is None or sec.section_id not in parsed.section_spans:
                lines = contents_lines(parsed)
                raise ToolError(
                    f"section {args.section!r} not found; contents:\n" + "\n".join(lines)
                )
            text = parsed.section_text(sec.section_id)
            label = f"section {sec.number or '-'} {sec.title!r}"
        if args.offset >= len(text) and text:
            raise ToolError(f"offset {args.offset} is past the end ({len(text)} characters)")
        end = min(len(text), args.offset + size)
        more = f"; next offset={end}" if end < len(text) else "; end"
        return (
            f"[{label}, characters {args.offset}-{end} of {len(text)}{more}]\n"
            + text[args.offset : end]
        )

    async def code_exec(self, args: BaseModel) -> str:
        assert isinstance(args, CodeExecArgs)
        sb = await self.sandbox.get()
        return format_exec_result(await sb.run_python(args.code, timeout_s=self.code_timeout_s))

    async def judge(self, args: BaseModel) -> str:
        assert isinstance(args, JudgeArgs)
        cand = self._fetched(args.arxiv_id)
        assert cand.facts is not None and cand.parsed is not None
        rec = cand.record
        if rec.status == "accepted":
            return (
                f"{rec.arxiv_id} already passed all six checks; call finish(outcome='anchor', "
                f"arxiv_id='{rec.arxiv_id}', reason=...)"
            )
        if rec.judgments >= self.cfg.max_judgments_per_candidate:
            raise ToolError(
                f"{rec.arxiv_id} was already judged {rec.judgments} times and rejected "
                f"({rec.reason}); move on to another candidate"
            )
        if args.solvability.passed and args.solvability_claim is None:
            raise ToolError("solvability.passed is true, so solvability_claim is required")
        needs_veracity = checks.code_veracity(cand.facts, self.cfg)[1]
        if needs_veracity and args.veracity is None:
            raise ToolError(
                f"{rec.arxiv_id} is unpublished (no journal-ref or DOI): give a veracity judgment"
            )
        judgments: dict[CheckName, Judgment | None] = {
            CheckName.SUBFIELD_FIT: args.subfield_fit,
            CheckName.SUBSTANCE: args.substance,
            CheckName.VERACITY: args.veracity,
            CheckName.NOVELTY: args.novelty,
            CheckName.SOLVABILITY: args.solvability,
        }
        claim = args.solvability_claim if args.solvability.passed else None
        result = checks.evaluate(
            cand.facts,
            cand.parsed,
            judgments,
            claim,
            categories=self.request.arxiv_categories,
            cfg=self.cfg,
            lineage=self.lineage,
            exclude=self.exclude,
        )
        history = [*rec.history, rec.reason] if rec.stage == "judge" else list(rec.history)
        accepted = result.all_passed
        cand.record = CandidateRecord(
            arxiv_id=rec.arxiv_id,
            title=rec.title,
            status="accepted" if accepted else "rejected",
            stage="judge",
            facts=cand.facts,
            checks=result,
            solvability=args.solvability_claim,
            reason="passed all six checks" if accepted else checks.summarize_failures(result),
            judgments=rec.judgments + 1,
            history=history,
        )
        verdict = "ACCEPTED" if accepted else "REJECTED"
        lines = [f"{rec.arxiv_id}: {verdict}", *format_checks(result.results)]
        if accepted:
            lines.append(
                f"Call finish(outcome='anchor', arxiv_id='{rec.arxiv_id}', reason=...) to "
                "select it."
            )
        else:
            left = self.cfg.max_judgments_per_candidate - cand.record.judgments
            lines.append(
                "Move on to another candidate"
                + (
                    f" (or re-judge once if you misquoted a citation; {left} left)."
                    if left
                    else "."
                )
            )
        return "\n".join(lines)

    async def finish(self, args: BaseModel) -> str:
        assert isinstance(args, FinishArgs)
        if args.outcome == "no_anchor":
            self.failure_reason = args.reason
            return "ok"
        if not args.arxiv_id:
            raise ToolError("outcome='anchor' needs the arxiv_id of an accepted candidate")
        cand = self.candidates.get(self._base(args.arxiv_id))
        if cand is None or cand.record.status != "accepted":
            accepted = [
                c.record.arxiv_id for c in self.candidates.values() if c.record.status == "accepted"
            ]
            raise ToolError(
                f"{args.arxiv_id} has not passed all six checks (accepted so far: "
                f"{accepted or 'none'}); judge it first or choose an accepted one"
            )
        self.selected = self._base(args.arxiv_id)
        self.selection_reason = args.reason
        return "ok"

    # --- bookkeeping ---------------------------------------------------------------------

    def logged(
        self, name: str, fn: Callable[[BaseModel], Awaitable[str]]
    ) -> Callable[[Any], Awaitable[str]]:
        async def wrapper(args: BaseModel) -> str:
            data = args.model_dump(mode="json", exclude_none=True)
            if name == "code_exec":
                data = {"code_chars": len(data.get("code", ""))}
            elif name == "judge_candidate":
                data = {"arxiv_id": data.get("arxiv_id")}
            step = len(self.log) + 1
            try:
                out = await fn(args)
            except ToolError as e:
                self.log.append(
                    SearchLogEntry(
                        step=step, tool=name, arguments=data, summary=_short(str(e), 300), ok=False
                    )
                )
                raise
            self.log.append(
                SearchLogEntry(step=step, tool=name, arguments=data, summary=_short(out, 300))
            )
            return out

        return wrapper

    def tools(self) -> tuple[list[Tool], Tool]:
        spec: list[tuple[str, str, type[BaseModel], Callable[[BaseModel], Awaitable[str]]]] = [
            ("arxiv_search", "Search arXiv within the target categories.", SearchArgs, self.search),
            (
                "arxiv_fetch",
                "Download and parse a paper; returns metadata, abstract, contents and the code "
                "halves of the checks.",
                FetchArgs,
                self.fetch,
            ),
            (
                "read_section",
                "Read a fetched paper: a section, the text around an equation, or from the start.",
                ReadArgs,
                self.read,
            ),
            (
                "code_exec",
                "Run Python 3 in a sandbox without internet; returns exit code, stdout, stderr.",
                CodeExecArgs,
                self.code_exec,
            ),
            (
                "judge_candidate",
                "Give your judgment on each check for a fetched candidate; returns all six "
                "check results.",
                JudgeArgs,
                self.judge,
            ),
        ]
        tools = [Tool(n, d, p, self.logged(n, f)) for n, d, p, f in spec]
        finish = Tool(
            FINISH_TOOL,
            "End the search: outcome='anchor' with an accepted candidate, or 'no_anchor' with "
            "an honest reason.",
            FinishArgs,
            self.logged(FINISH_TOOL, self.finish),
        )
        return tools, finish

    def records(self) -> tuple[CandidateRecord | None, list[CandidateRecord]]:
        selected: CandidateRecord | None = None
        others: list[CandidateRecord] = []
        for base, cand in self.candidates.items():
            rec = cand.record
            if base == self.selected:
                selected = rec
            elif rec.status == "accepted":
                others.append(
                    rec.model_copy(
                        update={
                            "status": "not_selected",
                            "reason": "passed all six checks; not selected",
                        }
                    )
                )
            else:
                others.append(rec)
        return selected, others


# --- inputs, outputs, lineage -----------------------------------------------------------------


def build_messages(
    request: SynthesisRequest,
    *,
    description: str,
    lineage: LineageDB | None,
    cfg: AnchorsConfig,
    max_attempts: int,
    exclude: Collection[str],
) -> list[Message]:
    used: list[str] = []
    scenarios: list[Any] = []
    rejections: list[str] = []
    if lineage is not None:
        seen: set[str] = set()
        for u in lineage.anchor_uses():
            if u.subfield in (None, request.subfield) and u.arxiv_id not in seen:
                seen.add(u.arxiv_id)
                q = f", quality {u.quality}" if u.quality else ""
                used.append(f"{u.arxiv_id} (request {u.request_id}{q})")
        scenarios = lineage.recent_scenarios(request.subfield, cfg.recent_scenarios_k)
        by_paper: dict[str, str] = {}
        for r in lineage.rejections():
            if r.stage == STAGE and r.arxiv_id:
                by_paper[r.arxiv_id] = r.reason
        rejections = [f"{a}: {_short(why, 200)}" for a, why in list(by_paper.items())[-20:]]
    user = render(
        "anchor_discovery_task.md",
        request=request,
        description=description.strip() or "(no description)",
        used=used,
        exclude=sorted(exclude),
        scenarios=scenarios,
        rejections=rejections,
        max_attempts=max_attempts,
    )
    return [
        Message(role="system", content=render("anchor_discovery_system.md"), cache=True),
        Message(role="user", content=user, cache=True),
    ]


def write_selected(run: RunPaths, loaded: LoadedPaper, record: CandidateRecord) -> Anchor:
    ap = run.anchor_dir(loaded.fetched.meta.arxiv_id)
    if ap.source.exists():
        shutil.rmtree(ap.source)
    ap.source.mkdir(parents=True)
    if loaded.fetched.source_dir.is_dir():
        shutil.copytree(loaded.fetched.source_dir, ap.source, dirs_exist_ok=True)
    if loaded.fetched.pdf_path.is_file():
        shutil.copy2(loaded.fetched.pdf_path, ap.source / "paper.pdf")
    anchor = loaded.to_anchor().model_copy(update={"checks": record.checks})
    write_json(ap.parsed, loaded.parsed)
    write_json(ap.checks, record)
    write_json(ap.anchor, anchor)
    return anchor


def record_lineage(
    lineage: LineageDB,
    request: SynthesisRequest,
    session: _Session,
    selected: CandidateRecord | None,
    challenge_id: str | None,
) -> None:
    if selected is not None and selected.facts is not None:
        f = selected.facts
        lineage.record_anchor(
            f.versioned_id,
            f.source_sha256,
            request.request_id,
            challenge_id=challenge_id,
            source_url=f.source_url,
            subfield=request.subfield,
        )
    for base, cand in session.candidates.items():
        rec = cand.record
        if base == session.selected or not cand.persist_rejection:
            continue
        if rec.status == "rejected" and rec.stage in ("fetch", "judge"):
            lineage.record_rejection(
                STAGE, rec.reason, arxiv_id=base, request_id=request.request_id
            )


async def discover_anchor(
    request: SynthesisRequest,
    *,
    client: LLMClient,
    arxiv: ArxivClient,
    sandbox_factory: SandboxFactory,
    cfg: AnchorsConfig,
    searcher: PaperSearch | None = None,
    description: str = "",
    lineage: LineageDB | None = None,
    run: RunPaths | None = None,
    max_attempts: int = 20,
    max_turns: int = 60,
    exclude: Collection[str] = (),
    challenge_id: str | None = None,
    write_lineage: bool = True,
    code_timeout_s: float = 120.0,
) -> AnchorDiscoveryResult:
    """Run S1 for one request. Returns the outcome; LLM/budget errors propagate (after the
    partial record is written with ``outcome='error'``)."""
    sandbox = _LazySandbox(sandbox_factory)
    session = _Session(
        request,
        arxiv=arxiv,
        searcher=searcher or ArxivSearch(arxiv),
        lineage=lineage,
        cfg=cfg,
        max_attempts=max_attempts,
        exclude=exclude,
        sandbox=sandbox,
        code_timeout_s=code_timeout_s,
    )
    messages = build_messages(
        request,
        description=description,
        lineage=lineage,
        cfg=cfg,
        max_attempts=max_attempts,
        exclude=session.exclude,
    )
    tools, finish = session.tools()
    started = utcnow()

    def discovery(**kw: Any) -> AnchorDiscovery:
        selected, rejected = session.records()
        outcome = kw.pop("outcome")
        return AnchorDiscovery(
            request_id=request.request_id,
            subfield=request.subfield,
            arxiv_categories=request.arxiv_categories,
            outcome=outcome,
            selected=selected if outcome == "anchor" else None,
            rejected_candidates=rejected,
            search_log=session.log,
            attempts=session.attempts,
            max_attempts=max_attempts,
            model=client.model,
            started_at=started,
            finished_at=utcnow(),
            **kw,
        )

    try:
        result = await run_agent(client, messages, tools, finish_tool=finish, max_turns=max_turns)
    except Exception as e:
        if run is not None:
            write_json(
                run.discovery,
                discovery(outcome="error", failure_reason=f"{type(e).__name__}: {e}"),
            )
        raise
    finally:
        await sandbox.close()

    traj = result.trajectory(role=client.role, model=client.model)
    if session.selected is not None:
        rec = discovery(
            outcome="anchor",
            selection_reason=session.selection_reason,
            turns=result.turns,
            usage=result.usage,
        )
    else:
        reason = session.failure_reason or (
            f"the constructor did not call finish within {max_turns} turns"
            if not result.finished
            else "no anchor selected"
        )
        rec = discovery(
            outcome="no_anchor", failure_reason=reason, turns=result.turns, usage=result.usage
        )

    anchor: Anchor | None = None
    parsed: ParsedPaper | None = None
    if rec.selected is not None:
        cand = session.candidates[session.selected or ""]
        assert cand.loaded is not None
        parsed = cand.loaded.parsed
        anchor = (
            write_selected(run, cand.loaded, rec.selected)
            if run is not None
            else cand.loaded.to_anchor().model_copy(update={"checks": rec.selected.checks})
        )
    if run is not None:
        save_trajectory(run.discovery_trajectory, traj)
        write_json(run.discovery, rec)
    if lineage is not None and write_lineage:
        record_lineage(lineage, request, session, rec.selected, challenge_id)
    return AnchorDiscoveryResult(rec, anchor, parsed, traj)


def load_discovery(run: RunPaths) -> AnchorDiscoveryResult | None:
    """A finished S1 result from disk (for resume), or None if S1 has not completed."""
    if not run.discovery.is_file():
        return None
    rec = read_model(run.discovery, AnchorDiscovery)
    if rec.outcome == "error":
        return None
    if rec.selected is None or rec.selected.facts is None:
        return AnchorDiscoveryResult(rec)
    ap = run.anchor_dir(rec.selected.facts.arxiv_id)
    return AnchorDiscoveryResult(
        rec, read_model(ap.anchor, Anchor), read_model(ap.parsed, ParsedPaper)
    )


def make_searcher(cfg: AnchorsConfig, sources: SourcesConfig, arxiv: ArxivClient) -> PaperSearch:
    """The configured S1 search backend (``anchors.search_backend``)."""
    if cfg.search_backend == "openalex":
        return OpenAlexSearch(sources)
    return ArxivSearch(arxiv)


def default_instruction(subfield: str) -> str:
    return (
        f"Find one anchor paper in {subfield} on which a CritPt-style research-level physics "
        "challenge with exact, auto-gradable answers can be built."
    )


__all__ = [
    "AnchorDiscoveryResult",
    "FinishArgs",
    "JudgeArgs",
    "ReadArgs",
    "SearchArgs",
    "build_messages",
    "default_instruction",
    "discover_anchor",
    "load_discovery",
    "make_searcher",
]
