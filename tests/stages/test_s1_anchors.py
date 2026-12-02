"""S1 anchor discovery with a scripted constructor, offline arXiv (real fixture papers), and
an in-memory lineage DB: tools, checks, attempts, outputs, lineage and resume."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import arxiv
import pytest

from physforge.config import AnchorsConfig
from physforge.llm import BudgetExceeded, BudgetTracker
from physforge.llm.mock import MockLLMClient, mock_text, mock_tool_call
from physforge.memory.lineage import LineageDB
from physforge.pipeline.artifacts import RunPaths, load_trajectory, read_model
from physforge.sandbox.base import ExecResult, Sandbox
from physforge.schemas.anchor import Anchor, CheckName, ParsedPaper
from physforge.schemas.discovery import AnchorDiscovery, CandidateRecord
from physforge.schemas.labels import ProblemType
from physforge.schemas.request import SynthesisRequest
from physforge.stages.s1_anchors import discover_anchor, load_discovery
from tests.sources.fakes import FIXTURES, FakeArxiv, fixture_eprint

QP = "2412.08724"  # quant-ph, PRA, 19 numbered equations, no sections
QP2 = "1003.1248"  # quant-ph, 28 equations
SM = "2604.16992"  # cond-mat.stat-mech, 80 equations


DIRS = {QP: "2412.08724v2", QP2: "1003.1248v1", SM: "2604.16992v1"}


def fixture_result(name: str) -> arxiv.Result:
    m = json.loads((FIXTURES / DIRS.get(name, name) / "meta.json").read_text())
    vid = f"{m['arxiv_id']}v{m['version']}"
    return arxiv.Result(
        entry_id=f"http://arxiv.org/abs/{vid}",
        title=m["title"],
        authors=[arxiv.Result.Author(a) for a in m["authors"]],
        summary=m["abstract"],
        comment=m["comment"],
        journal_ref=m["journal_ref"],
        doi=m["doi"],
        primary_category=m["primary_category"],
        categories=m["categories"],
        published=datetime.fromisoformat(m["published"]) if m.get("published") else None,
        links=[],
    )


def fake_arxiv(names: list[str]) -> FakeArxiv:
    fa = FakeArxiv()
    for n in names:
        fa.add(fixture_result(n), eprint=fixture_eprint(DIRS.get(n, n)))
    return fa


class FakeSandbox(Sandbox):
    instances = 0

    def __init__(self) -> None:
        super().__init__(network=False)
        FakeSandbox.instances += 1
        self.closed = False

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        self.closed = True

    async def run_command(self, argv: list[str], timeout_s: float | None = None) -> ExecResult:
        return ExecResult(stdout="0.5\n", stderr="", exit_code=0, duration_s=0.01)

    async def write_file(self, path: str, content: str | bytes) -> None:
        pass

    async def read_file(self, path: str) -> bytes:
        return b""


def request(
    rid: str = "r1", cats: list[str] | None = None, sub: str = "quant-ph"
) -> SynthesisRequest:
    return SynthesisRequest(
        request_id=rid,
        subfield=sub,
        arxiv_categories=cats or ["quant-ph"],
        instruction="Find one anchor.",
    )


OK = {"passed": True, "reason": "fine"}


def judge(arxiv_id: str, **over: Any) -> Any:
    args: dict[str, Any] = {
        "arxiv_id": arxiv_id,
        "subfield_fit": {"passed": True, "reason": "open-system entanglement is quant-ph"},
        "substance": {"passed": True, "reason": "derives nonlinear master equations"},
        "novelty": {"passed": True, "reason": "no similar scenario in lineage"},
        "solvability": {"passed": True, "reason": "closed form, easy to integrate"},
        "solvability_claim": {
            "target_result": "solution of the separability Lindblad equation for the swap",
            "citation": {"equation_number": "19"},
            "paper_value": None,
            "method_sketch": "integrate the nonlinear two-qubit master equation with scipy",
            "computation": "both",
        },
    }
    args.update(over)
    return mock_tool_call("judge_candidate", args)


def finish(outcome: str = "anchor", arxiv_id: str | None = QP, reason: str = "best") -> Any:
    args: dict[str, Any] = {"outcome": outcome, "reason": reason}
    if arxiv_id is not None:
        args["arxiv_id"] = arxiv_id
    return mock_tool_call("finish", args)


def search(*kw: str) -> Any:
    return mock_tool_call("arxiv_search", {"keywords": list(kw) or ["entanglement"]})


def fetch(arxiv_id: str) -> Any:
    return mock_tool_call("arxiv_fetch", {"arxiv_id": arxiv_id})


def tool_outputs(client: MockLLMClient) -> list[str]:
    """Every tool result the model saw, in order (from the last recorded call)."""
    last = client.calls[-1].messages
    return [m.content or "" for m in last if m.role == "tool"]


async def run(
    script: list[Any],
    tmp_path: Path,
    *,
    papers: list[str] | None = None,
    lineage: LineageDB | None = None,
    req: SynthesisRequest | None = None,
    budget: BudgetTracker | None = None,
    **kw: Any,
) -> tuple[Any, MockLLMClient, FakeArxiv]:
    fa = fake_arxiv(papers or [QP, QP2, SM])
    client = MockLLMClient(script, role="constructor", model="mock-constructor", budget=budget)
    db = lineage if lineage is not None else LineageDB(":memory:")
    with fa.client(tmp_path / "cache") as ax:
        result = await discover_anchor(
            req or request(),
            client=client,
            arxiv=ax,
            sandbox_factory=FakeSandbox,
            cfg=kw.pop("cfg", AnchorsConfig()),
            description="Quantum information and optics.",
            lineage=db,
            run=RunPaths(tmp_path / "run"),
            **kw,
        )
    return result, client, fa


async def test_happy_path_writes_all_artifacts_and_records_lineage(tmp_path: Path):
    db = LineageDB(":memory:")
    script = [
        search("separability", "Lindblad"),
        fetch(QP),
        mock_tool_call("read_section", {"arxiv_id": QP, "equation": "19"}),
        mock_tool_call("code_exec", {"code": "print(0.5)"}),
        judge(QP),
        finish(reason="clean closed-form result"),
    ]
    result, client, _ = await run(script, tmp_path, lineage=db, challenge_id="c1")
    assert result.found and client.remaining == 0
    d = result.discovery
    assert d.outcome == "anchor" and d.selection_reason == "clean closed-form result"
    assert d.selected is not None and d.selected.arxiv_id == f"{QP}v2"
    assert d.selected.checks.all_passed and set(d.selected.checks.results) == set(CheckName)
    assert d.attempts == 2 and d.turns == 6 and d.model == "mock-constructor"
    assert [e.tool for e in d.search_log] == [
        "arxiv_search",
        "arxiv_fetch",
        "read_section",
        "code_exec",
        "judge_candidate",
        "finish",
    ]
    assert d.search_log[3].arguments == {"code_chars": 10}
    assert result.claim is not None and result.claim.citation.equation_number == "19"

    # fresh context, the right tools
    first = client.calls[0]
    assert [m.role for m in first.messages] == ["system", "user"]
    assert {t.name for t in first.tools} == {
        "arxiv_search",
        "arxiv_fetch",
        "read_section",
        "code_exec",
        "judge_candidate",
        "finish",
    }
    outs = tool_outputs(client)
    assert "Separability Lindblad equation" in outs[0]
    assert "19 numbered equations" in outs[1] and "parseable_format: PASS" in outs[1]
    assert "\\tag{19}" in outs[2]
    assert "0.5" in outs[3]
    assert outs[4].startswith(f"{QP}v2: ACCEPTED")

    # artifacts
    run_paths = RunPaths(tmp_path / "run")
    disc = read_model(run_paths.discovery, AnchorDiscovery)
    assert disc == d
    ap = run_paths.anchor_dir(QP)
    assert any(ap.source.glob("*.tex"))
    assert read_model(ap.checks, CandidateRecord) == d.selected
    anchor = read_model(ap.anchor, Anchor)
    assert anchor.arxiv_id == QP and anchor.version == 2 and anchor.checks == d.selected.checks
    assert read_model(ap.parsed, ParsedPaper).source_type == "latex"
    assert load_trajectory(run_paths.discovery_trajectory).role == "constructor"

    # lineage
    uses = db.anchor_uses(QP)
    assert len(uses) == 1 and uses[0].challenge_id == "c1" and uses[0].subfield == "quant-ph"
    assert uses[0].sha256 == anchor.source_sha256
    assert db.rejections() == []


async def test_rejected_candidate_is_recorded_then_another_accepted(tmp_path: Path):
    db = LineageDB(":memory:")
    script = [
        search(),
        fetch(SM),  # cond-mat.stat-mech primary: subfield code half fails
        judge(
            SM,
            solvability_claim={
                "target_result": "free energy with Brascamp-Kunz boundary conditions",
                "citation": {"equation_number": "39"},
                "method_sketch": "evaluate the product formula numerically with numpy",
            },
        ),
        fetch(QP),
        judge(QP),
        finish(),
    ]
    result, client, _ = await run(script, tmp_path, lineage=db)
    outs = tool_outputs(client)
    assert outs[2].startswith(f"{SM}v1: REJECTED") and "subfield_fit: FAIL" in outs[2]
    d = result.discovery
    assert d.selected is not None and d.selected.arxiv_id == f"{QP}v2"
    [rej] = d.rejected_candidates
    assert rej.arxiv_id == f"{SM}v1" and rej.status == "rejected" and rej.stage == "judge"
    assert rej.checks.failed == [CheckName.SUBFIELD_FIT]
    assert "cond-mat.stat-mech" in rej.reason
    assert [r.arxiv_id for r in db.rejections()] == [SM]
    assert db.rejections()[0].stage == "s1"


async def test_fetched_but_not_judged_and_accepted_but_not_selected(tmp_path: Path):
    script = [fetch(QP2), fetch(QP), judge(QP), finish()]
    result, _, _ = await run(script, tmp_path)
    [rej] = result.discovery.rejected_candidates
    assert rej.stage == "not_judged" and rej.reason == "fetched but never judged"
    assert CheckName.SOLVABILITY in rej.checks.missing  # code halves only
    db = LineageDB(":memory:")
    claim2 = {
        "target_result": "a result",
        "citation": {"equation_number": "5"},
        "method_sketch": "evaluate the closed form numerically with numpy",
    }
    script = [
        fetch(QP2),
        judge(QP2, solvability_claim=claim2, veracity=OK),
        fetch(QP),
        judge(QP),
        finish(),
    ]
    result, _, _ = await run(script, tmp_path / "b", lineage=db)
    [other] = result.discovery.rejected_candidates
    assert other.status == "not_selected" and other.checks.all_passed
    assert db.rejections() == []  # not-selected / not-judged are not rejections


async def test_used_paper_is_flagged_refused_and_not_counted(tmp_path: Path):
    db = LineageDB(":memory:")
    db.record_anchor(f"{QP}v1", "f" * 64, "r0", subfield="quant-ph")
    script = [search(), fetch(QP), fetch(QP2), finish("no_anchor", None, reason="nothing good")]
    result, client, fa = await run(script, tmp_path, lineage=db)
    outs = tool_outputs(client)
    assert "USED (in lineage memory)" in outs[0]
    assert outs[1].startswith("ERROR: ") and "already used" in outs[1]
    d = result.discovery
    assert d.attempts == 2  # search + the QP2 fetch; the refused fetch is free
    assert not any(QP in url for url in fa.requests)
    refused = next(c for c in d.rejected_candidates if c.arxiv_id == QP)
    assert refused.stage == "fetch" and refused.checks.results[CheckName.NOVELTY].passed is False
    user = client.calls[0].messages[1].content or ""
    assert f"{QP} (request r0)" in user
    assert db.rejections() == []  # a lineage refusal is not logged again


async def test_second_run_does_not_pick_first_runs_paper(tmp_path: Path):
    db = LineageDB(":memory:")
    first, _, _ = await run([fetch(QP), judge(QP), finish()], tmp_path / "1", lineage=db)
    assert first.found
    script = [
        fetch(QP),
        fetch(QP2),
        judge(
            QP2,
            veracity=OK,
            solvability_claim={
                "target_result": "a result",
                "citation": {"equation_number": "5"},
                "method_sketch": "evaluate the closed form numerically with numpy",
            },
        ),
        finish(arxiv_id=QP2),
    ]
    second, client, _ = await run(script, tmp_path / "2", lineage=db, req=request("r2"))
    assert tool_outputs(client)[0].startswith("ERROR: ")
    assert second.discovery.selected is not None
    assert second.discovery.selected.arxiv_id == f"{QP2}v1"
    assert [u.arxiv_id for u in db.anchor_uses()] == [QP, QP2]


async def test_attempt_limit_and_honest_failure(tmp_path: Path):
    script = [search(), fetch(QP), finish("no_anchor", None, reason="attempts exhausted")]
    result, client, _ = await run(script, tmp_path, max_attempts=1)
    outs = tool_outputs(client)
    assert "attempt limit reached (1)" in outs[1]
    d = result.discovery
    assert d.outcome == "no_anchor" and d.failure_reason == "attempts exhausted"
    assert d.selected is None and not result.found and result.anchor is None
    on_disk = read_model(RunPaths(tmp_path / "run").discovery, AnchorDiscovery)
    assert on_disk.outcome == "no_anchor"
    assert not RunPaths(tmp_path / "run").anchor_dir(QP).dir.exists()


async def test_finish_requires_an_accepted_candidate(tmp_path: Path):
    script = [fetch(QP), finish(), finish("anchor", None), judge(QP), finish()]
    result, client, _ = await run(script, tmp_path)
    outs = tool_outputs(client)
    assert outs[1].startswith("ERROR: ") and "has not passed all six checks" in outs[1]
    assert outs[2].startswith("ERROR: ") and "needs the arxiv_id" in outs[2]
    assert result.found


async def test_judge_validation_errors_are_not_counted(tmp_path: Path):
    no_claim = judge(QP, solvability_claim=None)
    script = [
        judge(QP),
        fetch(QP2),
        judge(
            QP2,
            veracity=None,
            solvability_claim={
                "target_result": "x",
                "citation": {"equation_number": "5"},
                "method_sketch": "evaluate the closed form numerically with numpy",
            },
        ),
        fetch(QP),
        no_claim,
        judge(QP),
        finish(),
    ]
    result, client, _ = await run(script, tmp_path)
    outs = tool_outputs(client)
    assert "has not been fetched" in outs[0]
    assert "unpublished" in outs[2] and "veracity" in outs[2]
    assert "solvability_claim is required" in outs[4]
    assert result.discovery.selected is not None
    assert result.discovery.selected.judgments == 1


async def test_rejudge_limit_and_history(tmp_path: Path):
    bad = {
        "target_result": "x",
        "citation": {"equation_number": "77"},
        "method_sketch": "evaluate the closed form numerically with numpy",
    }
    script = [
        fetch(QP),
        judge(QP, solvability_claim=bad),
        judge(QP, solvability_claim=bad),
        judge(QP),
        finish("no_anchor", None, reason="citation trouble"),
    ]
    result, client, _ = await run(script, tmp_path)
    outs = tool_outputs(client)
    assert "REJECTED" in outs[1] and "solvability: FAIL" in outs[1] and "1 left" in outs[1]
    assert "REJECTED" in outs[2]
    assert "already judged 2 times" in outs[3]
    [rej] = result.discovery.rejected_candidates
    assert rej.judgments == 2 and len(rej.history) == 1


async def test_read_section_by_number_and_errors(tmp_path: Path):
    req = request(cats=["cond-mat.stat-mech"], sub="stat-mech")
    script = [
        fetch(SM),
        mock_tool_call("read_section", {"arxiv_id": SM, "section": "III A"}),
        mock_tool_call("read_section", {"arxiv_id": SM, "section": "IX Z"}),
        mock_tool_call("read_section", {"arxiv_id": SM, "equation": "999"}),
        mock_tool_call("read_section", {"arxiv_id": SM, "offset": 100}),
        mock_tool_call("read_section", {"arxiv_id": QP}),
        finish("no_anchor", None, reason="test"),
    ]
    _, client, _ = await run(script, tmp_path, req=req)
    outs = tool_outputs(client)
    assert "III A Transfer matrix" in outs[0] and "[eqs " in outs[0]
    assert outs[1].startswith("[section III A 'Transfer matrix', characters 0-")
    assert "section 'IX Z' not found" in outs[2] and "Introduction" in outs[2]
    assert "equation '999' not found" in outs[3]
    assert outs[4].startswith("[the paper from the start, characters 100-")
    assert "has not been fetched" in outs[5]


async def test_fetch_failure_is_a_rejected_candidate(tmp_path: Path):
    fa = fake_arxiv([QP])
    gone = fixture_result(QP2)
    fa.add(gone)  # metadata but no e-print: 404 like a withdrawn paper
    client = MockLLMClient([fetch(QP2), finish("no_anchor", None, reason="x")], role="constructor")
    db = LineageDB(":memory:")
    with fa.client(tmp_path / "cache") as ax:
        result = await discover_anchor(
            request(),
            client=client,
            arxiv=ax,
            sandbox_factory=FakeSandbox,
            cfg=AnchorsConfig(),
            lineage=db,
            run=RunPaths(tmp_path / "run"),
        )
    [rej] = result.discovery.rejected_candidates
    assert rej.stage == "fetch" and "404" in rej.reason
    assert [r.arxiv_id for r in db.rejections()] == [QP2]


async def test_no_finish_within_max_turns(tmp_path: Path):
    result, _, _ = await run([search(), mock_text("thinking..."), search()], tmp_path, max_turns=3)
    d = result.discovery
    assert d.outcome == "no_anchor" and "did not call finish within 3 turns" in (
        d.failure_reason or ""
    )


async def test_budget_error_writes_partial_record_and_propagates(tmp_path: Path):
    budget = BudgetTracker(0.01)
    script = [search(), fetch(QP)]
    script[1] = mock_tool_call("arxiv_fetch", {"arxiv_id": QP}, cost=1.0)
    with pytest.raises(BudgetExceeded):
        await run(script, tmp_path, budget=budget)
    d = read_model(RunPaths(tmp_path / "run").discovery, AnchorDiscovery)
    assert d.outcome == "error" and "BudgetExceeded" in (d.failure_reason or "")
    assert d.attempts == 1


async def test_sandbox_started_lazily_and_closed(tmp_path: Path):
    FakeSandbox.instances = 0
    await run([search(), finish("no_anchor", None, reason="x")], tmp_path)
    assert FakeSandbox.instances == 0
    await run(
        [
            mock_tool_call("code_exec", {"code": "print(1)"}),
            mock_tool_call("code_exec", {"code": "print(2)"}),
            finish("no_anchor", None, reason="x"),
        ],
        tmp_path / "b",
    )
    assert FakeSandbox.instances == 1


async def test_prompt_contains_lineage_memory(tmp_path: Path):
    db = LineageDB(":memory:")
    db.record_scenario(
        "c0",
        "quant-ph",
        "Amplitude damping of a GHZ state; threshold time",
        [ProblemType.MODIFIED_RESULT],
        arxiv_id="2001.00001v1",
    )
    db.record_scenario("c9", "stat-mech", "OTHER SUBFIELD SCENARIO", [ProblemType.OMITTED_STEPS])
    db.record_rejection("s1", "only numerics", arxiv_id="2002.00002")
    db.record_anchor("2003.00003v1", "e" * 64, "r0", subfield="stat-mech")
    _, client, _ = await run(
        [finish("no_anchor", None, reason="x")], tmp_path, lineage=db, exclude=["2104.00004v2"]
    )
    user = client.calls[0].messages[1].content or ""
    assert "Amplitude damping of a GHZ state" in user and "modified_result" in user
    assert "OTHER SUBFIELD SCENARIO" not in user
    assert "2002.00002: only numerics" in user
    assert "2003.00003" not in user  # another subfield's anchor
    assert "2104.00004" in user  # exclusion, as a base id
    assert "Quantum information and optics." in user
    system = client.calls[0].messages[0].content or ""
    assert "Report failure honestly" in system


async def test_excluded_paper_is_refused(tmp_path: Path):
    script = [fetch(QP), finish("no_anchor", None, reason="x")]
    _, client, _ = await run(script, tmp_path, exclude=[f"{QP}v1"])
    assert "excluded" in tool_outputs(client)[0]


async def test_load_discovery_round_trip(tmp_path: Path):
    paths = RunPaths(tmp_path / "run")
    assert load_discovery(paths) is None
    result, _, _ = await run([fetch(QP), judge(QP), finish()], tmp_path)
    loaded = load_discovery(paths)
    assert loaded is not None and loaded.found
    assert loaded.discovery == result.discovery
    assert loaded.anchor == result.anchor
    assert loaded.parsed is not None and loaded.parsed.text == result.parsed.text


async def test_load_discovery_ignores_error_records(tmp_path: Path):
    budget = BudgetTracker(0.01)
    with pytest.raises(BudgetExceeded):
        await run(
            [mock_tool_call("arxiv_search", {"keywords": ["x"]}, cost=1.0)], tmp_path, budget=budget
        )
    assert load_discovery(RunPaths(tmp_path / "run")) is None


async def test_arxiv_outage_fails_the_stage_instead_of_burning_attempts(tmp_path: Path):
    from physforge.sources.arxiv import ArxivUnavailable

    fa = fake_arxiv([QP])
    fa.fail_searches = 10
    client = MockLLMClient([search(), finish("no_anchor", None, reason="x")], role="constructor")
    with fa.client(tmp_path / "cache") as ax, pytest.raises(ArxivUnavailable):
        await discover_anchor(
            request(),
            client=client,
            arxiv=ax,
            sandbox_factory=FakeSandbox,
            cfg=AnchorsConfig(),
            lineage=LineageDB(":memory:"),
            run=RunPaths(tmp_path / "run"),
        )
    d = read_model(RunPaths(tmp_path / "run").discovery, AnchorDiscovery)
    assert d.outcome == "error" and "ArxivUnavailable" in (d.failure_reason or "")
    assert client.remaining == 1  # the agent never saw the failure as a tool result


# --- OpenAlex-style search backend -------------------------------------------------------------


class FakeSearcher:
    """Hits without arXiv categories, like OpenAlex; or an outage."""

    name = "openalex"

    def __init__(self, hits: list[Any] | None = None, down: bool = False) -> None:
        self.hits = hits or []
        self.down = down
        self.calls: list[dict[str, Any]] = []

    def search(self, categories: Any, keywords: Any, **kw: Any) -> list[Any]:
        from physforge.sources.openalex import OpenAlexUnavailable

        self.calls.append({"keywords": list(keywords), **kw})
        if self.down:
            raise OpenAlexUnavailable("OpenAlex answered HTTP 429")
        return self.hits


def oa_hit(arxiv_id: str, **kw: Any) -> Any:
    from physforge.sources.search import SearchHit

    base: dict[str, Any] = {
        "arxiv_id": arxiv_id,
        "title": f"Paper {arxiv_id}",
        "source": "openalex",
        "cited_by_count": 8,
        "topic": "Quantum Information (Optics)",
        "venue": "Physical Review A",
    }
    base.update(kw)
    return SearchHit(**base)


async def test_openalex_hits_show_hints_and_citations_reach_the_facts(tmp_path: Path):
    searcher = FakeSearcher([oa_hit(QP), oa_hit(SM, cited_by_count=None, topic=None)])
    script = [
        mock_tool_call("arxiv_search", {"keywords": ["Lindblad"], "from_year": 2020}),
        fetch(QP),
        judge(QP),
        finish(),
    ]
    result, client, _ = await run(script, tmp_path, searcher=searcher)
    outs = tool_outputs(client)
    assert outs[0].startswith("2 results from openalex")
    assert "[arXiv category checked on fetch]" in outs[0]
    assert "topic: Quantum Information (Optics)" in outs[0] and "cited by 8" in outs[0]
    assert "cited by 8 (OpenAlex)" in outs[1]
    assert searcher.calls[0]["from_year"] == 2020
    sel = result.discovery.selected
    assert sel is not None and sel.facts is not None and sel.facts.cited_by_count == 8


async def test_known_category_outside_targets_is_marked(tmp_path: Path):
    searcher = FakeSearcher(
        [
            oa_hit(
                SM,
                primary_category="cond-mat.stat-mech",
                categories=["cond-mat.stat-mech", "math-ph"],
            )
        ]
    )
    _, client, _ = await run(
        [search(), finish("no_anchor", None, reason="x")], tmp_path, searcher=searcher
    )
    assert "[cond-mat.stat-mech; also math-ph NOT A TARGET CATEGORY]" in tool_outputs(client)[0]


async def test_openalex_outage_fails_the_stage(tmp_path: Path):
    from physforge.sources.openalex import OpenAlexUnavailable

    client = MockLLMClient([search(), finish("no_anchor", None, reason="x")], role="constructor")
    fa = fake_arxiv([QP])
    with fa.client(tmp_path / "cache") as ax, pytest.raises(OpenAlexUnavailable):
        await discover_anchor(
            request(),
            client=client,
            arxiv=ax,
            sandbox_factory=FakeSandbox,
            cfg=AnchorsConfig(),
            searcher=FakeSearcher(down=True),
            lineage=LineageDB(":memory:"),
            run=RunPaths(tmp_path / "run"),
        )
    d = read_model(RunPaths(tmp_path / "run").discovery, AnchorDiscovery)
    assert d.outcome == "error" and "OpenAlexUnavailable" in (d.failure_reason or "")


def test_make_searcher_follows_config(tmp_path: Path):
    from physforge.config import SourcesConfig
    from physforge.sources.openalex import OpenAlexSearch
    from physforge.sources.search import ArxivSearch
    from physforge.stages.s1_anchors import make_searcher

    with fake_arxiv([QP]).client(tmp_path) as ax:
        assert isinstance(make_searcher(AnchorsConfig(), SourcesConfig(), ax), OpenAlexSearch)
        arx = make_searcher(AnchorsConfig(search_backend="arxiv"), SourcesConfig(), ax)
        assert isinstance(arx, ArxivSearch)
