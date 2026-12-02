"""The six S1 anchor checks: deterministic halves, and how they combine with the judgments.

- subfield_fit: code = primary arXiv category in the request's categories; judgment required.
- parseable_format: code only = LaTeX parsed with equation numbers (PDF fallback: downgraded).
- substance: code = numbered equations, page count, not erratum/comment/review; judgment required.
- veracity: code = not withdrawn, published (journal-ref / DOI)?; judgment required if unpublished.
- novelty: code = not in lineage (base id / SHA-256 / URL), not excluded; judgment required
  (no repeat of recent scenarios).
- solvability: code = the cited result exists in the paper's index; judgment required (the claim).

A check passes only if every half that applies passes. The code half is never overridden by a
judgment, so a positive judgment cannot rescue, e.g., a paper already in lineage memory.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from physforge.config import AnchorsConfig
from physforge.memory.lineage import LineageDB
from physforge.schemas.anchor import AnchorCheck, CheckBasis, CheckName, CheckResult, ParsedPaper
from physforge.schemas.discovery import CandidateFacts, Judgment, SolvabilityClaim
from physforge.sources.arxiv import FetchedSource
from physforge.sources.citations import CitationStatus, check_citation

# Checks that need the constructor's judgment on every candidate (veracity only when unpublished,
# parseable_format never).
JUDGED_CHECKS: tuple[CheckName, ...] = (
    CheckName.SUBFIELD_FIT,
    CheckName.SUBSTANCE,
    CheckName.VERACITY,
    CheckName.NOVELTY,
    CheckName.SOLVABILITY,
)

_PAGES = re.compile(r"(\d+)\s*(?:pages?|pp\.?)\b", re.IGNORECASE)
_WITHDRAWN = re.compile(r"\b(withdrawn|retracted)\b", re.IGNORECASE)
_NON_RESEARCH_TITLE = re.compile(
    r"^\s*(?:erratum|corrigendum|addendum|retraction|comment\s+on|reply\s+to|response\s+to)\b"
    r"|\b(?:a\s+review|review\s+of|tutorial|lecture\s+notes|a\s+primer)\b",
    re.IGNORECASE,
)
_NON_RESEARCH_COMMENT = re.compile(
    r"\b(?:erratum|corrigendum|extended\s+abstract|conference\s+abstract|abstract\s+only"
    r"|review\s+article|invited\s+review|lecture\s+notes)\b",
    re.IGNORECASE,
)


def pages_from_comment(comment: str | None) -> int | None:
    if not comment:
        return None
    m = _PAGES.search(comment)
    return int(m.group(1)) if m else None


def candidate_facts(fetched: FetchedSource, parsed: ParsedPaper) -> CandidateFacts:
    m = fetched.meta
    return CandidateFacts(
        arxiv_id=m.arxiv_id,
        version=m.version,
        title=m.title,
        authors=m.authors,
        primary_category=m.primary_category,
        categories=m.categories,
        comment=m.comment,
        journal_ref=m.journal_ref,
        doi=m.doi,
        published=m.published,
        source_type=parsed.source_type,
        source_sha256=fetched.sha256,
        source_url=fetched.source_url,
        pages=pages_from_comment(m.comment),
        n_sections=len(parsed.index.sections),
        n_numbered_equations=len(parsed.numbered_equations),
        parse_warnings=list(parsed.warnings),
    )


def _r(passed: bool, reason: str) -> CheckResult:
    return CheckResult(passed=passed, reason=reason, basis="code")


# --- code halves ------------------------------------------------------------------------------


def code_subfield(facts: CandidateFacts, categories: Collection[str]) -> CheckResult:
    cats = sorted(categories)
    if facts.primary_category in categories:
        return _r(True, f"primary category {facts.primary_category} is a target category")
    cross = sorted(set(facts.categories) & set(categories))
    extra = f" (only cross-listed in {cross})" if cross else ""
    return _r(False, f"primary category {facts.primary_category or '?'} is not in {cats}{extra}")


def code_parseable(facts: CandidateFacts, cfg: AnchorsConfig) -> CheckResult:
    n = facts.n_numbered_equations
    if facts.source_type == "latex":
        if n == 0:
            return _r(False, "LaTeX source parsed but no numbered equations were extracted")
        return _r(True, f"LaTeX source parsed: {n} numbered equations, {facts.n_sections} sections")
    if not cfg.allow_pdf:
        return _r(False, "no usable LaTeX source and PDF-only anchors are disabled")
    if n == 0:
        return _r(False, "no usable LaTeX source, and no equation numbers recovered from the PDF")
    return _r(True, f"[downgraded] PDF fallback: {n} equation numbers recovered (best effort)")


def code_substance(facts: CandidateFacts, cfg: AnchorsConfig) -> CheckResult:
    problems: list[str] = []
    if _NON_RESEARCH_TITLE.search(facts.title):
        problems.append(f"title looks like an erratum/comment/review: {facts.title!r}")
    if facts.comment and _NON_RESEARCH_COMMENT.search(facts.comment):
        problems.append(f"arXiv comment looks like an erratum/abstract/review: {facts.comment!r}")
    if facts.pages is not None and facts.pages < cfg.min_pages:
        problems.append(f"only {facts.pages} pages (< {cfg.min_pages})")
    n = facts.n_numbered_equations
    if n < cfg.min_numbered_equations:
        problems.append(f"only {n} numbered equations (< {cfg.min_numbered_equations})")
    if problems:
        return _r(False, "; ".join(problems))
    pages = f", {facts.pages} pages" if facts.pages is not None else ""
    return _r(True, f"{n} numbered equations (>= {cfg.min_numbered_equations}){pages}")


def code_veracity(facts: CandidateFacts, cfg: AnchorsConfig) -> tuple[CheckResult, bool]:
    """The code half and whether a judgment is still required (unpublished preprints)."""
    if facts.comment and _WITHDRAWN.search(facts.comment):
        return _r(False, f"arXiv comment says withdrawn/retracted: {facts.comment!r}"), False
    venue = facts.published_venue
    if venue:
        return _r(True, f"published: {venue}"), False
    if cfg.require_published:
        return _r(False, "unpublished preprint (no journal-ref or DOI) and publication required"), (
            False
        )
    return _r(True, "not withdrawn; unpublished preprint (no journal-ref or DOI)"), True


def code_novelty(
    facts: CandidateFacts, lineage: LineageDB | None, exclude: Collection[str] = ()
) -> CheckResult:
    if facts.arxiv_id in exclude:
        return _r(False, f"{facts.arxiv_id} is excluded for this request (used by its parent)")
    if lineage is not None:
        if lineage.is_used(arxiv_id=facts.arxiv_id):
            return _r(False, f"{facts.arxiv_id} (some version) is already in lineage memory")
        if lineage.is_used(sha256=facts.source_sha256, source_url=facts.source_url):
            return _r(False, "the same source (SHA-256 / URL) is already in lineage memory")
    return _r(True, "not in lineage memory (base id, SHA-256 and source URL all new)")


def code_solvability(claim: SolvabilityClaim | None, parsed: ParsedPaper) -> CheckResult:
    if claim is None:
        return _r(False, "no solvability claim (target result + citation + method sketch)")
    chk = check_citation(claim.citation, parsed.index, parsed.source_type)
    if chk.status == CitationStatus.ERROR:
        return _r(False, "cited result not found in the paper: " + "; ".join(chk.errors))
    where = []
    if chk.equation is not None:
        where.append(f"Eq. ({chk.equation.number})")
    if chk.section is not None:
        where.append(f"Sec. {chk.section.number or chk.section.title}")
    loc = " in ".join(where) if where else "the cited location"
    if chk.status == CitationStatus.UNVERIFIABLE:
        return _r(True, f"citation unverifiable on a PDF-parsed paper ({'; '.join(chk.errors)})")
    return _r(True, f"cited result exists: {loc}")


# --- combining --------------------------------------------------------------------------------


def combine(
    code: CheckResult | None, judgment: Judgment | None, *, judgment_required: bool
) -> CheckResult:
    """Pass iff every applicable half passes; the reason quotes both halves."""
    parts: list[str] = []
    passed = True
    if code is not None:
        parts.append(f"code: {code.reason}")
        passed = passed and code.passed
    if judgment is not None:
        parts.append(f"judgment: {judgment.reason}")
        passed = passed and judgment.passed
    elif judgment_required:
        parts.append("judgment: missing (required for this check)")
        passed = False
    if not parts:
        raise ValueError("a check needs a code half or a judgment")
    basis: CheckBasis
    if code is not None and judgment is not None:
        basis = "code+llm"
    elif code is not None:
        basis = "code"
    else:
        basis = "llm"
    return CheckResult(passed=passed, reason="; ".join(parts), basis=basis)


def code_checks(
    facts: CandidateFacts,
    *,
    categories: Collection[str],
    cfg: AnchorsConfig,
    lineage: LineageDB | None,
    exclude: Collection[str] = (),
) -> dict[CheckName, CheckResult]:
    """The code halves available right after fetching (solvability needs a claim)."""
    return {
        CheckName.SUBFIELD_FIT: code_subfield(facts, categories),
        CheckName.PARSEABLE_FORMAT: code_parseable(facts, cfg),
        CheckName.SUBSTANCE: code_substance(facts, cfg),
        CheckName.VERACITY: code_veracity(facts, cfg)[0],
        CheckName.NOVELTY: code_novelty(facts, lineage, exclude),
    }


def evaluate(
    facts: CandidateFacts,
    parsed: ParsedPaper,
    judgments: dict[CheckName, Judgment | None],
    claim: SolvabilityClaim | None,
    *,
    categories: Collection[str],
    cfg: AnchorsConfig,
    lineage: LineageDB | None,
    exclude: Collection[str] = (),
) -> AnchorCheck:
    """All six checks for one candidate."""
    code = code_checks(facts, categories=categories, cfg=cfg, lineage=lineage, exclude=exclude)
    veracity_needs_judgment = code_veracity(facts, cfg)[1]
    results = {
        CheckName.SUBFIELD_FIT: combine(
            code[CheckName.SUBFIELD_FIT],
            judgments.get(CheckName.SUBFIELD_FIT),
            judgment_required=True,
        ),
        CheckName.PARSEABLE_FORMAT: code[CheckName.PARSEABLE_FORMAT],
        CheckName.SUBSTANCE: combine(
            code[CheckName.SUBSTANCE], judgments.get(CheckName.SUBSTANCE), judgment_required=True
        ),
        CheckName.VERACITY: combine(
            code[CheckName.VERACITY],
            judgments.get(CheckName.VERACITY),
            judgment_required=veracity_needs_judgment,
        ),
        CheckName.NOVELTY: combine(
            code[CheckName.NOVELTY], judgments.get(CheckName.NOVELTY), judgment_required=True
        ),
        CheckName.SOLVABILITY: combine(
            code_solvability(claim, parsed),
            judgments.get(CheckName.SOLVABILITY),
            judgment_required=True,
        ),
    }
    return AnchorCheck(results=results)


def summarize_failures(check: AnchorCheck) -> str:
    """One line naming the failed (or missing) checks with their reasons."""
    parts = [f"{c}: {check.results[c].reason}" for c in check.failed]
    parts += [f"{c}: not evaluated" for c in check.missing]
    return " | ".join(parts) if parts else "all six checks passed"
