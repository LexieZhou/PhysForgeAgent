"""Anchors: published papers a challenge is built on, with a parsed index and suitability checks."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from physforge.schemas.base import Schema, ensure_unique

# New-style (2509.26574) or old-style (cond-mat/0601001) arXiv id, WITHOUT version suffix.
ARXIV_ID_PATTERN = r"^([0-9]{4}\.[0-9]{4,5}|[a-z\-]+(\.[A-Z]{2})?/[0-9]{7})$"


class CheckName(StrEnum):
    SUBFIELD_FIT = "subfield_fit"
    PARSEABLE_FORMAT = "parseable_format"
    SUBSTANCE = "substance"
    VERACITY = "veracity"
    NOVELTY = "novelty"
    SOLVABILITY = "solvability"


CheckBasis = Literal["code", "llm", "code+llm"]


class CheckResult(Schema):
    passed: bool
    reason: str = Field(min_length=1)
    # What decided the result: deterministic code, the constructor's judgment, or both.
    basis: CheckBasis | None = None


class AnchorCheck(Schema):
    """Outcome of the six suitability checks for one candidate anchor."""

    results: dict[CheckName, CheckResult]

    @property
    def missing(self) -> list[CheckName]:
        return [c for c in CheckName if c not in self.results]

    @property
    def failed(self) -> list[CheckName]:
        return [c for c, r in self.results.items() if not r.passed]

    @property
    def all_passed(self) -> bool:
        return not self.missing and not self.failed


class Section(Schema):
    section_id: str = Field(min_length=1)
    number: str | None = None  # e.g. "3.2"; None for unnumbered sections
    title: str
    level: int = Field(ge=0)  # 0 = section, 1 = subsection, ...
    label: str | None = None
    parent_id: str | None = None


class Equation(Schema):
    label: str | None = None  # LaTeX \label{...}
    number: str | None = None  # printed number, e.g. "12" or "3.4" or "A1"
    latex: str
    section_id: str | None = None


class PaperIndex(Schema):
    sections: list[Section] = Field(default_factory=list)
    equations: list[Equation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique(self) -> PaperIndex:
        ensure_unique([s.section_id for s in self.sections], "section ids")
        ensure_unique([e.label for e in self.equations if e.label], "equation labels")
        return self


class ParsedPaper(Schema):
    """A paper parsed from its LaTeX source (or PDF fallback): index + LLM-friendly text.

    ``text`` is the flattened body: ``\\input``s expanded, comments stripped, every numbered
    equation row carries an explicit ``\\tag{N}`` with its printed number, and ``\\eqref``/
    ``\\ref`` to known labels are replaced by the printed numbers. ``section_spans`` maps each
    section id to its ``[start, end)`` character range in ``text`` (subsections included).
    """

    source_type: Literal["latex", "pdf"]
    main_file: str | None = None
    index: PaperIndex = Field(default_factory=PaperIndex)
    text: str = ""
    section_spans: dict[str, tuple[int, int]] = Field(default_factory=dict)
    macros: list[str] = Field(default_factory=list)  # preamble macro definitions, verbatim
    warnings: list[str] = Field(default_factory=list)

    @property
    def numbered_equations(self) -> list[Equation]:
        return [e for e in self.index.equations if e.number]

    def section_text(self, section_id: str) -> str:
        start, end = self.section_spans[section_id]
        return self.text[start:end]


class Anchor(Schema):
    arxiv_id: str = Field(pattern=ARXIV_ID_PATTERN)
    version: int | None = Field(default=None, ge=1)
    title: str
    authors: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    abstract: str = ""
    journal_ref: str | None = None
    doi: str | None = None
    source_type: Literal["latex", "pdf"]
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    index: PaperIndex = Field(default_factory=PaperIndex)
    checks: AnchorCheck | None = None
