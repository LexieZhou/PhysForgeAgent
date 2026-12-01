"""Fetch + parse one paper: LaTeX first, PDF fallback; build the :class:`Anchor` record."""

from __future__ import annotations

from dataclasses import dataclass

from physforge.schemas.anchor import Anchor, ParsedPaper
from physforge.sources.arxiv import ArxivClient, FetchedSource, load_readme_toplevel
from physforge.sources.latex import LatexParseError, parse_latex_source
from physforge.sources.pdf import parse_pdf


@dataclass
class LoadedPaper:
    fetched: FetchedSource
    parsed: ParsedPaper

    def to_anchor(self) -> Anchor:
        m = self.fetched.meta
        return Anchor(
            arxiv_id=m.arxiv_id,
            version=m.version,
            title=m.title,
            authors=m.authors,
            categories=m.categories,
            abstract=m.abstract,
            journal_ref=m.journal_ref,
            doi=m.doi,
            source_type=self.parsed.source_type,
            source_sha256=self.fetched.sha256,
            index=self.parsed.index,
        )


def parse_fetched(client: ArxivClient, fetched: FetchedSource) -> ParsedPaper:
    """Parse the LaTeX source; fall back to the PDF when there is none or it cannot be parsed."""
    reason: str | None = None
    if fetched.has_latex:
        try:
            hint = load_readme_toplevel(fetched.source_dir)
            return parse_latex_source(fetched.source_dir, hint)
        except LatexParseError as e:
            reason = f"LaTeX source could not be parsed ({e}); used the PDF"
    else:
        reason = "arXiv has no LaTeX source for this version; used the PDF"
    pdf = client.fetch_pdf(fetched)
    parsed = parse_pdf(pdf, timeout_s=client.config.pdf_timeout_s)
    parsed.warnings.insert(0, reason)
    return parsed


def load_paper(client: ArxivClient, arxiv_id: str, *, refresh: bool = False) -> LoadedPaper:
    fetched = client.fetch_source(arxiv_id, refresh=refresh)
    return LoadedPaper(fetched=fetched, parsed=parse_fetched(client, fetched))


@dataclass
class NumberCrossCheck:
    """Equation numbers from the LaTeX parse vs. those recovered from the PDF."""

    latex_only: list[str]
    pdf_only: list[str]
    n_latex: int
    n_pdf: int

    @property
    def agrees(self) -> bool:
        return not self.latex_only and not self.pdf_only


def crosscheck_numbers(latex: ParsedPaper, pdf: ParsedPaper) -> NumberCrossCheck:
    ln = {e.number for e in latex.numbered_equations if e.number}
    pn = {e.number for e in pdf.numbered_equations if e.number}
    return NumberCrossCheck(
        latex_only=sorted(ln - pn), pdf_only=sorted(pn - ln), n_latex=len(ln), n_pdf=len(pn)
    )
