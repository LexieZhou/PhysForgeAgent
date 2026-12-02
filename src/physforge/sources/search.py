"""Paper search for S1: one hit format, two backends (OpenAlex, arXiv Atom API).

Search only finds candidate arXiv ids. Metadata, the primary category (needed by the
subfield check), versions and the LaTeX source always come from arXiv itself
(:meth:`ArxivClient.fetch_source`), whichever backend found the paper.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Literal, Protocol

from pydantic import Field

from physforge.schemas.anchor import ARXIV_ID_PATTERN
from physforge.schemas.base import Schema
from physforge.sources.arxiv import ArxivClient

SortBy = Literal["relevance", "submitted", "updated"]


class SearchHit(Schema):
    arxiv_id: str = Field(pattern=ARXIV_ID_PATTERN)  # base id, no version
    version: int | None = None
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    published: date | None = None
    primary_category: str | None = None  # None: unknown until the paper is fetched
    categories: list[str] = Field(default_factory=list)
    venue: str | None = None  # journal-ref (arXiv) or journal name (OpenAlex)
    doi: str | None = None
    comment: str | None = None
    cited_by_count: int | None = None
    topic: str | None = None  # OpenAlex topic / subfield, a hint only
    source: Literal["openalex", "arxiv"]


class PaperSearch(Protocol):
    name: str

    def search(
        self,
        categories: Iterable[str],
        keywords: Iterable[str],
        *,
        max_results: int,
        sort_by: SortBy = "relevance",
        from_year: int | None = None,
    ) -> list[SearchHit]: ...


class ArxivSearch:
    """The arXiv Atom API (searches restricted to the categories)."""

    name = "arxiv"

    def __init__(self, client: ArxivClient) -> None:
        self.client = client

    def search(
        self,
        categories: Iterable[str],
        keywords: Iterable[str],
        *,
        max_results: int,
        sort_by: SortBy = "relevance",
        from_year: int | None = None,
    ) -> list[SearchHit]:
        metas = self.client.search(
            list(categories), list(keywords), max_results=max_results, sort_by=sort_by
        )
        hits = [
            SearchHit(
                arxiv_id=m.arxiv_id,
                version=m.version,
                title=m.title,
                authors=m.authors,
                abstract=m.abstract,
                published=m.published.date() if m.published else None,
                primary_category=m.primary_category or None,
                categories=m.categories,
                venue=m.journal_ref,
                doi=m.doi,
                comment=m.comment,
                source="arxiv",
            )
            for m in metas
        ]
        if from_year is not None:
            hits = [h for h in hits if h.published is None or h.published.year >= from_year]
        return hits
