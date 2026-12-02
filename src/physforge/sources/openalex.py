"""OpenAlex as the S1 search backend: full-text search over works indexed in arXiv.

OpenAlex has no arXiv categories or versions, so a hit carries only the arXiv id plus hints
(OpenAlex topic, journal, citation count); the subfield check uses the primary category that
:meth:`ArxivClient.fetch_meta` reads from arXiv when the paper is fetched.

No personal data is sent: requests carry a generic User-Agent and, if ``$OPENALEX_API_KEY`` is
set, that key.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from datetime import date
from typing import Any

import httpx

from physforge.config import SourcesConfig
from physforge.sources.arxiv import (
    UNAVAILABLE_STATUSES,
    USER_AGENT,
    RateLimiter,
    SourceUnavailable,
    split_arxiv_id,
)
from physforge.sources.search import SearchHit, SortBy

SELECT = (
    "id,doi,display_name,publication_date,authorships,abstract_inverted_index,ids,"
    "primary_location,locations,type,cited_by_count,primary_topic"
)
ARXIV_DOI_PREFIX = "10.48550/"  # arXiv's own DataCite DOIs: not a publication


class OpenAlexError(RuntimeError):
    """A bad request or an unexpected response from OpenAlex."""


class OpenAlexUnavailable(OpenAlexError, SourceUnavailable):
    """OpenAlex refused or failed (403/429/5xx, network down)."""


def abstract_from_index(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    words: dict[int, str] = {}
    for word, positions in index.items():
        for p in positions:
            words[p] = word
    return " ".join(words[i] for i in sorted(words))


def _arxiv_id(work: dict[str, Any]) -> tuple[str, int | None] | None:
    urls = [(work.get("ids") or {}).get("arxiv")]
    urls += [loc.get("landing_page_url") for loc in work.get("locations") or []]
    for url in urls:
        if url and "arxiv.org/abs/" in url:
            try:
                return split_arxiv_id(url.replace("http://", "https://"))
            except ValueError:
                continue
    return None


def _venue(work: dict[str, Any]) -> str | None:
    src = ((work.get("primary_location") or {}).get("source")) or {}
    name = src.get("display_name")
    return None if not name or name.lower() == "arxiv" else str(name)


def _doi(work: dict[str, Any]) -> str | None:
    doi = work.get("doi")
    if not doi:
        return None
    doi = str(doi).removeprefix("https://doi.org/")
    return None if doi.lower().startswith(ARXIV_DOI_PREFIX) else doi


def _topic(work: dict[str, Any]) -> str | None:
    t = work.get("primary_topic") or {}
    if not t.get("display_name"):
        return None
    sub = (t.get("subfield") or {}).get("display_name")
    return f"{t['display_name']} ({sub})" if sub else str(t["display_name"])


def hit_from_work(work: dict[str, Any]) -> SearchHit | None:
    """A search hit, or None for a work without an arXiv version."""
    ids = _arxiv_id(work)
    if ids is None:
        return None
    pub = work.get("publication_date")
    return SearchHit(
        arxiv_id=ids[0],
        version=ids[1],
        title=" ".join(str(work.get("display_name") or "").split()),
        authors=[
            a["author"]["display_name"]
            for a in work.get("authorships") or []
            if (a.get("author") or {}).get("display_name")
        ],
        abstract=abstract_from_index(work.get("abstract_inverted_index")),
        published=date.fromisoformat(pub) if pub else None,
        venue=_venue(work),
        doi=_doi(work),
        cited_by_count=work.get("cited_by_count"),
        topic=_topic(work),
        source="openalex",
    )


class OpenAlexSearch:
    name = "openalex"

    def __init__(
        self,
        config: SourcesConfig | None = None,
        *,
        http: httpx.Client | None = None,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] | None = None,
        api_key: str | None = None,
    ) -> None:
        import time

        self.config = config or SourcesConfig()
        self._http = http or httpx.Client(
            timeout=self.config.http_timeout_s, headers={"User-Agent": USER_AGENT}
        )
        self.limiter = limiter or RateLimiter(self.config.openalex_delay_s)
        self._sleep = sleep or time.sleep
        self._api_key = api_key if api_key is not None else os.environ.get("OPENALEX_API_KEY")

    def _get(self, params: dict[str, str]) -> dict[str, Any]:
        url = f"{self.config.openalex_url.rstrip('/')}/works"
        delays = list(self.config.unavailable_backoff_s)
        while True:
            self.limiter.wait()
            try:
                resp = self._http.get(url, params=params, headers={"User-Agent": USER_AGENT})
                if resp.status_code in UNAVAILABLE_STATUSES:
                    raise OpenAlexUnavailable(f"OpenAlex answered HTTP {resp.status_code}")
                if resp.status_code != 200:
                    raise OpenAlexError(f"OpenAlex HTTP {resp.status_code}: {resp.text[:300]}")
                data: dict[str, Any] = resp.json()
                return data
            except httpx.TransportError as e:
                err: OpenAlexUnavailable = OpenAlexUnavailable(f"OpenAlex unreachable: {e}")
            except OpenAlexUnavailable as e:
                err = e
            except ValueError as e:
                raise OpenAlexError(f"OpenAlex returned invalid JSON: {e}") from e
            if not delays:
                raise err
            self._sleep(delays.pop(0))

    def search(
        self,
        categories: Iterable[str],
        keywords: Iterable[str],
        *,
        max_results: int,
        sort_by: SortBy = "relevance",
        from_year: int | None = None,
    ) -> list[SearchHit]:
        """Works indexed in arXiv matching the keywords. ``categories`` cannot be applied here
        (OpenAlex has no arXiv categories): the subfield check runs on the fetched paper."""
        query = " ".join(k.strip() for k in keywords if k.strip())
        if not query:
            raise ValueError("empty OpenAlex query: give keywords")
        filters = ["indexed_in:arxiv"]
        if from_year is not None:
            filters.append(f"from_publication_date:{from_year}-01-01")
        params = {
            "search": query,
            "filter": ",".join(filters),
            "per-page": str(min(max_results, 100)),
            "select": SELECT,
        }
        if sort_by != "relevance":
            params["sort"] = "publication_date:desc"
        if self._api_key:
            params["api_key"] = self._api_key
        data = self._get(params)
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for work in data.get("results") or []:
            hit = hit_from_work(work)
            if hit is not None and hit.arxiv_id not in seen:
                seen.add(hit.arxiv_id)
                hits.append(hit)
        return hits

    def close(self) -> None:
        self._http.close()
