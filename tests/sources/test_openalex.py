"""OpenAlex search backend, offline (a real response saved on 2026-12-01 + synthetic works)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from physforge.config import SourcesConfig
from physforge.sources.arxiv import RateLimiter, SourceUnavailable
from physforge.sources.openalex import (
    OpenAlexError,
    OpenAlexSearch,
    OpenAlexUnavailable,
    abstract_from_index,
    hit_from_work,
)
from tests.sources.fakes import SOURCE_FIXTURES

SAVED = json.loads((SOURCE_FIXTURES / "openalex_search.json").read_text())


class Server:
    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0) if self.responses else httpx.Response(200, json=SAVED)


def client(server: Server, **kw: Any) -> tuple[OpenAlexSearch, list[float]]:
    sleeps: list[float] = []
    oa = OpenAlexSearch(
        SourcesConfig(),
        http=httpx.Client(transport=httpx.MockTransport(server)),
        limiter=RateLimiter(0),
        sleep=sleeps.append,
        api_key=kw.pop("api_key", ""),
    )
    return oa, sleeps


def test_saved_response_parses_to_arxiv_hits():
    oa, _ = client(Server())
    hits = oa.search(["quant-ph"], ["separability", "Lindblad"], max_results=5)
    assert [h.arxiv_id for h in hits] == [
        "2412.08724",
        "quant-ph/0408165",
        "quant-ph/0009003",
        "1103.3793",
        "1106.2841",
    ]
    h = hits[0]
    assert h.title == "Separability Lindblad equation for dynamical open-system entanglement"
    assert h.venue == "Physical Review A" and h.doi == "10.1103/kd3b-bfxq"
    assert h.cited_by_count == 8 and h.source == "openalex"
    assert h.primary_category is None  # OpenAlex has no arXiv categories
    # OpenAlex holds the journal's abstract; the arXiv abstract replaces it when fetched
    assert h.abstract.startswith("The authors devise a nonlinear quantum master equation")
    assert h.topic and "Quantum Information" in h.topic
    assert h.authors[0] == "Julien Pinske"


def test_request_parameters_and_no_personal_data():
    server = Server()
    oa, _ = client(server, api_key="k123")
    oa.search(
        ["quant-ph"],
        ["spin chain", " transfer matrix "],
        max_results=500,
        sort_by="submitted",
        from_year=2020,
    )
    params = dict(server.requests[0].url.params)
    assert params["search"] == "spin chain transfer matrix"
    assert params["filter"] == "indexed_in:arxiv,from_publication_date:2020-01-01"
    assert params["per-page"] == "100" and params["sort"] == "publication_date:desc"
    assert params["api_key"] == "k123" and "mailto" not in params
    server = Server()
    oa, _ = client(server)
    oa.search([], ["x"], max_results=3)
    params = dict(server.requests[0].url.params)
    assert (
        "api_key" not in params
        and "sort" not in params
        and params["filter"] == ("indexed_in:arxiv")
    )
    assert server.requests[0].headers["user-agent"].startswith("physforge/")


def test_works_without_arxiv_are_skipped_and_arxiv_dois_dropped():
    assert hit_from_work({"display_name": "Journal only", "ids": {}}) is None
    h = hit_from_work(
        {
            "display_name": "Preprint",
            "ids": {},
            "locations": [{"landing_page_url": "http://arxiv.org/abs/2501.00001v3"}],
            "doi": "https://doi.org/10.48550/arxiv.2501.00001",
            "primary_location": {"source": {"display_name": "arXiv (Cornell University)"}},
            "publication_date": "2025-01-02",
        }
    )
    assert h is not None and h.arxiv_id == "2501.00001" and h.version == 3
    assert h.doi is None
    assert h.published is not None and h.published.year == 2025
    assert abstract_from_index({"b": [1], "a": [0], "c": [2, 3]}) == "a b c c"
    assert abstract_from_index(None) == ""


def test_duplicate_arxiv_ids_are_merged():
    work = SAVED["results"][0]
    server = Server(httpx.Response(200, json={"results": [work, work]}))
    oa, _ = client(server)
    assert len(oa.search([], ["x"], max_results=5)) == 1


def test_outage_is_retried_then_unavailable():
    server = Server(httpx.Response(429), httpx.Response(503))
    oa, sleeps = client(server)
    assert len(oa.search([], ["x"], max_results=5)) == 5  # third try succeeds
    assert sleeps == [30.0, 120.0]
    server = Server(httpx.Response(403), httpx.Response(403), httpx.Response(403))
    oa, _ = client(server)
    with pytest.raises(OpenAlexUnavailable) as ei:
        oa.search([], ["x"], max_results=5)
    assert isinstance(ei.value, SourceUnavailable)


def test_bad_request_and_empty_query():
    oa, sleeps = client(Server(httpx.Response(400, text="bad filter")))
    with pytest.raises(OpenAlexError, match="bad filter") as ei:
        oa.search([], ["x"], max_results=5)
    assert not isinstance(ei.value, SourceUnavailable) and sleeps == []
    with pytest.raises(ValueError):
        oa.search([], ["  "], max_results=5)
