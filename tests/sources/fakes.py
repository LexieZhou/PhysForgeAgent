"""Offline stand-ins for arXiv: Atom results and an HTTP transport serving fixture bytes."""

from __future__ import annotations

import gzip
import io
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import arxiv
import httpx

from physforge.config import SourcesConfig
from physforge.sources.arxiv import ArxivClient, RateLimiter, split_arxiv_id

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "papers"


def make_result(
    versioned_id: str,
    title: str = "A paper",
    categories: tuple[str, ...] = ("quant-ph",),
    journal_ref: str | None = None,
) -> arxiv.Result:
    return arxiv.Result(
        entry_id=f"http://arxiv.org/abs/{versioned_id}",
        title=title,
        authors=[arxiv.Result.Author("A. Author"), arxiv.Result.Author("B. Author")],
        summary="An abstract\n about physics.",
        comment="10 pages",
        journal_ref=journal_ref,
        primary_category=categories[0],
        categories=list(categories),
        links=[arxiv.Result.Link(f"http://arxiv.org/pdf/{versioned_id}", title="pdf")],
    )


def tar_gz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def gz(data: bytes) -> bytes:
    return gzip.compress(data, mtime=0)


@dataclass
class FakeArxiv:
    """Latest versions for the Atom API plus bytes for /e-print and /pdf URLs."""

    latest: dict[str, arxiv.Result] = field(default_factory=dict)  # base id -> result
    eprints: dict[str, bytes] = field(default_factory=dict)  # versioned id -> bytes
    pdfs: dict[str, bytes] = field(default_factory=dict)
    searches: list[arxiv.Search] = field(default_factory=list)
    requests: list[str] = field(default_factory=list)

    def add(
        self, result: arxiv.Result, eprint: bytes | None = None, pdf: bytes | None = None
    ) -> None:
        vid = result.get_short_id()
        base = split_arxiv_id(vid)[0]
        self.latest[base] = result
        if eprint is not None:
            self.eprints[vid] = eprint
        if pdf is not None:
            self.pdfs[vid] = pdf

    def search_fn(self, search: arxiv.Search) -> Iterator[arxiv.Result]:
        self.searches.append(search)
        if search.id_list:
            for qid in search.id_list:
                base, version = split_arxiv_id(qid)
                if base in self.latest:
                    r = self.latest[base]
                    if version is not None and r.get_short_id() != qid:
                        r = make_result(qid, r.title, tuple(r.categories), r.journal_ref)
                    yield r
            return
        yield from self.latest.values()

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        for prefix, store in (
            ("https://arxiv.org/e-print/", self.eprints),
            ("https://arxiv.org/pdf/", self.pdfs),
        ):
            if url.startswith(prefix):
                key = url.removeprefix(prefix)
                if key in store:
                    return httpx.Response(200, content=store[key])
                return httpx.Response(404)
        return httpx.Response(404)

    def client(self, cache_dir: Path, config: SourcesConfig | None = None) -> ArxivClient:
        return ArxivClient(
            cache_dir,
            config or SourcesConfig(arxiv_delay_s=0),
            http=httpx.Client(transport=httpx.MockTransport(self.handler)),
            search_fn=self.search_fn,
            limiter=RateLimiter(0),
        )


def fixture_eprint(fixture: str) -> bytes:
    return (FIXTURES / fixture / "source.tar.gz").read_bytes()
