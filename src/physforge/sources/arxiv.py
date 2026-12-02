"""arXiv access: search, metadata, and e-print (LaTeX source) / PDF download with a disk cache.

* Search and metadata go through the ``arxiv`` package (the arXiv Atom API).
* Source and PDF downloads go through ``httpx`` (``https://arxiv.org/e-print/<id>v<n>``).
* All requests share one :class:`RateLimiter` (arXiv asks for >= 3 s between requests).
* Every download pins a version, and the cache lives in
  ``<cache_dir>/arxiv/<id>/v<n>/``: ``meta.json``, ``eprint.bin`` (the bytes as downloaded;
  their SHA-256 is the lineage key), ``source/`` (text files extracted from the e-print) and
  ``paper.pdf`` when arXiv has no source.

E-prints are untrusted: tarballs are extracted with the ``data`` filter, only text-like files
are written, and both the download and the extracted size are capped. Nothing is executed.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import io
import json
import re
import shutil
import tarfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import arxiv
import httpx
from pydantic import Field

from physforge.config import SourcesConfig
from physforge.schemas.anchor import ARXIV_ID_PATTERN
from physforge.schemas.base import Schema

USER_AGENT = "physforge/0.1 (research-physics challenge synthesis)"
EPRINT_URL = "https://arxiv.org/e-print/{id}"
ABS_URL = "https://arxiv.org/abs/{id}"
PDF_URL = "https://arxiv.org/pdf/{id}"

# Files kept from a source tarball (everything else, e.g. figures, is listed but not written).
TEXT_SUFFIXES = frozenset(
    {".tex", ".ltx", ".latex", ".bbl", ".sty", ".cls", ".bst", ".bib", ".txt", ".def", ".cfg"}
)
README_NAMES = frozenset({"00README.XXX", "00README.json", "00README"})

_VERSIONED = re.compile(r"^(?P<base>.+?)(?:v(?P<v>[0-9]+))?$")
_BASE = re.compile(ARXIV_ID_PATTERN)


class ArxivError(RuntimeError):
    """Download, parse or lookup failure for an arXiv paper."""


class SourceUnavailable(RuntimeError):
    """A paper source (arXiv, OpenAlex) is unreachable or refusing us right now: an
    infrastructure problem, never a property of one paper."""


class ArxivUnavailable(ArxivError, SourceUnavailable):
    """arXiv itself is unreachable or refusing us (403/429/5xx, network down), as opposed to a
    problem with one paper. Retried with backoff; callers treat it as an infrastructure error."""


# Statuses that say "arXiv is refusing or failing right now", not "this paper has a problem".
UNAVAILABLE_STATUSES = frozenset({403, 429, 500, 502, 503, 504})


def split_arxiv_id(arxiv_id: str) -> tuple[str, int | None]:
    """``"2509.26574v3"`` -> ``("2509.26574", 3)``; accepts ``arXiv:`` prefixes and abs URLs."""
    s = arxiv_id.strip()
    s = re.sub(r"^(?:https?://(?:export\.)?arxiv\.org/(?:abs|pdf|e-print|src)/)", "", s)
    s = re.sub(r"^arxiv:", "", s, flags=re.IGNORECASE)
    s = s.removesuffix(".pdf")
    m = _VERSIONED.match(s)
    if not m or not _BASE.match(m.group("base")):
        raise ValueError(f"not an arXiv id: {arxiv_id!r}")
    v = m.group("v")
    return m.group("base"), int(v) if v else None


def base_id(arxiv_id: str) -> str:
    return split_arxiv_id(arxiv_id)[0]


def versioned_id(base: str, version: int) -> str:
    return f"{base}v{version}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class RateLimiter:
    """Minimum interval between calls, shared across threads."""

    def __init__(
        self,
        min_interval_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_s = min_interval_s
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            if self._last is not None:
                delay = self._last + self.min_interval_s - now
                if delay > 0:
                    self._sleep(delay)
                    now = self._clock()
            self._last = now


class PaperMeta(Schema):
    """Metadata of one arXiv paper version (from the Atom API)."""

    arxiv_id: str = Field(pattern=ARXIV_ID_PATTERN)  # base id, no version
    version: int = Field(ge=1)
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    primary_category: str = ""
    categories: list[str] = Field(default_factory=list)
    comment: str | None = None
    journal_ref: str | None = None
    doi: str | None = None
    published: datetime | None = None
    updated: datetime | None = None

    @property
    def versioned_id(self) -> str:
        return versioned_id(self.arxiv_id, self.version)

    @property
    def abs_url(self) -> str:
        return f"https://arxiv.org/abs/{self.versioned_id}"

    @classmethod
    def from_result(cls, r: arxiv.Result) -> PaperMeta:
        base, version = split_arxiv_id(r.get_short_id())
        return cls(
            arxiv_id=base,
            version=version or 1,
            title=" ".join(r.title.split()),
            authors=[a.name for a in r.authors],
            abstract=" ".join(r.summary.split()),
            primary_category=r.primary_category,
            categories=list(r.categories),
            comment=r.comment or None,
            journal_ref=r.journal_ref or None,
            doi=r.doi or None,
            published=r.published,
            updated=r.updated,
        )


SourceKind = Literal["tar", "tex", "pdf"]


class FetchedSource(Schema):
    """A downloaded e-print, cached on disk."""

    meta: PaperMeta
    kind: SourceKind
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_url: str
    size_bytes: int = Field(ge=0)
    cache_dir: Path
    files: list[str] = Field(default_factory=list)  # extracted text files (relative paths)
    skipped_files: list[str] = Field(default_factory=list)  # non-text members, not written

    @property
    def source_dir(self) -> Path:
        return self.cache_dir / "source"

    @property
    def pdf_path(self) -> Path:
        return self.cache_dir / "paper.pdf"

    @property
    def has_latex(self) -> bool:
        return self.kind in ("tar", "tex") and any(
            f.endswith((".tex", ".ltx", ".latex")) for f in self.files
        )


def build_query(
    categories: Iterable[str] = (), keywords: Iterable[str] = (), raw: str | None = None
) -> str:
    """Atom API query: categories OR'ed, keywords AND'ed (phrases quoted), plus raw terms."""
    parts: list[str] = []
    cats = [c.strip() for c in categories if c.strip()]
    if cats:
        parts.append("(" + " OR ".join(f"cat:{c}" for c in cats) + ")")
    for kw in keywords:
        kw = kw.strip().replace('"', "")
        if kw:
            parts.append(f'all:"{kw}"' if " " in kw else f"all:{kw}")
    if raw and raw.strip():
        parts.append(f"({raw.strip()})")
    if not parts:
        raise ValueError("empty arXiv query: give categories, keywords or a raw query")
    return " AND ".join(parts)


@dataclass
class _Payload:
    kind: SourceKind
    files: dict[str, bytes] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


def _safe_relpath(name: str) -> str | None:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or not name.strip():
        return None
    return p.as_posix().removeprefix("./")


def unpack_eprint(
    data: bytes, max_extracted_bytes: int, fallback_name: str = "main.tex"
) -> _Payload:
    """Classify e-print bytes and pull out the text files (no disk writes, no execution)."""
    if data[:5] == b"%PDF-":
        return _Payload(kind="pdf")
    raw = data
    if data[:2] == b"\x1f\x8b":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
                raw = gz.read(max_extracted_bytes + 1)
        except (OSError, EOFError) as e:
            raise ArxivError(f"corrupt gzip e-print: {e}") from e
        if len(raw) > max_extracted_bytes:
            raise ArxivError(f"e-print expands beyond {max_extracted_bytes} bytes")
    if raw[:5] == b"%PDF-":
        return _Payload(kind="pdf")
    try:
        tf = tarfile.open(fileobj=io.BytesIO(raw), mode="r:*")  # noqa: SIM115 (closed below)
    except tarfile.TarError:
        return _Payload(kind="tex", files={fallback_name: raw})
    payload = _Payload(kind="tar")
    total = 0
    with tf:
        for member in tf:
            try:
                member = tarfile.data_filter(member, "/nonexistent")
            except tarfile.FilterError:
                payload.skipped.append(member.name)
                continue
            if not member.isfile():
                continue
            rel = _safe_relpath(member.name)
            if rel is None:
                payload.skipped.append(member.name)
                continue
            if Path(rel).suffix.lower() not in TEXT_SUFFIXES and Path(rel).name not in README_NAMES:
                payload.skipped.append(rel)
                continue
            total += member.size
            if total > max_extracted_bytes:
                raise ArxivError(f"e-print text files exceed {max_extracted_bytes} bytes")
            f = tf.extractfile(member)
            if f is not None:
                payload.files[rel] = f.read()
    return payload


_META = re.compile(r'<meta\s+name="(citation_[a-z_]+)"\s+content="([^"]*)"', re.IGNORECASE)
_CELL = r'<td class="tablecell {cls}[^"]*">(.*?)</td>'
_TAGS = re.compile(r"<[^>]+>")
_CATEGORY = re.compile(r"\(([a-z\-]+(?:\.[A-Za-z\-]+)?)\)")
_VERSION_LINK = re.compile(r"arxiv\.org/abs/[^\"<>]+?v([0-9]+)\"")
_HISTORY_VERSION = re.compile(
    r"\[v([0-9]+)\]\s*(?:</a>)?\s*</strong>\s*"
    r"([A-Z][a-z]{2}, \d{1,2} [A-Z][a-z]{2} \d{4} [0-9:]{8}) UTC"
)


def _cell(page: str, cls: str) -> str | None:
    m = re.search(_CELL.format(cls=re.escape(cls)), page, re.DOTALL)
    if m is None:
        return None
    text = " ".join(html.unescape(_TAGS.sub(" ", m.group(1))).split())
    return text or None


def _author(name: str) -> str:
    """``"Pinske, Julien"`` -> ``"Julien Pinske"``."""
    last, sep, first = name.partition(",")
    return f"{first.strip()} {last.strip()}" if sep and first.strip() else name.strip()


def parse_abs_page(page: str, requested_id: str) -> PaperMeta:
    """Metadata from an ``arxiv.org/abs/<id>`` page (fallback when the Atom API refuses us).

    Uses the ``citation_*`` meta tags plus the Subjects / Comments / Journal-ref cells and the
    submission history; the primary category is the ``primary-subject`` span.
    """
    base, _ = split_arxiv_id(requested_id)
    tags: dict[str, list[str]] = {}
    for name, content in _META.findall(page):
        tags.setdefault(name.lower(), []).append(html.unescape(content).strip())
    if tags.get("citation_arxiv_id", [None])[0] != base:
        raise ArxivError(f"{requested_id}: the abs page is not for this paper")
    primary_m = re.search(r'<span class="primary-subject">(.*?)</span>', page, re.DOTALL)
    primary = _CATEGORY.search(primary_m.group(1)) if primary_m else None
    subjects = _cell(page, "subjects") or ""
    categories = _CATEGORY.findall(subjects)
    history = _HISTORY_VERSION.findall(page)
    this_version = re.search(_CELL.format(cls="arxividv"), page, re.DOTALL)
    shown = _VERSION_LINK.search(this_version.group(1)) if this_version else None
    if shown is None and not history:
        raise ArxivError(f"{requested_id}: no version information on the abs page")
    version = int(shown.group(1)) if shown else max(int(v) for v, _ in history)
    dates = {
        int(v): datetime.strptime(d, "%a, %d %b %Y %H:%M:%S").replace(tzinfo=UTC)
        for v, d in history
    }
    doi_cell = re.search(_CELL.format(cls="doi"), page, re.DOTALL)
    doi_m = re.search(r'data-doi="([^"]+)"', doi_cell.group(1)) if doi_cell else None
    return PaperMeta(
        arxiv_id=base,
        version=version,
        title=" ".join(tags.get("citation_title", [""])[0].split()),
        authors=[_author(a) for a in tags.get("citation_author", [])],
        abstract=" ".join(tags.get("citation_abstract", [""])[0].split()),
        primary_category=primary.group(1) if primary else (categories[0] if categories else ""),
        categories=categories,
        comment=_cell(page, "comments"),
        journal_ref=_cell(page, "jref"),
        doi=doi_m.group(1) if doi_m else None,
        published=dates.get(1),
        updated=dates.get(version),
    )


class ArxivClient:
    """Search, metadata, and cached downloads. One instance per process is enough."""

    def __init__(
        self,
        cache_dir: Path,
        config: SourcesConfig | None = None,
        *,
        http: httpx.Client | None = None,
        search_fn: Callable[[arxiv.Search], Iterator[arxiv.Result]] | None = None,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or SourcesConfig()
        self.root = Path(cache_dir) / "arxiv"
        self.limiter = limiter or RateLimiter(self.config.arxiv_delay_s)
        self._http = http or httpx.Client(
            timeout=self.config.http_timeout_s,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )
        self._search_fn = search_fn
        self._api: arxiv.Client | None = None
        self._sleep = sleep
        self._api_down = False  # the Atom API refused us once: use abs pages for metadata

    def _with_backoff[T](self, fn: Callable[[], T]) -> T:
        """Run ``fn``; on :class:`ArxivUnavailable` wait and retry per ``unavailable_backoff_s``."""
        delays = list(self.config.unavailable_backoff_s)
        while True:
            try:
                return fn()
            except ArxivUnavailable:
                if not delays:
                    raise
                self._sleep(delays.pop(0))

    # --- metadata / search ---------------------------------------------------------------

    def _results(self, search: arxiv.Search) -> Iterator[arxiv.Result]:
        if self._search_fn is not None:
            source: Callable[[arxiv.Search], Iterator[arxiv.Result]] = self._search_fn
        else:
            if self._api is None:
                # Our limiter spaces the first request; the package spaces its own page fetches.
                self._api = arxiv.Client(
                    page_size=50, delay_seconds=self.config.arxiv_delay_s, num_retries=1
                )
            source = self._api.results
        self.limiter.wait()
        try:
            yield from source(search)
        except arxiv.HTTPError as e:
            cls = ArxivUnavailable if e.status in UNAVAILABLE_STATUSES else ArxivError
            raise cls(f"arXiv API request failed: {e}") from e
        except OSError as e:  # requests' connection errors subclass OSError
            raise ArxivUnavailable(f"arXiv API unreachable: {e}") from e
        except arxiv.ArxivError as e:
            raise ArxivError(f"arXiv API request failed: {e}") from e

    def search(
        self,
        categories: Iterable[str] = (),
        keywords: Iterable[str] = (),
        *,
        raw_query: str | None = None,
        max_results: int = 20,
        sort_by: Literal["relevance", "submitted", "updated"] = "relevance",
    ) -> list[PaperMeta]:
        crit = {
            "relevance": arxiv.SortCriterion.Relevance,
            "submitted": arxiv.SortCriterion.SubmittedDate,
            "updated": arxiv.SortCriterion.LastUpdatedDate,
        }[sort_by]
        search = arxiv.Search(
            query=build_query(categories, keywords, raw_query),
            max_results=max_results,
            sort_by=crit,
        )
        return self._with_backoff(lambda: [PaperMeta.from_result(r) for r in self._results(search)])

    def fetch_meta(self, arxiv_id: str) -> PaperMeta:
        """Metadata for a versioned id, or the latest version for a bare id."""
        base, version = split_arxiv_id(arxiv_id)
        if version is not None:
            cached = self._meta_path(base, version)
            if cached.is_file():
                return PaperMeta.model_validate_json(cached.read_text(encoding="utf-8"))
        query_id = versioned_id(base, version) if version else base
        if self.config.abs_page_fallback:
            if not self._api_down:
                try:  # one try, no backoff: the abs page is a full substitute
                    return self._meta_from_api(base, query_id)
                except ArxivUnavailable:
                    self._api_down = True
            return self._with_backoff(lambda: self._meta_from_abs(query_id))
        return self._with_backoff(lambda: self._meta_from_api(base, query_id))

    def _meta_from_abs(self, query_id: str) -> PaperMeta:
        page = self._get_once(ABS_URL.format(id=query_id)).decode("utf-8", errors="replace")
        return parse_abs_page(page, query_id)

    def _meta_from_api(self, base: str, query_id: str) -> PaperMeta:
        results = list(self._results(arxiv.Search(id_list=[query_id], max_results=1)))
        if not results:
            raise ArxivError(f"arXiv has no paper {query_id}")
        meta = PaperMeta.from_result(results[0])
        if meta.arxiv_id != base:
            raise ArxivError(f"asked for {query_id}, arXiv returned {meta.versioned_id}")
        return meta

    # --- downloads -----------------------------------------------------------------------

    def _dir(self, base: str, version: int) -> Path:
        return self.root / base.replace("/", "_") / f"v{version}"

    def _meta_path(self, base: str, version: int) -> Path:
        return self._dir(base, version) / "meta.json"

    def _get(self, url: str) -> bytes:
        return self._with_backoff(lambda: self._get_once(url))

    def _get_once(self, url: str) -> bytes:
        cap = int(self.config.max_download_mb * 1024 * 1024)
        self.limiter.wait()
        try:
            with self._http.stream("GET", url) as resp:
                if resp.status_code == 404:
                    raise ArxivError(f"{url}: not found (404)")
                if resp.status_code in UNAVAILABLE_STATUSES:
                    raise ArxivUnavailable(f"{url}: arXiv answered HTTP {resp.status_code}")
                resp.raise_for_status()
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > cap:
                        raise ArxivError(f"{url}: download exceeds {cap} bytes")
                return bytes(buf)
        except httpx.TransportError as e:
            raise ArxivUnavailable(f"{url}: arXiv unreachable: {e}") from e
        except httpx.HTTPError as e:
            raise ArxivError(f"{url}: download failed: {e}") from e

    def fetch_source(self, arxiv_id: str, *, refresh: bool = False) -> FetchedSource:
        """Download (or load from cache) the e-print of a paper version.

        A bare id resolves to the latest version first, so the cache is always version-pinned.
        If arXiv serves a PDF instead of source, the PDF is stored as ``paper.pdf``.
        """
        meta = self.fetch_meta(arxiv_id)
        d = self._dir(meta.arxiv_id, meta.version)
        record = d / "fetched.json"
        if record.is_file() and not refresh:
            return FetchedSource.model_validate_json(record.read_text(encoding="utf-8"))

        url = EPRINT_URL.format(id=meta.versioned_id)
        data = self._get(url)
        cap = int(self.config.max_extracted_mb * 1024 * 1024)
        fallback = f"{meta.arxiv_id.replace('/', '_')}.tex"
        payload = unpack_eprint(data, cap, fallback_name=fallback)

        if d.exists():
            shutil.rmtree(d)
        (d / "source").mkdir(parents=True)
        (d / "eprint.bin").write_bytes(data)
        if payload.kind == "pdf":
            (d / "paper.pdf").write_bytes(data)
        for rel, content in payload.files.items():
            dest = d / "source" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        fetched = FetchedSource(
            meta=meta,
            kind=payload.kind,
            sha256=sha256_bytes(data),
            source_url=url,
            size_bytes=len(data),
            cache_dir=d,
            files=sorted(payload.files),
            skipped_files=sorted(payload.skipped),
        )
        self._meta_path(meta.arxiv_id, meta.version).write_text(
            meta.model_dump_json(indent=2), encoding="utf-8"
        )
        record.write_text(fetched.model_dump_json(indent=2), encoding="utf-8")
        return fetched

    def fetch_pdf(self, fetched: FetchedSource) -> Path:
        """Download the PDF of the same version (cached next to the source)."""
        if not fetched.pdf_path.is_file():
            data = self._get(PDF_URL.format(id=fetched.meta.versioned_id))
            if data[:5] != b"%PDF-":
                raise ArxivError(f"{fetched.meta.versioned_id}: PDF endpoint did not return a PDF")
            fetched.pdf_path.write_bytes(data)
        return fetched.pdf_path

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> ArxivClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def load_readme_toplevel(source_dir: Path) -> str | None:
    """The top-level file named by arXiv's ``00README.json`` / ``00README.XXX``, if any."""
    j = source_dir / "00README.json"
    if j.is_file():
        try:
            data = json.loads(j.read_text(encoding="utf-8"))
            for s in data.get("sources", []):
                if s.get("usage") == "toplevel" and s.get("filename"):
                    return str(s["filename"])
        except (ValueError, AttributeError):
            pass
    x = source_dir / "00README.XXX"
    if x.is_file():
        for line in x.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "toplevelfile":
                return parts[0]
    return None
