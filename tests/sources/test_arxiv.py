"""arXiv client: id handling, query building, rate limiting, safe e-print unpacking, caching."""

from __future__ import annotations

import gzip
import io
import tarfile
from pathlib import Path

import pytest

from physforge.config import SourcesConfig
from physforge.sources.arxiv import (
    ArxivError,
    ArxivUnavailable,
    RateLimiter,
    base_id,
    build_query,
    load_readme_toplevel,
    sha256_bytes,
    split_arxiv_id,
    unpack_eprint,
)
from tests.sources.fakes import FakeArxiv, fixture_eprint, gz, make_result, tar_gz

PDF_BYTES = b"%PDF-1.4\n% fake pdf\n"
TEX = b"\\documentclass{article}\\begin{document}\\begin{equation}x\\end{equation}\\end{document}"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2412.08724", ("2412.08724", None)),
        ("2412.08724v2", ("2412.08724", 2)),
        ("arXiv:2412.08724v12", ("2412.08724", 12)),
        ("https://arxiv.org/abs/2412.08724v2", ("2412.08724", 2)),
        ("https://arxiv.org/pdf/2412.08724v2.pdf", ("2412.08724", 2)),
        ("quant-ph/9709029", ("quant-ph/9709029", None)),
        ("quant-ph/9709029v2", ("quant-ph/9709029", 2)),
        ("cond-mat/0407514v1", ("cond-mat/0407514", 1)),
        ("math.PR/0601001", ("math.PR/0601001", None)),
        ("1003.1248", ("1003.1248", None)),
    ],
)
def test_split_arxiv_id(raw: str, expected: tuple[str, int | None]) -> None:
    assert split_arxiv_id(raw) == expected


@pytest.mark.parametrize("bad", ["", "hello", "12.34", "../etc/passwd", "2412.08724v", "2412.087"])
def test_split_arxiv_id_rejects_garbage(bad: str) -> None:
    with pytest.raises(ValueError):
        split_arxiv_id(bad)


def test_base_id_ignores_version() -> None:
    assert base_id("2412.08724v1") == base_id("2412.08724v3") == "2412.08724"


def test_build_query() -> None:
    q = build_query(["quant-ph", "cond-mat.stat-mech"], ["transfer matrix", "Ising"])
    assert q == '(cat:quant-ph OR cat:cond-mat.stat-mech) AND all:"transfer matrix" AND all:Ising'
    assert build_query(raw="ti:entanglement") == "(ti:entanglement)"
    assert build_query(keywords=['say "hi"']) == 'all:"say hi"'
    with pytest.raises(ValueError):
        build_query()


def test_rate_limiter_spaces_calls() -> None:
    now = [100.0]
    sleeps: list[float] = []

    def sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    lim = RateLimiter(3.0, clock=lambda: now[0], sleep=sleep)
    lim.wait()  # first call: no wait
    now[0] += 1.0
    lim.wait()  # 1 s later: wait 2 s
    now[0] += 5.0
    lim.wait()  # 5 s later: no wait
    assert sleeps == [pytest.approx(2.0)]


# --- unpacking ---------------------------------------------------------------------------


def test_unpack_tarball_keeps_text_files_only() -> None:
    data = tar_gz(
        {
            "main.tex": TEX,
            "sec/intro.tex": b"intro",
            "fig1.png": b"\x89PNG",
            "00README.json": b"{}",
            "refs.bbl": b"bbl",
        }
    )
    p = unpack_eprint(data, 10**6)
    assert p.kind == "tar"
    assert sorted(p.files) == ["00README.json", "main.tex", "refs.bbl", "sec/intro.tex"]
    assert p.skipped == ["fig1.png"]


def test_unpack_rejects_traversal_and_links() -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in ("../evil.tex", "/abs.tex"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))
        link = tarfile.TarInfo("link.tex")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tf.addfile(link)
        ok = tarfile.TarInfo("ok.tex")
        ok.size = 2
        tf.addfile(ok, io.BytesIO(b"ok"))
    p = unpack_eprint(buf.getvalue(), 10**6)
    # the "data" filter makes absolute names relative (stays inside the cache dir)
    assert sorted(p.files) == ["abs.tex", "ok.tex"]
    assert set(p.skipped) >= {"../evil.tex", "link.tex"}


def test_unpack_single_gzipped_tex_and_pdf() -> None:
    p = unpack_eprint(gz(TEX), 10**6, fallback_name="quant-ph_9709029.tex")
    assert p.kind == "tex" and p.files == {"quant-ph_9709029.tex": TEX}
    assert unpack_eprint(PDF_BYTES, 10**6).kind == "pdf"
    assert unpack_eprint(gz(PDF_BYTES), 10**6).kind == "pdf"


def test_unpack_size_caps() -> None:
    big = b"x" * 5000
    plain_tar = gzip.decompress(tar_gz({"a.tex": big, "b.tex": big}))
    with pytest.raises(ArxivError, match="exceed"):
        unpack_eprint(plain_tar, 8000)
    with pytest.raises(ArxivError, match="expands beyond"):
        unpack_eprint(gz(big * 10), 8000)  # gzip bomb guard


def test_readme_toplevel(tmp_path: Path) -> None:
    (tmp_path / "00README.json").write_text(
        '{"sources": [{"filename": "a.tex", "usage": "include"},'
        ' {"filename": "main.tex", "usage": "toplevel"}]}'
    )
    assert load_readme_toplevel(tmp_path) == "main.tex"
    other = tmp_path / "x"
    other.mkdir()
    (other / "00README.XXX").write_text("fig.eps ignore\npaper.tex toplevelfile\n")
    assert load_readme_toplevel(other) == "paper.tex"
    assert load_readme_toplevel(tmp_path / "missing") is None


# --- client --------------------------------------------------------------------------------


def test_fetch_source_pins_latest_version_and_caches(tmp_path: Path) -> None:
    fake = FakeArxiv()
    eprint = fixture_eprint("2604.16992v1")
    fake.add(make_result("2604.16992v1", "Ising BK", ("cond-mat.stat-mech",)), eprint=eprint)
    with fake.client(tmp_path) as client:
        f = client.fetch_source("2604.16992")
        assert f.meta.versioned_id == "2604.16992v1"
        assert f.kind == "tar" and f.has_latex
        assert f.sha256 == sha256_bytes(eprint)
        assert f.source_url == "https://arxiv.org/e-print/2604.16992v1"
        assert (f.source_dir / "manuscript.tex").is_file()
        assert f.cache_dir == tmp_path / "arxiv" / "2604.16992" / "v1"
        n_requests = len(fake.requests)
        again = client.fetch_source("2604.16992v1")  # versioned: meta + source from cache
        assert again == f
        assert len(fake.requests) == n_requests
        assert len(fake.searches) == 1


def test_old_style_id_cache_dir(tmp_path: Path) -> None:
    fake = FakeArxiv()
    fake.add(make_result("quant-ph/9709029v2"), eprint=gz(TEX))
    with fake.client(tmp_path) as client:
        f = client.fetch_source("quant-ph/9709029")
    assert f.kind == "tex"
    assert f.cache_dir == tmp_path / "arxiv" / "quant-ph_9709029" / "v2"
    assert f.files == ["quant-ph_9709029.tex"]


def test_pdf_only_eprint(tmp_path: Path) -> None:
    fake = FakeArxiv()
    fake.add(make_result("2511.00451v2"), eprint=PDF_BYTES)
    with fake.client(tmp_path) as client:
        f = client.fetch_source("2511.00451v2")
        assert f.kind == "pdf" and not f.has_latex
        assert f.pdf_path.read_bytes() == PDF_BYTES
        assert client.fetch_pdf(f) == f.pdf_path  # already there: no request
        assert not any("/pdf/" in u for u in fake.requests)


def test_fetch_pdf_downloads_same_version(tmp_path: Path) -> None:
    fake = FakeArxiv()
    fake.add(make_result("2604.16992v1"), eprint=fixture_eprint("2604.16992v1"), pdf=PDF_BYTES)
    with fake.client(tmp_path) as client:
        f = client.fetch_source("2604.16992")
        assert client.fetch_pdf(f).read_bytes() == PDF_BYTES
    assert fake.requests[-1] == "https://arxiv.org/pdf/2604.16992v1"


def test_errors(tmp_path: Path) -> None:
    fake = FakeArxiv()
    fake.add(make_result("1409.2127v3"))  # withdrawn: metadata but no e-print
    fake.add(make_result("2604.16992v1"), eprint=b"x" * 3000)
    cfg = SourcesConfig(arxiv_delay_s=0, max_download_mb=0.001)
    with fake.client(tmp_path, cfg) as client:
        with pytest.raises(ArxivError, match="404"):
            client.fetch_source("1409.2127")
        with pytest.raises(ArxivError, match="no paper"):
            client.fetch_meta("9999.99999")
        with pytest.raises(ArxivError, match="exceeds"):
            client.fetch_source("2604.16992")


def test_search_maps_metadata(tmp_path: Path) -> None:
    fake = FakeArxiv()
    fake.add(make_result("2412.08724v2", "Sep  Lindblad", journal_ref="PRA 113, L010403"))
    with fake.client(tmp_path) as client:
        hits = client.search(["quant-ph"], ["Lindblad"], max_results=5)
    assert len(hits) == 1
    m = hits[0]
    assert (m.arxiv_id, m.version, m.title) == ("2412.08724", 2, "Sep Lindblad")
    assert m.authors == ["A. Author", "B. Author"]
    assert m.abstract == "An abstract about physics."
    assert m.journal_ref == "PRA 113, L010403"
    assert m.abs_url == "https://arxiv.org/abs/2412.08724v2"
    assert fake.searches[0].query == "(cat:quant-ph) AND all:Lindblad"


# --- arXiv outages (403/429/5xx): retried with backoff, then ArxivUnavailable -------------------


def _paper(fa: FakeArxiv) -> None:
    fa.add(make_result("2412.08724v2"), eprint=gz(TEX))


def test_download_outage_is_retried_then_recovers(tmp_path: Path) -> None:
    fa = FakeArxiv()
    _paper(fa)
    fa.fail_downloads = 2
    with fa.client(tmp_path) as client:
        fetched = client.fetch_source("2412.08724v2")
    assert fetched.has_latex
    assert fa.sleeps == [30.0, 120.0]  # SourcesConfig.unavailable_backoff_s


def test_download_outage_exhausts_backoff(tmp_path: Path) -> None:
    fa = FakeArxiv()
    _paper(fa)
    fa.fail_downloads = 3
    with fa.client(tmp_path) as client, pytest.raises(ArxivUnavailable, match="HTTP 403"):
        client.fetch_source("2412.08724v2")
    assert fa.sleeps == [30.0, 120.0]


def test_search_outage_is_unavailable_but_bad_request_is_not(tmp_path: Path) -> None:
    fa = FakeArxiv()
    _paper(fa)
    fa.fail_searches = 3
    with fa.client(tmp_path) as client, pytest.raises(ArxivUnavailable):
        client.search(["quant-ph"])
    fa.fail_searches, fa.fail_status = 1, 503
    with fa.client(tmp_path) as client:
        assert len(client.search(["quant-ph"])) == 1  # recovered after one wait
    fa.fail_searches, fa.fail_status = 1, 400
    fa.sleeps.clear()
    with fa.client(tmp_path) as client, pytest.raises(ArxivError) as ei:
        client.search(["quant-ph"])
    assert not isinstance(ei.value, ArxivUnavailable) and fa.sleeps == []


def test_missing_paper_is_not_an_outage(tmp_path: Path) -> None:
    fa = FakeArxiv()
    fa.add(make_result("2412.08724v2"))  # metadata, no e-print -> 404
    with fa.client(tmp_path) as client, pytest.raises(ArxivError) as ei:
        client.fetch_source("2412.08724v2")
    assert not isinstance(ei.value, ArxivUnavailable) and fa.sleeps == []
