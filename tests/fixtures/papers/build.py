"""Rebuild the real-paper fixtures (needs network; run by hand, not by pytest).

    uv run python -m tests.fixtures.papers.build

For every paper in PAPERS: download the e-print (version-pinned), keep only the files the parser
needs (.tex/.sty/.cls/00README.json) in ``source.tar.gz``, save ``meta.json``, and write
``expected.yaml`` from the current parse. ``expected.yaml`` is a regression snapshot: it was
checked against the PDFs when the fixtures were built (see ``spot_checks`` and the
``pdf_crosscheck`` field; plan.md Phase 6 notes), so a change in it must be re-verified by hand.

Fixture-only extras: the PDF of quant-ph/9709029 (small, single column) for the pdftotext path,
and pdftotext output of the PDF-only paper 2511.00451v2 for the PDF-fallback parser.
"""

from __future__ import annotations

import gzip
import io
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import yaml

from physforge.sources.arxiv import ArxivClient, load_readme_toplevel
from physforge.sources.latex import parse_latex_source
from physforge.sources.paper import crosscheck_numbers
from physforge.sources.pdf import parse_pdf, pdftotext

HERE = Path(__file__).parent
KEEP_SUFFIXES = (".tex", ".sty", ".cls")
PAPERS: dict[str, str] = {
    # quant-ph
    "2412.08724v2": "quant-ph",  # revtex4-2 PRA letter, equation + align
    "1003.1248v1": "quant-ph",  # revtex4, \be/\bea shortcut macros, 32 aligns, \nonumber rows
    "quant-ph/9709029v2": "quant-ph",  # LaTeX 2.09 \documentstyle, old-style id, single file
    # stat-mech
    "2604.16992v1": "stat-mech",  # revtex4-1, subsections "III B 1", subequations
    "2310.11350v2": "stat-mech",  # SciPost class, subequations, subnumcases, appendix env
    "2602.23209v1": "stat-mech",  # amsart-like, \numberwithin off, \bea in local .sty, \input
}
PDF_PAPER = "quant-ph/9709029v2"
PDF_ONLY = "2511.00451v2"


def fixture_dir(arxiv_id: str) -> Path:
    return HERE / arxiv_id.replace("/", "_")


def _tarball(source_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(source_dir.rglob("*")):
            if p.is_file() and (p.suffix in KEEP_SUFFIXES or p.name == "00README.json"):
                info = tf.gettarinfo(str(p), arcname=p.relative_to(source_dir).as_posix())
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with p.open("rb") as f:
                    tf.addfile(info, f)
    return buf.getvalue()


def expected_for(parsed: Any, crosscheck: Any) -> dict[str, Any]:
    nums = [e.number for e in parsed.numbered_equations]
    labeled = [e for e in parsed.index.equations if e.label and e.number]
    picks = (
        [labeled[i] for i in sorted({0, len(labeled) // 2, len(labeled) - 1})] if labeled else []
    )
    return {
        "main_file": parsed.main_file,
        "n_sections": len(parsed.index.sections),
        "n_numbered_equations": len(nums),
        "first_numbers": nums[:5],
        "last_numbers": nums[-5:],
        "sections": [[s.number, s.title] for s in parsed.index.sections if s.number][:8],
        "labels": {e.label: e.number for e in picks},
        "pdf_crosscheck": {
            "agrees": crosscheck.agrees,
            "latex_only": crosscheck.latex_only,
            "pdf_only": crosscheck.pdf_only,
        },
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp, ArxivClient(Path(tmp)) as client:
        for arxiv_id, subfield in PAPERS.items():
            fetched = client.fetch_source(arxiv_id)
            d = fixture_dir(arxiv_id)
            d.mkdir(parents=True, exist_ok=True)
            (d / "source.tar.gz").write_bytes(_tarball(fetched.source_dir))
            (d / "meta.json").write_text(fetched.meta.model_dump_json(indent=2) + "\n")
            parsed = parse_latex_source(
                fetched.source_dir, load_readme_toplevel(fetched.source_dir)
            )
            pdf = client.fetch_pdf(fetched)
            check = crosscheck_numbers(parsed, parse_pdf(pdf))
            exp = {"arxiv_id": arxiv_id, "subfield": subfield, "eprint_sha256": fetched.sha256}
            exp |= expected_for(parsed, check)
            old = d / "expected.yaml"
            if old.is_file():  # keep the hand-written spot checks
                prev = yaml.safe_load(old.read_text()) or {}
                if "spot_checks" in prev:
                    exp["spot_checks"] = prev["spot_checks"]
            old.write_text(yaml.safe_dump(exp, sort_keys=False, allow_unicode=True))
            if arxiv_id == PDF_PAPER:
                shutil.copy(pdf, d / "paper.pdf")
            print(arxiv_id, exp["n_numbered_equations"], "eqs; pdf agrees:", check.agrees)

        fetched = client.fetch_source(PDF_ONLY)
        pdf = client.fetch_pdf(fetched)
        d = fixture_dir(PDF_ONLY)
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(fetched.meta.model_dump_json(indent=2) + "\n")
        for name, layout in (("pdftotext.txt.gz", False), ("pdftotext_layout.txt.gz", True)):
            (d / name).write_bytes(gzip.compress(pdftotext(pdf, layout=layout).encode(), mtime=0))
        print(PDF_ONLY, "pdf text saved")


if __name__ == "__main__":
    main()
