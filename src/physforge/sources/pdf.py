"""PDF fallback for papers without LaTeX source (``pdftotext`` from poppler).

Best effort, and marked as such (``source_type="pdf"`` plus a warning):

* ``text`` is pdftotext's reading-order output;
* equation numbers are ``(N)`` tokens that sit at a column gap or line end in the layout
  output, filtered to a plausible sequence (1, 2, 3, ... with optional ``a``/``b`` suffixes,
  ``A1``/``A.1`` appendix forms, ``S1`` supplemental forms); their ``latex`` is the extracted
  text of that line segment, not real LaTeX, and ``section_id`` is unknown;
* sections are heading lines (``II. MODEL``, ``A. Setup``, ``2.1 Setup``) accepted only when
  their number continues the numbering sequence at that level.

The PDF is untrusted input to a native parser, so pdftotext runs in a subprocess with a timeout.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from physforge.schemas.anchor import Equation, PaperIndex, ParsedPaper, Section
from physforge.sources.latex import to_alph, to_roman

PDF_WARNING = (
    "PDF fallback: equation numbers and sections are best effort; equation text is extracted "
    "from the PDF, not LaTeX"
)

# "(12)", "(12b)", "(A3)", "(A.3)", "(3.4)", "(S2)" followed by >= 2 spaces or end of line.
_EQ_TOKEN = re.compile(
    r"(?<=\s)\((?P<num>(?:[A-Z]\.?)?\d{1,3}(?:\.\d{1,3})?[a-z]?)\)(?=\s{2,}|\s*$)"
)
_ROMAN_HEAD = re.compile(r"^(?P<num>[IVX]{1,6})\.\s+(?P<title>[A-Z][^a-z]{2,90})$")
_LETTER_HEAD = re.compile(r"^(?P<num>[A-Z])\.\s+(?P<title>[A-Z].{2,90})$")
_ARABIC_HEAD = re.compile(r"^(?P<num>\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+(?P<title>[A-Z][^.]{2,90})$")
_SPLIT_NUM = re.compile(r"^(?P<prefix>(?:[A-Z]\.?)?)(?P<n>\d+(?:\.\d+)?)(?P<suffix>[a-z]?)$")


class PdfError(RuntimeError):
    """pdftotext is missing or failed."""


def pdftotext(path: Path, *, layout: bool, timeout_s: float = 120.0) -> str:
    exe = shutil.which("pdftotext")
    if exe is None:
        raise PdfError("pdftotext not found; install poppler (brew install poppler)")
    cmd = [exe, "-enc", "UTF-8", *(["-layout"] if layout else []), str(path), "-"]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as e:
        raise PdfError(f"pdftotext timed out after {timeout_s}s on {path}") from e
    if res.returncode != 0:
        raise PdfError(f"pdftotext failed on {path}: {res.stderr.decode(errors='replace')[:500]}")
    return res.stdout.decode("utf-8", errors="replace")


def _plausible(numbers: list[str]) -> set[str]:
    """Keep numbers that continue a 1, 2, 3, ... run within their prefix series."""
    series: dict[str, set[float]] = {}
    parsed: list[tuple[str, str, float]] = []
    for num in numbers:
        m = _SPLIT_NUM.match(num)
        if m is None:
            continue
        prefix = m.group("prefix")
        n = m.group("n")
        if "." in n:  # 3.4 -> series "3." with counter 4
            major, minor = n.split(".")
            prefix, value = f"{prefix}{major}.", float(minor)
        else:
            value = float(n)
        parsed.append((num, prefix, value))
        series.setdefault(prefix, set()).add(value)
    ok_values: dict[str, set[float]] = {}
    for prefix, values in series.items():
        run: set[float] = set()
        k = 1.0
        while k in values:
            run.add(k)
            k += 1
        ok_values[prefix] = run
    return {num for num, prefix, value in parsed if value in ok_values.get(prefix, set())}


def extract_equations(layout_text: str) -> list[Equation]:
    found: list[tuple[str, str]] = []
    for line in layout_text.splitlines():
        for m in _EQ_TOKEN.finditer(line):
            # the equation text: the column segment before the number (after a wide gap)
            segment = re.split(r"\s{6,}", line[: m.start()].rstrip())[-1]
            found.append((m.group("num"), " ".join(segment.split())))
    keep = _plausible([n for n, _ in found])
    # "(3)" next to "(3a)", "(3b)" is a reference to the block, not an equation of its own
    parents = {n[:-1] for n in keep if n[-1].isalpha()}
    keep -= parents
    first: dict[str, str] = {}
    for num, text in found:
        if num in keep and num not in first:
            first[num] = text
    return [
        Equation(number=n, latex=first[n] or "(no text extracted)")
        for n in sorted(first, key=_natural_key)
    ]


def _natural_key(num: str) -> tuple[int, str, float, float, str]:
    m = _SPLIT_NUM.match(num)
    if m is None:
        return (2, num, 0.0, 0.0, "")
    prefix = m.group("prefix").rstrip(".")
    parts = [float(x) for x in m.group("n").split(".")] + [0.0]
    supplemental = 1 if prefix == "S" else 0
    return (supplemental, prefix, parts[0], parts[1], m.group("suffix"))


def _looks_like_title(title: str) -> bool:
    letters = sum(c.isalpha() for c in title)
    return (
        letters >= 0.7 * len(title.replace(" ", ""))
        and re.search(r"[A-Za-z]{3,}", title) is not None
    )


def extract_sections(text: str) -> tuple[list[Section], list[int]]:
    """Heading lines that continue the numbering sequence; returns sections + text offsets."""
    sections: list[Section] = []
    offsets: list[int] = []
    top_style: str | None = None  # "roman" | "arabic"
    top = 0
    sub = 0
    current_top: str | None = None
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        start = pos
        pos += len(line)
        if not stripped or len(stripped) > 100:
            continue
        level: int | None = None
        number = title = None
        if (
            (m := _ROMAN_HEAD.match(stripped))
            and top_style in (None, "roman")
            and m.group("num") == to_roman(top + 1)
        ):
            top_style, top, sub, level = "roman", top + 1, 0, 0
            number, title = m.group("num"), m.group("title")
        elif (
            (m := _LETTER_HEAD.match(stripped))
            and top_style == "roman"
            and m.group("num") == to_alph(sub + 1)
        ):
            sub, level = sub + 1, 1
            number, title = f"{to_roman(top)} {m.group('num')}", m.group("title")
        elif (m := _ARABIC_HEAD.match(stripped)) and top_style in (None, "arabic"):
            parts = m.group("num").split(".")
            if len(parts) == 1 and int(parts[0]) == top + 1:
                top_style, top, sub, level = "arabic", top + 1, 0, 0
            elif len(parts) == 2 and int(parts[0]) == top and int(parts[1]) == sub + 1:
                sub, level = sub + 1, 1
            if level is not None:
                number, title = m.group("num"), m.group("title")
        if level is None or title is None or not _looks_like_title(title):
            if level is not None:  # undo the counter step for a rejected heading
                if level == 0:
                    top -= 1
                else:
                    sub -= 1
            continue
        sid = f"s{len(sections) + 1}"
        if level == 0:
            current_top = sid
        sections.append(
            Section(
                section_id=sid,
                number=number,
                title=title.strip(),
                level=level,
                parent_id=None if level == 0 else current_top,
            )
        )
        offsets.append(start)
    return sections, offsets


def parse_pdf(path: Path, timeout_s: float = 120.0) -> ParsedPaper:
    text = pdftotext(path, layout=False, timeout_s=timeout_s)
    layout = pdftotext(path, layout=True, timeout_s=timeout_s)
    return parse_pdf_text(text, layout)


def parse_pdf_text(text: str, layout_text: str) -> ParsedPaper:
    equations = extract_equations(layout_text)
    sections, offsets = extract_sections(text)
    spans: dict[str, tuple[int, int]] = {}
    for i, (sec, off) in enumerate(zip(sections, offsets, strict=True)):
        end = next(
            (
                o
                for s, o in zip(sections[i + 1 :], offsets[i + 1 :], strict=True)
                if s.level <= sec.level
            ),
            len(text),
        )
        spans[sec.section_id] = (off, end)
    warnings = [PDF_WARNING]
    if not equations:
        warnings.append("no equation numbers found in the PDF")
    return ParsedPaper(
        source_type="pdf",
        index=PaperIndex(sections=sections, equations=equations),
        text=text,
        section_spans=spans,
        warnings=warnings,
    )
