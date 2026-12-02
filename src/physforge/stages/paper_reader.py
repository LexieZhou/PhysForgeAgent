"""Reading a parsed paper for the constructor (S1 candidates, S2 anchor): contents and pages.

``read_paper`` returns a page of the flattened text: a section (by number, title or label),
the text around a printed equation number, or the paper from the start, paged by ``offset``.
Problems the model can fix (unknown section, past the end) raise :class:`ToolError`.
"""

from __future__ import annotations

from collections import defaultdict

from physforge.agent import ToolError
from physforge.schemas.anchor import ParsedPaper
from physforge.sources.citations import find_equation_by_number, find_section

MAX_CONTENTS_LINES = 60


def short(text: str | None, n: int) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[: n - 3] + "..."


def _ranges(numbers: list[str]) -> str:
    if not numbers:
        return ""
    return f"eq {numbers[0]}" if len(numbers) == 1 else f"eqs {numbers[0]}-{numbers[-1]}"


def contents_lines(parsed: ParsedPaper, max_lines: int = MAX_CONTENTS_LINES) -> list[str]:
    """Table of contents with the numbered-equation range of each section."""
    by_sec: dict[str | None, list[str]] = defaultdict(list)
    for e in parsed.numbered_equations:
        by_sec[e.section_id].append(e.number or "")
    lines: list[str] = []
    if by_sec.get(None):
        where = "before the first section" if parsed.index.sections else "no sections"
        lines.append(f"({where}) [{_ranges(by_sec[None])}, {len(by_sec[None])}]")
    for s in parsed.index.sections:
        eqs = by_sec.get(s.section_id, [])
        tag = f"  [{_ranges(eqs)}, {len(eqs)}]" if eqs else ""
        lines.append(f"{'  ' * s.level}{s.number or '-'} {short(s.title, 90)}{tag}")
    if len(lines) > max_lines:
        cut = len(lines) - max_lines
        lines = [*lines[:max_lines], f"... ({cut} more)"]
    return lines


def _window(text: str, center: int, size: int) -> tuple[int, int]:
    start = max(0, center - size // 2)
    return start, min(len(text), start + size)


def read_paper(
    parsed: ParsedPaper,
    *,
    section: str | None = None,
    equation: str | None = None,
    offset: int = 0,
    size: int = 12000,
) -> str:
    text = parsed.text
    if section and equation:
        raise ToolError("give either section or equation, not both")
    if equation:
        eq = find_equation_by_number(equation, parsed.index)
        if eq is None or eq.number is None:
            nums = [e.number for e in parsed.numbered_equations]
            span = f" (equations run {nums[0]}..{nums[-1]})" if nums else ""
            raise ToolError(f"equation {equation!r} not found{span}")
        pos = -1
        for needle in (f"\\tag{{{eq.number}}}", f"({eq.number})"):
            pos = text.find(needle)
            if pos >= 0:
                break
        if pos < 0:
            return f"Eq. ({eq.number}) [section {eq.section_id or '-'}]:\n{eq.latex}"
        start, end = _window(text, pos, size)
        return (
            f"[text around Eq. ({eq.number}), characters {start}-{end} of {len(text)}]\n"
            + text[start:end]
        )
    label = "the paper from the start"
    if section:
        sec = find_section(section, parsed.index)
        if sec is None or sec.section_id not in parsed.section_spans:
            raise ToolError(
                f"section {section!r} not found; contents:\n" + "\n".join(contents_lines(parsed))
            )
        text = parsed.section_text(sec.section_id)
        label = f"section {sec.number or '-'} {sec.title!r}"
    if offset >= len(text) and text:
        raise ToolError(f"offset {offset} is past the end ({len(text)} characters)")
    end = min(len(text), offset + size)
    more = f"; next offset={end}" if end < len(text) else "; end"
    return f"[{label}, characters {offset}-{end} of {len(text)}{more}]\n" + text[offset:end]
