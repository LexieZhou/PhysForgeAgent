"""Parse a paper's LaTeX source into a :class:`PaperIndex` plus LLM-friendly flattened text.

What is handled (best effort, with a warning for anything skipped):

* main-file detection (``00README`` top-level hint, ``\\documentclass``/``\\documentstyle`` +
  ``\\begin{document}``, not ``\\input`` by another file), recursive ``\\input``/``\\include``
  confined to the source directory, comment stripping, ``\\iffalse``/``comment`` blocks;
* zero-argument shortcut macros whose bodies open/close environments or suppress numbers
  (``\\be`` -> ``\\begin{equation}``, ``\\nn`` -> ``\\nonumber``), which physics papers use a lot;
* section tree with printed numbers in the document class's style (revtex: ``II A 1``,
  appendices ``A``; other classes: ``2.1.1``, appendices ``A.1``);
* equation numbering: ``equation``/``multline`` (one number), ``align``/``gather``/``eqnarray``/
  ``flalign``/``alignat`` (one per row, ``\\nonumber``/``\\notag`` honoured), starred forms,
  ``\\tag``, ``subequations`` (``3a``, ``3b``), ``\\numberwithin{equation}{section}``,
  revtex appendix numbering (``A1``), ``\\setcounter``/``\\addtocounter`` and
  ``\\renewcommand{\\theequation}{...}`` (e.g. supplemental ``S1``).

The flattened text keeps the LaTeX, but every numbered row gets an explicit ``\\tag{N}`` and
references to known labels are replaced by the printed numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from physforge.schemas.anchor import Equation, PaperIndex, ParsedPaper, Section

MAX_INPUT_DEPTH = 12

MULTI_ROW_ENVS = frozenset(
    {"align", "alignat", "gather", "eqnarray", "flalign", "xalignat", "numcases", "subnumcases"}
)
# Environments whose first {argument} is not a row (alignat: column count; cases: the LHS).
ARG_ENVS = frozenset({"alignat", "xalignat", "numcases", "subnumcases"})
SINGLE_ENVS = frozenset({"equation", "multline", "dmath"})
UNNUMBERED_ENVS = frozenset({"displaymath"})
MATH_ENVS = (
    MULTI_ROW_ENVS | SINGLE_ENVS | {e + "*" for e in MULTI_ROW_ENVS | SINGLE_ENVS} | UNNUMBERED_ENVS
)
SECTION_LEVELS = {"section": 0, "subsection": 1, "subsubsection": 2}

_ROMAN = [
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
]


class LatexParseError(ValueError):
    """The source cannot be parsed at all (no main file, no document body)."""


# --- low-level text helpers ------------------------------------------------------------------


def read_tex(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def strip_comments(text: str) -> str:
    """Remove ``%`` comments (not ``\\%``); drop lines that were only a comment."""
    out: list[str] = []
    for line in text.splitlines():
        i = 0
        cut = None
        while True:
            j = line.find("%", i)
            if j < 0:
                break
            k = j - 1
            n_bs = 0
            while k >= 0 and line[k] == "\\":
                n_bs += 1
                k -= 1
            if n_bs % 2 == 0:
                cut = j
                break
            i = j + 1
        if cut is None:
            out.append(line)
        elif line[:cut].strip():
            out.append(line[:cut])
    return "\n".join(out)


_IFFALSE = re.compile(r"\\iffalse\b.*?\\fi\b", re.DOTALL)
_COMMENT_ENV = re.compile(r"\\begin\{comment\}.*?\\end\{comment\}", re.DOTALL)


def drop_disabled(text: str) -> str:
    return _COMMENT_ENV.sub("", _IFFALSE.sub("", text))


def read_group(text: str, pos: int, open_: str = "{", close: str = "}") -> tuple[str, int] | None:
    """If ``text[pos:]`` (after whitespace) starts with ``open_``, return (inner, end_pos)."""
    i = pos
    while i < len(text) and text[i] in " \t\n":
        i += 1
    if i >= len(text) or text[i] != open_:
        return None
    depth = 0
    j = i
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return text[i + 1 : j], j + 1
        j += 1
    return None


def split_rows(content: str) -> list[str]:
    """Split on ``\\\\`` that is not inside braces or a nested environment."""
    rows: list[str] = []
    depth = 0
    env_depth = 0
    start = 0
    i = 0
    n = len(content)
    while i < n:
        c = content[i]
        if c == "\\":
            if content.startswith("\\\\", i):
                if depth == 0 and env_depth == 0:
                    rows.append(content[start:i])
                    i += 2
                    if i < n and content[i] == "*":
                        i += 1
                    opt = read_group(content, i, "[", "]")
                    if opt is not None:
                        i = opt[1]
                    start = i
                    continue
                i += 2
                continue
            if content.startswith("\\begin{", i):
                env_depth += 1
            elif content.startswith("\\end{", i):
                env_depth = max(0, env_depth - 1)
            i += 2 if i + 1 < n and not content[i + 1].isalpha() else 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth = max(0, depth - 1)
        i += 1
    rows.append(content[start:])
    return rows


def to_roman(n: int) -> str:
    out = ""
    for v, s in _ROMAN:
        while n >= v:
            out += s
            n -= v
    return out


def to_alph(n: int) -> str:
    if n <= 0:
        return "0"
    s = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(ord("A") + r) + s
    return s


# --- main file + input expansion -------------------------------------------------------------

_DOCCLASS = re.compile(r"\\document(?:class|style)\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
_INPUT = re.compile(r"\\(?:input|include|subfile)\s*\{([^}]+)\}|\\input\s+([^\s\\{}]+)")


def _tex_files(source_dir: Path) -> list[Path]:
    return sorted(
        p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".tex", ".ltx")
    )


def find_main_file(source_dir: Path, hint: str | None = None) -> Path:
    source_dir = source_dir.resolve()
    if hint:
        p = (source_dir / hint).resolve()
        if p.is_file() and p.is_relative_to(source_dir.resolve()):
            return p
    files = _tex_files(source_dir)
    candidates: list[tuple[Path, str]] = []
    referenced: set[str] = set()
    for p in files:
        text = strip_comments(read_tex(p))
        for m in _INPUT.finditer(text):
            name = (m.group(1) or m.group(2)).strip()
            referenced.add(Path(name).stem)
        if _DOCCLASS.search(text) and "\\begin{document}" in text:
            candidates.append((p, text))
    if not candidates:
        raise LatexParseError(
            f"no main .tex file (\\documentclass + \\begin{{document}}) in {source_dir}"
        )
    preferred = [c for c in candidates if c[0].stem not in referenced] or candidates
    preferred.sort(
        key=lambda c: (c[0].stem.lower() not in {"main", "ms", "paper", "manuscript"}, -len(c[1]))
    )
    return preferred[0][0]


def expand_inputs(
    text: str, root: Path, warnings: list[str], depth: int = 0, stack: tuple[Path, ...] = ()
) -> str:
    def repl(m: re.Match[str]) -> str:
        name = (m.group(1) or m.group(2)).strip()
        if depth >= MAX_INPUT_DEPTH:
            warnings.append(f"\\input{{{name}}}: nesting deeper than {MAX_INPUT_DEPTH}")
            return ""
        for cand in (name, name + ".tex"):
            p = (root / cand).resolve()
            if not p.is_relative_to(root.resolve()):
                warnings.append(f"\\input{{{name}}}: outside the source directory, skipped")
                return ""
            if p.is_file() and p.suffix.lower() in (".tex", ".ltx", ".bbl", ".latex", ""):
                if p in stack:
                    warnings.append(f"\\input{{{name}}}: cyclic input, skipped")
                    return ""
                sub = drop_disabled(strip_comments(read_tex(p)))
                return expand_inputs(sub, root, warnings, depth + 1, (*stack, p))
        if not name.endswith((".sty", ".cls")) and Path(name).suffix not in (".pstex_t",):
            warnings.append(f"\\input{{{name}}}: file not found in the source")
        return ""

    return _INPUT.sub(repl, text)


# --- shortcut macros -------------------------------------------------------------------------

_MACRO_DEF = re.compile(
    r"\\(?:re)?newcommand\*?\s*\{?\s*\\([A-Za-z@]+)\s*\}?|\\(?:provide)command\*?\s*\{?\s*"
    r"\\([A-Za-z@]+)\s*\}?|\\(?:g|e|x)?def\s*\\([A-Za-z@]+)"
)
_STRUCTURAL = re.compile(r"\\begin\{|\\end\{|\\nonumber\b|\\notag\b")


@dataclass
class MacroTable:
    definitions: list[str] = field(default_factory=list)  # verbatim, for the LLM
    shortcuts: dict[str, str] = field(default_factory=dict)  # name -> body (expanded)


def collect_macros(text: str) -> MacroTable:
    table = MacroTable()
    for m in _MACRO_DEF.finditer(text):
        name = m.group(1) or m.group(2) or m.group(3)
        pos = m.end()
        rest = text[pos : pos + 200]
        argm = re.match(r"\s*\[(\d)\](?:\[[^\]]*\])?", rest)  # \newcommand{\x}[1][opt]{...}
        has_args = argm is not None or re.match(r"\s*#", rest) is not None
        if argm is not None:
            pos += argm.end()
        elif has_args:  # \def\x#1#2{...}
            brace = rest.find("{")
            if brace < 0:
                continue
            pos += brace
        grp = read_group(text, pos)
        if grp is None:
            continue
        body, end = grp
        table.definitions.append(text[m.start() : end].strip())
        if not has_args and _STRUCTURAL.search(body):
            table.shortcuts[name] = body
    return table


def expand_shortcuts(text: str, shortcuts: dict[str, str]) -> str:
    if not shortcuts:
        return text
    names = sorted(shortcuts, key=len, reverse=True)
    pat = re.compile(r"\\(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z@])")
    for _ in range(3):  # shortcuts that use other shortcuts
        new = pat.sub(lambda m: shortcuts[m.group(1)], text)
        if new == text:
            break
        text = new
    return text


# --- numbering state -------------------------------------------------------------------------


@dataclass
class Numbering:
    revtex: bool
    counters: dict[str, int] = field(
        default_factory=lambda: {"section": 0, "subsection": 0, "subsubsection": 0, "equation": 0}
    )
    equation_within: str | None = None  # counter that resets the equation counter
    theequation: str | None = None  # custom \theequation body
    thesection: str | None = None
    appendix: bool = False
    appendix_star: bool = False

    def fmt_counter(self, style: str, name: str) -> str:
        v = self.counters.get(name, 0)
        return {
            "arabic": str(v),
            "Alph": to_alph(v),
            "alph": to_alph(v).lower(),
            "Roman": to_roman(v),
            "roman": to_roman(v).lower(),
        }.get(style, str(v))

    def section_str(self) -> str:
        if self.thesection is not None:
            return self.expand_template(self.thesection)
        if self.appendix:
            return (
                "A"
                if self.appendix_star and self.counters["section"] == 0
                else to_alph(self.counters["section"])
            )
        return to_roman(self.counters["section"]) if self.revtex else str(self.counters["section"])

    def sub_str(self, level: int) -> str:
        sec = self.section_str()
        sub = self.counters["subsection"]
        subsub = self.counters["subsubsection"]
        if self.revtex:
            parts = [sec]
            if level >= 1:
                parts.append(str(sub) if self.appendix else to_alph(sub))
            if level >= 2:
                parts.append(str(subsub))
            return " ".join(parts)
        parts = [sec]
        if level >= 1:
            parts.append(str(sub))
        if level >= 2:
            parts.append(str(subsub))
        return ".".join(parts)

    def expand_template(self, body: str) -> str:
        out = body
        out = re.sub(
            r"\\(arabic|Alph|alph|Roman|roman)\s*\{(\w+)\}",
            lambda m: self.fmt_counter(m.group(1), m.group(2)),
            out,
        )
        out = re.sub(r"\\thesection(?![A-Za-z])", lambda m: self.section_str(), out)
        out = re.sub(r"\\thesubsection(?![A-Za-z])", lambda m: self.sub_str(1), out)
        out = re.sub(r"\\(?:mbox|textrm|text|rm|mathrm|normalfont)\b", "", out)
        out = out.replace("{", "").replace("}", "").replace("~", "")
        return out.strip()

    def equation_str(self) -> str:
        if self.theequation is not None:
            return self.expand_template(self.theequation)
        n = self.counters["equation"]
        if self.revtex and self.appendix:
            return f"{self.section_str()}{n}"
        if self.equation_within == "section":
            return f"{self.section_str()}.{n}"
        if self.equation_within == "subsection":
            return f"{self.sub_str(1)}.{n}"
        return str(n)

    def step_section(self, level: int) -> None:
        names = ["section", "subsection", "subsubsection"]
        self.counters[names[level]] += 1
        for deeper in names[level + 1 :]:
            self.counters[deeper] = 0
        if self.equation_within == names[level] or (self.revtex and self.appendix and level == 0):
            self.counters["equation"] = 0


# --- the parser ------------------------------------------------------------------------------

_EVENT = re.compile(
    r"\\(?P<sec>section|subsection|subsubsection)(?P<star>\*?)(?![A-Za-z])"
    r"|\\(?P<appendix>appendix)(?P<astar>\*?)(?![A-Za-z])"
    r"|\\begin\{(?P<env>[A-Za-z]+\*?)\}"
    r"|\\end\{(?P<endsub>subequations)\}"
    r"|\\(?P<setc>setcounter|addtocounter)\s*\{(?P<cname>\w+)\}\s*\{(?P<cval>[-+]?\s*\d+)\}"
    r"|\\(?P<step>stepcounter|refstepcounter)\s*\{(?P<sname>\w+)\}"
    r"|\\(?:re)?newcommand\*?\s*\{?\s*\\(?P<the>theequation|thesection)\s*\}?"
    r"|\\(?:def)\s*\\(?P<the2>theequation|thesection)(?![A-Za-z])"
    r"|\\(?P<within>numberwithin|counterwithin)\s*\{equation\}\s*\{(?P<wname>\w+)\}"
)
_LABEL = re.compile(r"\\label\s*\{([^}]*)\}")
_TAG = re.compile(r"\\tag\*?\s*\{([^}]*)\}")
_NONUMBER = re.compile(r"\\(?:nonumber|notag)(?![A-Za-z])")
_REF = re.compile(r"\\(eqref|ref|autoref|cref|Cref|onlinecite)\s*\{([^}]*)\}")


@dataclass
class _Ctx:
    num: Numbering
    sections: list[Section] = field(default_factory=list)
    equations: list[Equation] = field(default_factory=list)
    labels: dict[str, tuple[str, str]] = field(default_factory=dict)  # label -> (kind, number)
    warnings: list[str] = field(default_factory=list)
    out: list[str] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)  # emitted heading line per section
    current: list[str | None] = field(default_factory=lambda: [None, None, None])
    sub_parent: str | None = None  # number of the open subequations block
    sub_count: int = 0

    def emit(self, s: str) -> None:
        self.out.append(s)

    @property
    def section_id(self) -> str | None:
        for sid in reversed(self.current):
            if sid is not None:
                return sid
        return None

    def add_label(self, label: str, kind: str, number: str | None) -> None:
        if label in self.labels:
            self.warnings.append(f"duplicate \\label{{{label}}}; keeping the first")
            return
        if number is not None:
            self.labels[label] = (kind, number)


def _next_equation_number(ctx: _Ctx) -> str:
    if ctx.sub_parent is not None:
        ctx.sub_count += 1
        return f"{ctx.sub_parent}{to_alph(ctx.sub_count).lower()}"
    ctx.num.counters["equation"] += 1
    return ctx.num.equation_str()


def _clean_row(row: str) -> str:
    row = _LABEL.sub("", row)
    row = _TAG.sub("", row)
    row = _NONUMBER.sub("", row)
    return row.strip()


def _process_math(ctx: _Ctx, env: str, content: str) -> str:
    """Number the rows of one display environment; return its annotated LaTeX."""
    base = env.rstrip("*")
    starred = env.endswith("*") or env in UNNUMBERED_ENVS
    if base in ARG_ENVS:
        g = read_group(content, 0)
        prefix = f"{{{g[0]}}}" if g else ""
        body = content[g[1] :] if g else content
    else:
        prefix, body = "", content
    if base == "subnumcases":  # cases package: rows numbered Na, Nb, ... like subequations
        outer = (ctx.sub_parent, ctx.sub_count)
        ctx.num.counters["equation"] += 1
        ctx.sub_parent, ctx.sub_count = ctx.num.equation_str(), 0
        for lab in _LABEL.findall(prefix):
            ctx.add_label(lab, "eq", ctx.sub_parent)
        try:
            return _process_rows(ctx, env, prefix, body, starred)
        finally:
            ctx.sub_parent, ctx.sub_count = outer
    return _process_rows(ctx, env, prefix, body, starred)


def _process_rows(ctx: _Ctx, env: str, prefix: str, body: str, starred: bool) -> str:
    base = env.rstrip("*")
    rows = split_rows(body) if base in MULTI_ROW_ENVS else [body]
    new_rows: list[str] = []
    for i, row in enumerate(rows):
        labels = _LABEL.findall(row)
        tag = _TAG.search(row)
        clean = _clean_row(row)
        is_last_empty = i == len(rows) - 1 and not clean and i > 0
        numbered = bool(tag) or (
            not starred
            and not _NONUMBER.search(row)
            and not is_last_empty
            and bool(clean or labels)
        )
        number: str | None = None
        if tag:
            number = tag.group(1).strip()
        elif numbered:
            number = _next_equation_number(ctx)
        if number is not None or labels:
            for lab in labels:
                ctx.add_label(lab, "eq", number)
            ctx.equations.append(
                Equation(
                    label=labels[0] if labels else None,
                    number=number,
                    latex=clean,
                    section_id=ctx.section_id,
                )
            )
        if number is not None and not tag:
            row = row.rstrip() + f" \\tag{{{number}}}"
        new_rows.append(row)
    sep = " \\\\"
    return f"\\begin{{{env}}}{prefix}" + sep.join(new_rows) + f"\\end{{{env}}}"


def _record_section(ctx: _Ctx, kind: str, star: bool, title: str, label: str | None) -> str:
    level = SECTION_LEVELS[kind]
    num = ctx.num
    number: str | None = None
    if not star:
        num.step_section(level)
        number = num.section_str() if level == 0 else num.sub_str(level)
    elif level == 0 and num.revtex and num.appendix and num.appendix_star:
        number = None
    sid = f"s{len(ctx.sections) + 1}"
    parent = None
    for lv in range(level - 1, -1, -1):
        if ctx.current[lv] is not None:
            parent = ctx.current[lv]
            break
    ctx.current[level] = sid
    for lv in range(level + 1, 3):
        ctx.current[lv] = None
    title_clean = " ".join(title.split())
    ctx.sections.append(
        Section(
            section_id=sid,
            number=number,
            title=title_clean,
            level=level,
            label=label,
            parent_id=parent,
        )
    )
    if label:
        ctx.add_label(label, "sec", number)
    if num.appendix and level == 0:
        head = f"Appendix {number}: {title_clean}" if number else f"Appendix: {title_clean}"
    else:
        head = f"Sec. {number}: {title_clean}" if number else title_clean
    tag = f"  [label: {label}]" if label else ""
    line = f"{'#' * (level + 2)} {head}{tag}"
    ctx.headings.append(line)
    return f"\n\n{line}\n"


def _parse_body(ctx: _Ctx, body: str) -> None:
    pos = 0
    while True:
        m = _EVENT.search(body, pos)
        if m is None:
            ctx.emit(body[pos:])
            return
        ctx.emit(body[pos : m.start()])
        pos = m.end()
        num = ctx.num
        if m.group("sec"):
            opt = read_group(body, pos, "[", "]")
            if opt:
                pos = opt[1]
            grp = read_group(body, pos)
            if grp is None:
                ctx.emit(m.group(0))
                continue
            title, pos = grp
            lab = re.match(r"\s*\\label\s*\{([^}]*)\}", body[pos:])
            label = None
            if lab:
                label = lab.group(1)
                pos += lab.end()
            ctx.emit(_record_section(ctx, m.group("sec"), bool(m.group("star")), title, label))
        elif m.group("appendix"):
            num.appendix = True
            num.appendix_star = bool(m.group("astar"))
            num.counters["section"] = 0
            num.thesection = None
            if num.revtex:
                num.counters["equation"] = 0
                if num.appendix_star:
                    num.counters["section"] = 1
            ctx.emit("\n\n# Appendices\n")
        elif env := m.group("env"):
            if env == "subequations":
                num.counters["equation"] += 1
                ctx.sub_parent = num.equation_str()
                ctx.sub_count = 0
                lab = re.match(r"\s*\\label\s*\{([^}]*)\}", body[pos:])
                if lab:
                    ctx.add_label(lab.group(1), "eq", ctx.sub_parent)
                ctx.emit(m.group(0))
                continue
            if env not in MATH_ENVS:
                ctx.emit(m.group(0))
                continue
            end_tok = f"\\end{{{env}}}"
            end = body.find(end_tok, pos)
            if end < 0:
                ctx.warnings.append(f"unterminated \\begin{{{env}}}")
                ctx.emit(m.group(0))
                continue
            ctx.emit(_process_math(ctx, env, body[pos:end]))
            pos = end + len(end_tok)
        elif m.group("endsub"):
            ctx.sub_parent = None
            ctx.emit(m.group(0))
        elif m.group("setc"):
            name = m.group("cname")
            val = int(m.group("cval").replace(" ", ""))
            if name in num.counters:
                if m.group("setc") == "setcounter":
                    num.counters[name] = val
                else:
                    num.counters[name] += val
        elif m.group("step"):
            if m.group("sname") in num.counters:
                num.counters[m.group("sname")] += 1
        elif which := (m.group("the") or m.group("the2")):
            grp = read_group(body, pos)
            if grp is None:
                continue
            tpl, pos = grp
            if which == "theequation":
                num.theequation = tpl
            else:
                num.thesection = tpl
        elif m.group("within"):
            num.equation_within = m.group("wname")
            num.theequation = None


def _apply_refs(text: str, labels: dict[str, tuple[str, str]]) -> str:
    def repl(m: re.Match[str]) -> str:
        cmd, arg = m.group(1), m.group(2)
        keys = [k.strip() for k in arg.split(",")]
        if not keys or any(k not in labels for k in keys):
            return m.group(0)
        out = []
        for k in keys:
            kind, number = labels[k]
            if cmd == "eqref" or (kind == "eq" and cmd in ("cref", "Cref", "autoref")):
                s = f"({number})"
                if cmd in ("cref", "Cref", "autoref"):
                    s = f"Eq. {s}"
            elif kind == "sec" and cmd in ("cref", "Cref", "autoref"):
                s = f"Sec. {number}"
            else:
                s = number
            out.append(s)
        return ", ".join(out)

    return _REF.sub(repl, text)


_USEPACKAGE = re.compile(r"\\(?:usepackage|RequirePackage)\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")


def local_packages(preamble: str, root: Path, docclass: str) -> str:
    """Text of the class/package files the preamble loads that ship with the source."""
    names = [(docclass, ".cls")] if docclass else []
    for m in _USEPACKAGE.finditer(preamble):
        names += [(n.strip(), ".sty") for n in m.group(1).split(",") if n.strip()]
    texts: list[str] = []
    seen: set[Path] = set()
    for name, ext in names:
        p = (root / f"{name}{ext}").resolve()
        if p in seen or not p.is_file() or not p.is_relative_to(root.resolve()):
            continue
        seen.add(p)
        texts.append(drop_disabled(strip_comments(read_tex(p))))
    return "\n".join(texts)


def _preamble_settings(preamble: str, num: Numbering) -> None:
    for m in re.finditer(r"\\(?:numberwithin|counterwithin)\s*\{equation\}\s*\{(\w+)\}", preamble):
        num.equation_within = m.group(1)
    for m in re.finditer(
        r"\\(?:re)?newcommand\*?\s*\{?\s*\\(theequation|thesection)\s*\}?", preamble
    ):
        grp = read_group(preamble, m.end())
        if grp:
            if m.group(1) == "theequation":
                num.theequation = grp[0]
            else:
                num.thesection = grp[0]


def parse_latex_text(
    text: str, root: Path | None = None, main_file: str | None = None
) -> ParsedPaper:
    """Parse already-loaded LaTeX (``\\input``s resolved against ``root`` if given)."""
    warnings: list[str] = []
    text = drop_disabled(strip_comments(text))
    if root is not None:
        text = expand_inputs(text, root, warnings)
    begin = text.find("\\begin{document}")
    if begin < 0:
        raise LatexParseError("no \\begin{document}")
    end = text.find("\\end{document}", begin)
    preamble = text[:begin]
    body = text[begin + len("\\begin{document}") : end if end >= 0 else len(text)]

    dc = _DOCCLASS.search(preamble)
    cls = dc.group(1).strip() if dc else ""
    local = local_packages(preamble, root, cls) if root is not None else ""

    macros = collect_macros(local + "\n" + text)
    body = expand_shortcuts(body, macros.shortcuts)

    num = Numbering(revtex=cls.startswith("revtex") or "revtex" in cls)
    _preamble_settings(local + "\n" + preamble, num)

    ctx = _Ctx(num=num, warnings=warnings)
    _parse_body(ctx, body)
    flat = re.sub(r"\n{3,}", "\n\n", _apply_refs("".join(ctx.out), ctx.labels)).strip() + "\n"
    spans = _spans_from_headings(flat, ctx)

    if not ctx.equations:
        warnings.append("no display equations found")
    index = PaperIndex(sections=ctx.sections, equations=_dedupe_labels(ctx.equations, warnings))
    return ParsedPaper(
        source_type="latex",
        main_file=main_file,
        index=index,
        text=flat,
        section_spans=spans,
        macros=macros.definitions,
        warnings=warnings,
    )


def _spans_from_headings(flat: str, ctx: _Ctx) -> dict[str, tuple[int, int]]:
    """Locate each emitted section heading in the final text and compute nested spans."""
    starts: list[tuple[str, int, int]] = []
    pos = 0
    for sec, raw_heading in zip(ctx.sections, ctx.headings, strict=True):
        heading = _apply_refs(raw_heading, ctx.labels)
        off = flat.find(heading, pos)
        if off < 0:
            ctx.warnings.append(f"section {sec.section_id}: heading not found in text")
            return {}
        starts.append((sec.section_id, sec.level, off))
        pos = off + len(heading)
    spans: dict[str, tuple[int, int]] = {}
    for i, (sid, level, off) in enumerate(starts):
        end = next((o for _, lv, o in starts[i + 1 :] if lv <= level), len(flat))
        spans[sid] = (off, end)
    return spans


def _dedupe_labels(equations: list[Equation], warnings: list[str]) -> list[Equation]:
    seen: set[str] = set()
    out: list[Equation] = []
    for e in equations:
        if e.label and e.label in seen:
            e = e.model_copy(update={"label": None})
        if e.label:
            seen.add(e.label)
        out.append(e)
    return out


def parse_latex_source(source_dir: Path, main_hint: str | None = None) -> ParsedPaper:
    """Parse an extracted e-print directory."""
    source_dir = Path(source_dir).resolve()  # e.g. macOS /var -> /private/var
    main = find_main_file(source_dir, main_hint)
    text = read_tex(main)
    paper = parse_latex_text(
        text, root=main.parent, main_file=main.relative_to(source_dir).as_posix()
    )
    return paper
