"""LaTeX parser: numbering rules, sections, inputs, macros, flattened text (synthetic sources)."""

from __future__ import annotations

from pathlib import Path

import pytest

from physforge.schemas.anchor import ParsedPaper
from physforge.sources.latex import (
    LatexParseError,
    find_main_file,
    parse_latex_source,
    parse_latex_text,
    split_rows,
    strip_comments,
)


def doc(body: str, cls: str = "article", preamble: str = "") -> str:
    return f"\\documentclass{{{cls}}}\n{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"


def numbers(p: ParsedPaper) -> list[str | None]:
    return [e.number for e in p.index.equations]


def label_map(p: ParsedPaper) -> dict[str, str | None]:
    return {e.label: e.number for e in p.index.equations if e.label}


# --- helpers -------------------------------------------------------------------------------


def test_strip_comments() -> None:
    src = "a % comment\n% whole line\nb \\% not a comment % but this is\nc\\\\% after linebreak"
    assert strip_comments(src) == "a \nb \\% not a comment \nc\\\\"


def test_split_rows_respects_nesting() -> None:
    body = r"a &= \begin{pmatrix} 1 \\ 2 \end{pmatrix} \\ b &= {x \\ y} \\[2pt] c \\* d"
    rows = split_rows(body)
    assert [r.strip() for r in rows] == [
        r"a &= \begin{pmatrix} 1 \\ 2 \end{pmatrix}",
        r"b &= {x \\ y}",
        "c",
        "d",
    ]


# --- equation numbering ----------------------------------------------------------------------


def test_equation_align_nonumber_tag_starred() -> None:
    body = r"""
\begin{equation} a=1 \label{e:a} \end{equation}
\begin{equation*} b=2 \end{equation*}
\begin{align}
c &= 3 \label{e:c} \\
d &= 4 \nonumber \\
e &= 5 \notag \\
f &= 6 \tag{$\star$} \label{e:f} \\
g &= 7 \label{e:g} \\
\end{align}
\begin{align*} h &= 8 \\ i &= 9 \tag{T} \end{align*}
\[ unnumbered \]
$$ also unnumbered $$
\begin{eqnarray} j &=& 10 \\ k &=& 11 \nonumber \end{eqnarray}
\begin{multline} l = 12 \\ + 13 \label{e:l} \end{multline}
"""
    p = parse_latex_text(doc(body))
    assert numbers(p) == ["1", "2", "$\\star$", "3", "T", "4", "5"]
    assert label_map(p) == {"e:a": "1", "e:c": "2", "e:f": "$\\star$", "e:g": "3", "e:l": "5"}
    eq_c = next(e for e in p.index.equations if e.label == "e:c")
    assert eq_c.latex == "c &= 3"  # \label / \tag / \nonumber removed


def test_split_and_cases_inside_equation_get_one_number() -> None:
    body = r"""
\begin{equation}\begin{split} a &= b \\ &= c \end{split}\label{s}\end{equation}
\begin{equation} f = \begin{cases} 1 & x>0 \\ 0 & x<0 \end{cases} \end{equation}
\begin{gather} u \\ v \end{gather}
\begin{alignat}{2} p &= q &\quad r &= s \\ t &= w \end{alignat}
"""
    p = parse_latex_text(doc(body))
    assert numbers(p) == ["1", "2", "3", "4", "5", "6"]
    assert p.index.equations[4].latex.startswith("p &= q")  # alignat's {2} is not a row


def test_subequations_and_subnumcases() -> None:
    body = r"""
\begin{equation} a \end{equation}
\begin{subequations}\label{blk}
\begin{align} b \label{b1} \\ c \label{b2} \end{align}
\begin{equation} d \end{equation}
\end{subequations}
\begin{equation} e \label{e5} \end{equation}
\begin{subnumcases}{\label{cases} Y=} 1 & p \\ 0 & q \end{subnumcases}
\begin{numcases}{Z=} 1 & p \\ 0 & q \end{numcases}
"""
    p = parse_latex_text(doc(body))
    assert numbers(p) == ["1", "2a", "2b", "2c", "3", "4a", "4b", "5", "6"]
    assert label_map(p) == {"b1": "2a", "b2": "2b", "e5": "3"}
    assert r"\eqref{blk}" not in p.text  # refs to the block resolve to its number
    p2 = parse_latex_text(doc(body + r" See \eqref{blk}, \eqref{cases} and \ref{b2}."))
    assert "See (2), (4) and 2b." in p2.text


def test_numberwithin_section_and_appendix() -> None:
    body = r"""
\section{One} \begin{equation} a \end{equation} \begin{equation} b \end{equation}
\section{Two} \begin{equation} c \end{equation}
\appendix
\section{Extra} \begin{equation} d \label{app} \end{equation}
"""
    p = parse_latex_text(
        doc(body, preamble=r"\usepackage{amsmath}\numberwithin{equation}{section}")
    )
    assert numbers(p) == ["1.1", "1.2", "2.1", "A.1"]
    assert [s.number for s in p.index.sections] == ["1", "2", "A"]


def test_revtex_sections_and_appendix_numbering() -> None:
    body = r"""
\section{Intro}\label{sec:intro} \begin{equation} a \end{equation}
\section{Model}
\subsection{Setup} \begin{equation} b \end{equation}
\subsubsection{Detail}\label{sec:detail}
\subsection*{Aside}
\subsection{Results}
\section*{Acknowledgments}
\appendix
\section{Proof} \begin{equation} c \label{eq:A1} \end{equation} \begin{equation} d \end{equation}
\subsection{Lemma}
\section{More} \begin{equation} e \label{eq:B1} \end{equation}
See Sec.~\ref{sec:detail} and Eq.~\eqref{eq:B1}.
"""
    p = parse_latex_text(doc(body, cls="revtex4-2"))
    secs = [(s.number, s.title, s.level) for s in p.index.sections]
    assert secs == [
        ("I", "Intro", 0),
        ("II", "Model", 0),
        ("II A", "Setup", 1),
        ("II A 1", "Detail", 2),
        (None, "Aside", 1),
        ("II B", "Results", 1),
        (None, "Acknowledgments", 0),
        ("A", "Proof", 0),
        ("A 1", "Lemma", 1),
        ("B", "More", 0),
    ]
    assert numbers(p) == ["1", "2", "A1", "A2", "B1"]
    assert "See Sec.~II A 1 and Eq.~(B1)." in p.text
    by_id = {s.section_id: s for s in p.index.sections}
    detail = next(s for s in p.index.sections if s.title == "Detail")
    assert by_id[detail.parent_id or ""].title == "Setup"
    assert p.index.equations[1].section_id == next(
        s.section_id for s in p.index.sections if s.title == "Setup"
    )


def test_supplemental_renumbering() -> None:
    body = r"""
\begin{equation} a \end{equation} \begin{equation} b \end{equation}
\clearpage
\setcounter{equation}{0}
\renewcommand{\theequation}{S\arabic{equation}}
\begin{equation} c \end{equation} \begin{align} d \\ e \end{align}
\addtocounter{equation}{3}
\begin{equation} f \end{equation}
"""
    p = parse_latex_text(doc(body, cls="revtex4-1"))
    assert numbers(p) == ["1", "2", "S1", "S2", "S3", "S7"]


def test_theequation_with_section_prefix() -> None:
    pre = r"\renewcommand{\theequation}{\thesection.\arabic{equation}}"
    body = (
        r"\section{A}\begin{equation}x\end{equation}\section{B}\setcounter{equation}{0}"
        r"\begin{equation}y\end{equation}"
    )
    assert numbers(parse_latex_text(doc(body, preamble=pre))) == ["1.1", "2.1"]


def test_duplicate_labels_keep_first() -> None:
    body = r"\begin{equation} a \label{x} \end{equation}\begin{equation} b \label{x} \end{equation}"
    p = parse_latex_text(doc(body))
    assert label_map(p) == {"x": "1"}
    assert any("duplicate" in w for w in p.warnings)


# --- macros, inputs, main file ----------------------------------------------------------------


def test_shortcut_macros_are_expanded() -> None:
    pre = r"""
\newcommand{\be}{\begin{equation}}
\newcommand{\ee}{\end{equation}}
\def\bea{\begin{eqnarray}}
\def\eea{\end{eqnarray}}
\newcommand\nn{\nonumber}
\newcommand{\vect}[1]{\mathbf{#1}}
\newcommand{\beta}{x}
"""
    body = (
        r"\be a \label{a} \ee \bea b \nn \\ c \eea \begin{equation} \vect{v} \beta \end{equation}"
    )
    p = parse_latex_text(doc(body, preamble=pre))
    assert numbers(p) == ["1", "2", "3"]
    assert label_map(p) == {"a": "1"}
    assert r"\vect{v} \beta" in p.text  # macros with args / non-structural ones untouched
    assert any(m.startswith(r"\newcommand{\vect}") for m in p.macros)


def test_inputs_expanded_and_confined(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "sections").mkdir(parents=True)
    (src / "main.tex").write_text(
        doc(
            r"\input{sections/intro}\include{sections/body.tex}\input{../secret}\input{missing}"
            r"\input{loop}"
        )
    )
    (src / "sections" / "intro.tex").write_text(r"\section{Intro} \begin{equation}a\end{equation}")
    (src / "sections" / "body.tex").write_text("% comment\n\\begin{equation}b\\end{equation}")
    (src / "loop.tex").write_text(r"\input{loop}")
    (tmp_path / "secret.tex").write_text(r"\begin{equation}SECRET\end{equation}")
    p = parse_latex_source(src)
    assert p.main_file == "main.tex"
    assert numbers(p) == ["1", "2"]
    assert "SECRET" not in p.text
    assert any("outside the source" in w for w in p.warnings)
    assert any("missing" in w for w in p.warnings)
    assert any("cyclic" in w for w in p.warnings)


def test_local_sty_shortcuts_and_numberwithin(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        doc(r"\section{S}\bea a \\ b \eea", preamble=r"\usepackage{mymacros}\usepackage{amsmath}")
    )
    (tmp_path / "mymacros.sty").write_text(
        "\\def\\bea{\\begin{eqnarray}}\n\\def\\eea{\\end{eqnarray}}\n"
        "\\numberwithin{equation}{section}\n"
    )
    assert numbers(parse_latex_source(tmp_path)) == ["1.1", "1.2"]


def test_main_file_detection(tmp_path: Path) -> None:
    (tmp_path / "macros.tex").write_text(r"\newcommand{\x}{y}")
    (tmp_path / "supp.tex").write_text(doc("supplement"))
    (tmp_path / "paper.tex").write_text(doc(r"\input{supp} long body " + "x" * 200))
    assert find_main_file(tmp_path).name == "paper.tex"  # supp is \input by paper
    assert find_main_file(tmp_path, hint="supp.tex").name == "supp.tex"
    assert find_main_file(tmp_path, hint="../etc.tex").name == "paper.tex"
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.tex").write_text("no document here")
    with pytest.raises(LatexParseError):
        find_main_file(empty)


def test_latex209_documentstyle() -> None:
    src = (
        "\\documentstyle[12pt]{article}\n\\begin{document}\n\\begin{equation} a \\end{equation}"
        "\n\\end{document}"
    )
    assert numbers(parse_latex_text(src)) == ["1"]


def test_disabled_blocks_ignored() -> None:
    body = r"""
\iffalse \begin{equation} hidden \end{equation} \fi
\begin{comment} \begin{equation} hidden2 \end{equation} \end{comment}
\begin{equation} shown \end{equation}
"""
    p = parse_latex_text(doc(body))
    assert numbers(p) == ["1"]
    assert "hidden" not in p.text


# --- flattened text ------------------------------------------------------------------------


def test_flat_text_tags_and_section_spans() -> None:
    body = r"""
\section{First}\label{s:first}
Text one. \begin{align} a &= 1 \label{a} \\ b &= 2 \nonumber \end{align}
\subsection{Sub}
Sub text with \eqref{a} and \ref{s:first} and \cref{a}.
\section{Second}
Text two.
"""
    p = parse_latex_text(doc(body))
    assert r"a &= 1 \label{a} \tag{1}" in p.text
    assert r"b &= 2 \nonumber" in p.text and r"\tag{2}" not in p.text
    assert "Sub text with (1) and 1 and Eq. (1)." in p.text
    first, sub, second = p.index.sections
    assert p.section_text(first.section_id).startswith("## Sec. 1: First  [label: s:first]")
    assert "Sub text" in p.section_text(first.section_id)  # spans include subsections
    assert "Text two" not in p.section_text(first.section_id)
    assert p.section_text(sub.section_id).startswith("### Sec. 1.1: Sub")
    assert p.section_text(second.section_id).strip().endswith("Text two.")


def test_no_document_is_an_error() -> None:
    with pytest.raises(LatexParseError):
        parse_latex_text(r"\section{x}")
