"""A tiny parsed paper whose index matches the citations of golden challenge G1."""

from __future__ import annotations

from physforge.schemas.anchor import Anchor, Equation, PaperIndex, ParsedPaper, Section

G1_PAPER_TEXT = (
    "## Sec. 1: Introduction\nCoupled oscillators are a standard model of entanglement.\n"
    "## Sec. 2: Normal modes\nThe relative mode has frequency $\\omega_r$, "
    "\\begin{equation}\\omega_r^2=\\omega^2+2\\kappa/m \\tag{4}\\end{equation} and "
    "\\begin{equation}E_0=(\\omega+\\omega_r)/2 \\tag{5}\\end{equation}\n"
    "## Sec. 3: Reduced state\nThe purity of the reduced state is "
    "\\begin{equation}P=2\\sqrt{\\omega\\omega_r}/(\\omega+\\omega_r) \\tag{9}\\end{equation}"
    " which equals 1 at $\\kappa=0$.\n"
)


def g1_paper(text: str = G1_PAPER_TEXT) -> ParsedPaper:
    s2, s3 = text.find("## Sec. 2"), text.find("## Sec. 3")
    return ParsedPaper(
        source_type="latex",
        main_file="main.tex",
        index=PaperIndex(
            sections=[
                Section(section_id="s1", number="1", title="Introduction", level=0),
                Section(section_id="s2", number="2", title="Normal modes", level=0),
                Section(section_id="s3", number="3", title="Reduced state", level=0),
            ],
            equations=[
                Equation(number="4", label="eq:wr", latex="\\omega_r^2", section_id="s2"),
                Equation(number="5", latex="E_0", section_id="s2"),
                Equation(number="9", label="eq:purity", latex="P", section_id="s3"),
            ],
        ),
        text=text,
        section_spans={"s1": (0, s2), "s2": (s2, s3), "s3": (s3, len(text))},
        macros=["\\newcommand{\\ket}[1]{|#1\\rangle}"],
    )


def g1_anchor(paper: ParsedPaper | None = None) -> Anchor:
    return Anchor(
        arxiv_id="2412.08724",
        version=2,
        title="Entanglement of coupled oscillators",
        authors=["A. Author"],
        abstract="We compute the purity of coupled oscillators.",
        journal_ref="Phys. Rev. A 1, 1 (2026)",
        source_type="latex",
        source_sha256="a" * 64,
        index=(paper or g1_paper()).index,
    )
