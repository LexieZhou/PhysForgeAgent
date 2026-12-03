"""Materials shown to the attributor and the repairer, each block tagged with a locator.

Every block of text gets a stable locator (``task:setup``, ``ref:s2``, ``rubric:final``,
``run_b:12``, ...). Attribution evidence must cite one of these locators and quote text that
actually appears in that block, which lets S5 reject invented evidence in code.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from physforge.agent.tools import truncate_middle
from physforge.schemas.anchor import PaperIndex, ParsedPaper
from physforge.schemas.attribution import EvidenceSource
from physforge.schemas.challenge import Challenge, FunctionItem, RubricItem, TaskPrompt
from physforge.schemas.labels import RunId
from physforge.schemas.run import Message, ScoreReport, Trajectory
from physforge.sources.citations import check_citation

MAX_MESSAGE_CHARS = 6000
MAX_REASONING_CHARS = 4000
ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*")
_WS = re.compile(r"\s+")
_LOCATOR = re.compile(r"^\s*([A-Za-z_]+:[A-Za-z0-9_:]+)")

# Which locator prefixes each evidence source may cite.
SOURCE_PREFIXES: dict[EvidenceSource, tuple[str, ...]] = {
    EvidenceSource.SOLVER_TRAJECTORY: ("run_a:", "run_b:"),
    EvidenceSource.REFERENCE_SOLUTION: ("ref:", "rubric:"),
    EvidenceSource.TASK_PROMPT: ("task:",),
    EvidenceSource.PAPER: ("paper:",),
}


@dataclass
class PaperContext:
    """Paper material available to S5/S6: excerpts as text plus the parsed index (if any)."""

    text: str = ""
    index: dict[str, PaperIndex] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return bool(self.text.strip())

    def render(self) -> str:
        if not self.available:
            return (
                "(No paper text is available for this challenge. Use the reference solution's "
                "citations and the paper-consistency check's stated target as the paper's claims.)"
            )
        return f"[paper:excerpts]\n{self.text.strip()}"


def paper_context_for(
    challenge: Challenge, parsed: ParsedPaper, *, max_chars: int = 60_000
) -> PaperContext:
    """The anchor sections the reference solution cites (S5/S6 paper material).

    Sections are taken whole (subsections included), in citation order, skipping any already
    covered by a cited parent. A paper without usable sections contributes its opening text.
    """
    cites = [c for st in challenge.reference.steps for c in st.citations]
    cites.append(challenge.reference.consistency_check.paper_location)
    chosen: list[str] = []
    for c in cites:
        chk = check_citation(c, parsed.index, parsed.source_type)
        sid = chk.section.section_id if chk.section else None
        if sid is None and chk.equation is not None:
            sid = chk.equation.section_id
        if sid and sid in parsed.section_spans and sid not in chosen:
            chosen.append(sid)
    spans = sorted({parsed.section_spans[s] for s in chosen})
    kept: list[tuple[int, int]] = []
    for a, b in spans:  # drop spans inside an already kept (parent) span
        if not any(ka <= a and b <= kb for ka, kb in kept):
            kept.append((a, b))
    text = "\n\n[...]\n\n".join(parsed.text[a:b] for a, b in kept) if kept else parsed.text
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[... truncated]"
    return PaperContext(text=text, index={challenge.anchor_ids[0]: parsed.index})


def normalize(text: str) -> str:
    text = text.replace("`", "").replace("\u2019", "'").replace("\u2212", "-")
    return _WS.sub(" ", text).strip().lower()


def quote_found(quote: str, block: str) -> bool:
    """True if ``quote`` appears in ``block`` (whitespace/case-insensitive; ``...`` elides)."""
    q = quote.strip().strip("\"'“”")
    parts = [normalize(p) for p in ELLIPSIS.split(q)]
    parts = [p for p in parts if p]
    if not parts:
        return False
    hay = normalize(block)
    pos = 0
    for part in parts:
        i = hay.find(part, pos)
        if i < 0:
            return False
        pos = i + len(part)
    return True


def parse_locator(locator: str) -> str | None:
    m = _LOCATOR.match(locator)
    return m.group(1) if m else None


# --- rendering -------------------------------------------------------------------------------


def task_blocks(task: TaskPrompt) -> dict[str, str]:
    c = task.conventions
    conv = [f"units: {c.units}", f"signs: {c.signs}", f"normalization: {c.normalization}"]
    conv += [f"other: {o}" for o in c.other]
    blocks = {
        "task:setup": task.setup,
        "task:conventions": "\n".join(conv),
        "task:challenge_question": task.challenge_question,
    }
    for cp in task.checkpoints:
        blocks[f"task:{cp.item_id}"] = cp.question
    for t in task.answer_templates:
        blocks[f"task:template:{t.item_id}"] = f"{t.signature}\n    ({t.answer_form}) {t.docstring}"
    return blocks


def _rubric_text(item: RubricItem) -> str:
    data = item.model_dump(mode="json", exclude={"item_id", "description"}, exclude_none=True)
    if isinstance(item, FunctionItem):
        data.pop("reference_impl", None)
        text = json.dumps(data, ensure_ascii=False)
        return f"{text}\nreference_impl:\n{item.reference_impl}"
    return json.dumps(data, ensure_ascii=False)


def reference_blocks(challenge: Challenge) -> dict[str, str]:
    ref = challenge.reference
    blocks: dict[str, str] = {}
    for s in ref.steps:
        parts = [s.description]
        if s.latex:
            parts.append(f"latex: {s.latex}")
        if s.code:
            parts.append(f"code:\n{s.code}")
        if s.citations:
            cites = "; ".join(
                ", ".join(f"{k} {v}" for k, v in c.model_dump(exclude_none=True).items())
                for c in s.citations
            )
            parts.append(f"cites: {cites}")
        if s.assumptions:
            parts.append("assumptions: " + "; ".join(s.assumptions))
        blocks[f"ref:{s.step_id}"] = "\n".join(parts)
    blocks["ref:answer_steps"] = json.dumps(ref.answer_steps)
    blocks["ref:answer_code"] = ref.answer_code
    cc = ref.consistency_check
    loc = ", ".join(f"{k} {v}" for k, v in cc.paper_location.model_dump(exclude_none=True).items())
    blocks["ref:consistency_check"] = (
        f"{cc.description}\npaper target: {cc.paper_target} ({loc})\ncode:\n{cc.code}"
    )
    for item in challenge.rubric.items:
        blocks[f"rubric:{item.item_id}"] = _rubric_text(item)
    return blocks


def _reasoning(msg: Message) -> str | None:
    if msg.raw and isinstance(msg.raw.get("reasoning_content"), str):
        text: str = msg.raw["reasoning_content"]
        return text if text.strip() else None
    return None


def message_text(msg: Message) -> str:
    parts: list[str] = []
    if msg.role == "assistant" and (r := _reasoning(msg)):
        parts.append("(reasoning) " + truncate_middle(r, MAX_REASONING_CHARS))
    if msg.content:
        parts.append(truncate_middle(msg.content, MAX_MESSAGE_CHARS))
    for call in msg.tool_calls:
        args = call.arguments
        if set(args) == {"code"} and isinstance(args["code"], str):
            body = truncate_middle(args["code"], MAX_MESSAGE_CHARS)
            parts.append(f"(tool call {call.name})\n{body}")
        else:
            parts.append(f"(tool call {call.name}) {json.dumps(args, ensure_ascii=False)}")
    return "\n".join(parts) if parts else "(empty)"


def run_key(run: RunId) -> str:
    return f"run_{str(run).lower()}"


def trajectory_blocks(traj: Trajectory, run: RunId) -> dict[str, str]:
    key = run_key(run)
    return {
        f"{key}:{i}": f"{m.role}: {message_text(m)}"
        for i, m in enumerate(traj.messages)
        if m.role != "system"  # the solver system prompt is generic; shown once separately
    }


def scores_text(report: ScoreReport) -> str:
    lines = []
    for s in sorted(report.scores, key=lambda s: (str(s.run), report.item_ids.index(s.item_id))):
        status = "PASS" if s.passed else "FAIL"
        lines.append(f"run {s.run} {s.item_id}: {status} — {s.detail}")
    lines.append(f"unsatisfied items (failed in every run): {report.unsatisfied_items()}")
    return "\n".join(lines)


def render_blocks(blocks: dict[str, str]) -> str:
    return "\n\n".join(f"[{k}]\n{v}" for k, v in blocks.items())


@dataclass
class Materials:
    """All locator-tagged blocks for one challenge round."""

    blocks: dict[str, str]
    paper: PaperContext

    @classmethod
    def build(
        cls,
        challenge: Challenge,
        run_a: Trajectory | None = None,
        run_b: Trajectory | None = None,
        paper: PaperContext | None = None,
    ) -> Materials:
        blocks = task_blocks(challenge.task) | reference_blocks(challenge)
        if run_a is not None:
            blocks |= trajectory_blocks(run_a, RunId.A)
        if run_b is not None:
            blocks |= trajectory_blocks(run_b, RunId.B)
        return cls(blocks, paper or PaperContext())

    def section(self, prefix: str) -> str:
        return render_blocks({k: v for k, v in self.blocks.items() if k.startswith(prefix)})

    def check_evidence(self, source: EvidenceSource, locator: str, quote: str) -> str | None:
        """None if the evidence resolves, else an error message for the model."""
        key = parse_locator(locator)
        prefixes = SOURCE_PREFIXES[source]
        if key is None or not key.startswith(prefixes):
            return (
                f"locator {locator!r} must start with one of {list(prefixes)} for source "
                f"{source} (copy a [locator] tag from the materials)"
            )
        if source == EvidenceSource.PAPER:
            if self.paper.available and not quote_found(quote, self.paper.text):
                return f"quote {quote!r} does not appear in the paper excerpts"
            return None
        block = self.blocks.get(key)
        if block is None:
            return f"locator {key!r} does not exist in the materials"
        if not quote_found(quote, block):
            return (
                f"quote {quote!r} does not appear in [{key}]; quote the text exactly "
                "(use ... to elide)"
            )
        return None
