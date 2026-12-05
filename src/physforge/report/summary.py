"""Aggregate statistics over many runs (``physforge summary``), for the pilot report.

Reads ``runs/<request_id>/`` directories that have a ``state.json`` (orchestrated requests) and
reports: requests by status and reissue chains; challenge quality / difficulty / rescue counts
per subfield; Rubric and Task defects per challenge for each round (comparable to WorkGenesis's
1.66 / 0.92 in the initial version -> 0 after three rounds); cost per request, per validated
challenge and per role; wall-clock time per request; S2's difficulty probe (challenges probed,
hardened, accepted while still probe-solved).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from physforge.pipeline.artifacts import RunPaths, read_model
from physforge.pipeline.state import RequestState, load_state
from physforge.schemas.attribution import AttributionReport
from physforge.schemas.construction import ConstructionRecord
from physforge.schemas.final import FinalRecord
from physforge.schemas.labels import AttributionLabel, Quality
from physforge.schemas.run import ScoreReport


@dataclass
class RoundDefects:
    rubric: int = 0
    task: int = 0


@dataclass
class RequestRow:
    request_id: str
    subfield: str
    state: RequestState
    final: FinalRecord | None
    cost: float
    by_role: dict[str, float]
    minutes: float | None
    # round -> defects attributed in that round (0/0 when every item was satisfied)
    defects: dict[int, RoundDefects] = field(default_factory=dict)
    construction: ConstructionRecord | None = None

    @property
    def probe_trail(self) -> str:
        """e.g. "solved → not solved"; "-" when S2 ran no probe."""
        probes = self.construction.probes if self.construction else []
        words = [
            "solved" if p.solved else "not solved" if p.submitted else "no submission"
            for p in probes
        ]
        return " → ".join(words) or "-"


def _defects(run: RunPaths, cid: str) -> dict[int, RoundDefects]:
    out: dict[int, RoundDefects] = {}
    k = 0
    while run.round(cid, k).dir.is_dir():
        paths = run.round(cid, k)
        if not paths.scores.is_file():
            break
        d = RoundDefects()
        if paths.attribution.is_file():
            rep = read_model(paths.attribution, AttributionReport)
            for root in rep.defect_roots:
                labels = rep.get(root).labels
                d.rubric += AttributionLabel.RUBRIC in labels
                d.task += AttributionLabel.TASK in labels
        elif not read_model(paths.scores, ScoreReport).all_satisfied:
            k += 1
            continue  # scored but not attributed (stopped early): not counted
        out[k] = d
        k += 1
    return out


def _construction(run: RunPaths, cid: str | None) -> ConstructionRecord | None:
    if cid is None or not run.construction(cid).is_file():
        return None
    return read_model(run.construction(cid), ConstructionRecord)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def load_rows(runs_dir: Path) -> list[RequestRow]:
    rows: list[RequestRow] = []
    for d in sorted(Path(runs_dir).iterdir()) if Path(runs_dir).is_dir() else []:
        st = load_state(d) if d.is_dir() else None
        if st is None:
            continue
        run = RunPaths(d)
        final = None
        if st.challenge_id and run.final(st.challenge_id).is_file():
            final = read_model(run.final(st.challenge_id), FinalRecord)
        cost, by_role = 0.0, {}
        if run.cost.is_file():
            c = json.loads(run.cost.read_text())
            cost = float(c.get("spent_usd", 0.0))
            by_role = {r: float(v["cost_usd"]) for r, v in c.get("by_role", {}).items()}
        minutes = None
        if len(st.history) >= 1:
            start = (
                json.loads(run.request.read_text()).get("created_at")
                if run.request.is_file()
                else None
            )
            t0 = datetime.fromisoformat(start) if start else st.history[0].at
            minutes = (st.history[-1].at - t0).total_seconds() / 60
        rows.append(
            RequestRow(
                st.request_id,
                st.subfield,
                st,
                final,
                cost,
                by_role,
                minutes,
                _defects(run, st.challenge_id) if st.challenge_id else {},
                _construction(run, st.challenge_id),
            )
        )
    return rows


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def summary_markdown(rows: list[RequestRow]) -> str:
    if not rows:
        return "No orchestrated runs found.\n"
    lines = ["# Pipeline summary", ""]
    status = Counter(r.state.status for r in rows)
    roots = [r for r in rows if r.state.parent_request_id is None]
    lines.append(
        f"- requests: {len(rows)} ({len(roots)} original, {len(rows) - len(roots)} reissues); "
        + ", ".join(f"{k}: {v}" for k, v in sorted(status.items()))
    )
    finals = [r for r in rows if r.final is not None]
    validated = [r for r in finals if r.final and r.final.quality == Quality.VALIDATED]
    rescued = sum(1 for r in validated if r.final and r.final.rescued_by_strong_solver)
    lines.append(
        f"- challenges with a final record: {len(finals)}; validated: {len(validated)} "
        f"(rescued by the strong solver: {rescued})"
    )
    chains_ok = sum(
        1
        for r in roots
        if any(
            x.final and x.final.quality == Quality.VALIDATED
            for x in rows
            if x.request_id.startswith(r.request_id)
        )
    )
    lines.append(
        f"- yield: {chains_ok}/{len(roots)} original requests ended with a validated challenge"
    )
    total = sum(r.cost for r in rows)
    lines.append(
        f"- cost: ${total:.2f} total, ${total / len(roots):.2f} per original request"
        + (f", ${total / len(validated):.2f} per validated challenge" if validated else "")
    )
    mins = [r.minutes for r in rows if r.minutes is not None]
    if mins:
        median = sorted(mins)[len(mins) // 2]
        lines.append(f"- wall-clock per request: median {median:.0f} min, max {max(mins):.0f} min")

    probed = [r.construction for r in rows if r.construction and r.construction.probes]
    if probed:
        hardened = sum(1 for c in probed if c.hardening_rounds)
        lines.append(
            f"- difficulty probe: {_plural(len(probed), 'challenge')} probed, {hardened} hardened "
            f"({_plural(sum(c.hardening_rounds for c in probed), 'hardening round')} in all), "
            f"{sum(1 for c in probed if c.probe_solved)} accepted while still probe-solved"
        )

    lines += ["", "## By subfield", ""]
    by_sub: dict[str, list[RequestRow]] = defaultdict(list)
    for r in rows:
        by_sub[r.subfield].append(r)
    table = []
    for sub, rs in sorted(by_sub.items()):
        q = Counter(str(r.final.quality) for r in rs if r.final)
        dif = Counter(str(r.final.difficulty) for r in rs if r.final)
        table.append(
            [
                sub,
                str(len(rs)),
                ", ".join(f"{k} {v}" for k, v in sorted(q.items())) or "-",
                ", ".join(f"{k} {v}" for k, v in sorted(dif.items())) or "-",
                ", ".join(
                    f"{k} {v}"
                    for k, v in sorted(Counter(r.state.status for r in rs if not r.final).items())
                )
                or "-",
                f"${sum(r.cost for r in rs):.2f}",
            ]
        )
    lines += _table(
        ["subfield", "requests", "quality", "difficulty", "no challenge", "cost"], table
    )

    lines += [
        "",
        "## Rubric / Task defects per challenge, by round",
        "",
        "Counted per challenge rendered in that round (a fully satisfied round counts 0/0). "
        "WorkGenesis reference: 1.66 Rubric / 0.92 Task in the initial version, 0 after 3 rounds.",
        "",
    ]
    rounds = sorted({k for r in rows for k in r.defects})
    drows = []
    for k in rounds:
        ds = [r.defects[k] for r in rows if k in r.defects]
        drows.append(
            [
                str(k),
                str(len(ds)),
                f"{sum(d.rubric for d in ds) / len(ds):.2f}",
                f"{sum(d.task for d in ds) / len(ds):.2f}",
            ]
        )
    lines += (
        _table(["round", "challenges", "Rubric / challenge", "Task / challenge"], drows)
        if drows
        else ["(no rounds scored)"]
    )

    lines += ["", "## Cost by role", ""]
    roles: dict[str, float] = defaultdict(float)
    for r in rows:
        for role, c in r.by_role.items():
            roles[role] += c
    lines += _table(["role", "cost"], [[k, f"${v:.2f}"] for k, v in sorted(roles.items())])

    lines += ["", "## Requests", ""]
    req_rows = []
    for r in rows:
        f = r.final
        req_rows.append(
            [
                r.request_id,
                r.state.anchor_id or "-",
                r.state.challenge_id or "-",
                str(f.quality) if f else r.state.status,
                str(f.difficulty) if f else "-",
                str(f.rounds_used) if f else "-",
                r.probe_trail,
                f"${r.cost:.2f}",
                ((f.rejection_reason if f else r.state.rejection_reason) or "")[:90].replace(
                    "|", "/"
                ),
            ]
        )
    lines += _table(
        [
            "request",
            "anchor",
            "challenge",
            "quality",
            "difficulty",
            "rounds",
            "probe",
            "cost",
            "note",
        ],
        req_rows,
    )
    return "\n".join(lines) + "\n"
