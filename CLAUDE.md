# PhysForge — CritPt-Style Research Physics Challenge Synthesis Agent

Automatically synthesizes CritPt-style, research-level physics challenges from published papers (arXiv). Each challenge has a task prompt, 2–4 checkpoints, an auto-gradable rubric, and a hidden step-by-step reference solution that cites the paper's sections/equations. The pipeline follows WorkGenesis's two-module design (Evidence-Based Work Construction + Execution-Guided Consistency Verification).

- Design doc: `docs/design.pdf` (original design); flow diagram: `docs/design_diagram.webp`
- Implementation plan and progress: `plan.md` (**read plan.md before starting any work and find the current Phase**)
- Current goal: **pilot** — run end to end and produce a few example challenges in each of 2 subfields for human review. Correctness and observability come before throughput.

## Pipeline at a glance

```
SynthesisRequest ─► S1 Anchor discovery ─► S2 Construct ─► S3 Solver render (Run A / Run B) ─► S4 Auto-grade
                       ▲  (6 checks)            ▲                                                 │
                       │                        └──── S6 Repair Rubric/Task defects ◄── S5 Attribute ◄┘ (≤3 rounds)
                       └── on rejection, reissue once with a new anchor
Output → pools/{validated, unverified, rejected}/
```

## The three agents and information isolation (most important invariant)

| Agent | Sees | Model |
|---|---|---|
| Constructor | Anchor papers, lineage memory | `roles.constructor` in config (strongest model) |
| Solver | **Task prompt only** (setup + question + checkpoints + answer templates) | `roles.solver`, **must differ from the constructor** |
| Attributor | Task prompt, anchors, rubric, reference solution, solver trajectories | `roles.attributor` (strongest model), **fresh context** |

Hard rules:
1. **The solver never sees the rubric, standard answers, reference solution, or paper text.** Enforced in code through the `SolverView` type: `SolverView` can only be constructed from a `TaskPrompt` and must have no field referencing `Rubric` / `ReferenceSolution` / `Anchor`. Any new solver input must go through `SolverView`, and `tests/test_isolation.py` must keep passing.
2. If `config.roles.solver.model == config.roles.constructor.model`, **config loading fails**.
3. The attributor and every re-render round use a fresh context — never reuse a previous round's conversation history.
4. Oracle carryover (Run B) injects only the **value of the standard answer**, never the reference derivation.

## Repair invariants

- **Anchors never change during repair** (as in WorkGenesis: repair never rewrites the evidence).
- `Task` repair: may only change the prompt (add a missing condition, remove ambiguity); **standard answers must stay unchanged** — after S6 the rubric's standard answers are diffed automatically, and any change makes the repair invalid.
- `Rubric` repair: fixes the reference-solution step shown to be wrong; standard answers may change accordingly; the reference-solution code and the paper-consistency check must be re-run.
- `Agent` label: change nothing.
- Multiple failed items with one shared cause are traced to the earliest one and count as a single defect.
- Every attribution label must cite evidence (the wrong step in the solver trajectory / the wrong step in the reference solution / the condition missing from the prompt). Attribution output that fails schema validation is retried, never silently accepted.

## Grading rules

- **Grading is always deterministic code, never an LLM judge.** Four answer forms:
  - `numeric`: relative/absolute tolerance (`rtol`/`atol` given in the rubric)
  - `symbolic`: SymPy `simplify(a - b) == 0`; on failure, numeric comparison at random parameter values (variable ranges and number of points given in the rubric)
  - `function`: the solver's Python function is compared against a reference implementation on a set of test inputs (including edge cases)
  - `set`: several quantities compared element by element; all must match
- Avoid yes/no questions; ask for the number that decides them instead.
- Each graded item maps to one answer template (a Python function signature). Solver-submitted code is **executed in the sandbox** to obtain values — never `exec` it in the host process.

## Label definitions

- **difficulty**: `solved` (Run A final answer correct) / `hard` (Run A fails, but every item passes in Run B) / `unsolved` (some item is never satisfied)
- **quality**: `validated` (every item satisfied at least once AND the reference solution agrees with the paper) / `unverified` (only Agent labels remain) / `rejected` (a Rubric/Task defect survives 3 rounds)
- Handling unverified (decided): re-run the failed items once with `roles.strong_solver`; pass → promote to validated with `rescued_by_strong_solver=true`; still failing → unverified pool, excluded from SFT, sampled for human spot-check.
- Second-method cross-derivation (decided): best effort. Do it when possible; record `cross_checked: bool` and `cross_check_method` per graded item; it does not affect acceptance.

## Tech stack and conventions

- **Python 3.12**, dependencies managed with `uv` (`uv sync`, `uv run ...`).
- **Provider-agnostic LLM layer**: `physforge.llm.LLMClient` protocol, implemented by a single `LiteLLMClient` for **all** roles and providers (Anthropic, OpenAI, Gemini, vLLM, ...).
  - Role → model mapping lives only in `configs/*.yaml` (`default.yaml` = pilot; `dev.yaml` = cheap models for debugging: Sonnet 5.5 + DeepSeek, writing to `runs/dev`, `runs/dev/pools` and `data/dev/lineage.db` so dev challenges stay out of the pilot pools; LiteLLM model strings, e.g. `anthropic/claude-opus-5-5`); **hardcoding model names in code is not allowed**.
  - Code outside `physforge/llm/` must depend only on the `LLMClient` protocol, never import `litellm` directly.
  - A native `AnthropicClient` (official `anthropic` SDK) is a **fallback only**: add it only if the Phase 3 live checks show LiteLLM losing a Claude feature we need (see plan.md Phase 3). Before writing it, read the claude-api skill's Python README / tool-use docs — do not write SDK calls from memory.
- **Hand-written agent loop** (`physforge.agent.loop`); no LangGraph / Agent SDK / Stirrup. The solver's tool semantics mirror Stirrup (`code_exec` + `finish`) so a `StirrupSolverBackend` can be added later (see the last Phase in plan.md).
- **Sandbox**: `physforge.sandbox.Sandbox` interface; default `E2BSandbox` (as in WorkGenesis — a custom template with numpy/scipy/sympy/mpmath etc. preinstalled), plus `DockerSandbox` for local development/offline tests. Both use the same package list `src/physforge/sandbox/image/requirements.txt`. The solver sandbox **must have no network access**. `LocalSandbox` (subprocess + macOS `sandbox-exec`, opt-in via `sandbox.allow_unsafe_local`) has **no isolation besides network** — use it only for our own trusted code in tests, never for solver output in a real run.
  - Grade solver code only in a **fresh** sandbox (never the one the solver worked in), via `physforge.grading.executor`; only function names, answer forms and function-form test inputs may enter the sandbox — never standard answers or expected outputs.
- **Paper source**: arXiv papers only, LaTeX source download (keeps `\label`/`\eqref`/sections, used to verify citations in the reference solution automatically); fall back to PDF → text when no source is available. S1 *finds* candidates through OpenAlex (`anchors.search_backend: openalex`, works indexed in arXiv; `arxiv` = the Atom API) — decided 2026-12-01 after the arXiv API (`export.arxiv.org`) blocked this machine. Metadata, the primary category (subfield check), versions and sources always come from arXiv: Atom API first, the `arxiv.org/abs` page when the API refuses us (`sources.abs_page_fallback`). Source outages (403/429/5xx) raise `SourceUnavailable` → retried with backoff, then the stage fails as an infrastructure error, never as "no anchor".
- **Storage**: lineage memory in SQLite (`data/lineage.db`); every intermediate artifact of each challenge is written to disk as JSON (see below); pools are directories.
- **Schemas**: all cross-stage data are Pydantic v2 models (`physforge.schemas`). Structured LLM output must parse into these models; on parse failure, retry with the error message (up to N times, see config).
- **Prompts**: live in `src/physforge/prompts/*.md` (Jinja2 templates); no long prompts inside Python strings.
- **CLI**: `typer`, entry point `physforge`.

### Claude model notes (apply when calling Claude through LiteLLM)

- Default model `claude-opus-5-5`. Thinking is always adaptive: never send `thinking: {"type": "disabled"}` or `budget_tokens` (rejected with a 400).
- Opus 5.5's effort defaults to `medium` — set effort to `high` explicitly for constructor/attributor (configurable per role).
- Forced `tool_choice` (`any`/`tool`) returns a 400: use `auto` + an explicit instruction naming the tool, or structured output.
- No assistant prefill; do not send `temperature`/`top_p`/`top_k` for Claude roles (the role config must not set them).
- **Thinking blocks must be passed back unchanged** in multi-turn tool loops — the agent loop appends the assistant message exactly as returned (including LiteLLM's `thinking_blocks` / reasoning fields), never a text-only copy.
- Check the stop/finish reason (`refusal`, `max_tokens` / `length`) before reading content; treat a refusal as an error for the stage, not as an answer.
- Use streaming for long outputs to avoid request timeouts.
- Verify LiteLLM's cost for each configured model against the provider's price list; override in `configs/default.yaml` if it is missing or stale.

## Run artifact layout (runtime, git-ignored)

```
runs/<request_id>/
  request.json
  anchors/<arxiv_id>/{source/, parsed.json, checks.json}
  challenge_<cid>/
    round_<k>/
      challenge.json          # TaskPrompt + Rubric + ReferenceSolution (full)
      solver_view.json        # exactly what the solver saw (for auditing)
      run_a.trajectory.jsonl
      run_b.trajectory.jsonl
      scores.json
      attribution.json
      repair.json
    final.json                # final version with quality/difficulty labels
  llm_calls.jsonl             # every LLM call: role, model, tokens, cost, latency
  cost.json
pools/{validated,unverified,rejected}/<cid>.json
data/lineage.db
```

Each stage's output is written to disk before the next stage starts; the orchestrator can **resume** from any completed stage (`physforge resume <request_id>`).

## Budget

- Pilot: **$20 cap per challenge**, mostly serial. `physforge.llm.budget.BudgetTracker` accumulates cost per request and raises `BudgetExceeded` over the cap; the orchestrator marks that challenge `rejected(reason=budget)` and writes it to disk.
- Tests always use `MockLLMClient` / recorded responses, or the local fake Anthropic endpoint (`tests/llm/fake_anthropic.py`) to test the real `LiteLLMClient` — **unit tests must never make real API calls**. Integration tests that make real calls are marked `@pytest.mark.live` and skipped by default.

## Common commands

```bash
uv sync                                   # install dependencies
uv run pytest                             # unit tests (no real API calls)
uv run pytest -m live                     # integration tests (costs money, needs API keys)
PHYSFORGE_CONFIG=configs/dev.yaml uv run pytest -m live tests/llm -s   # same, cheap models
uv run ruff check . && uv run ruff format .
uv run mypy src
uv run physforge run --subfield quant-ph --n 1 --backend docker   # run one synthesis request end to end
uv run physforge resume <request_id>                 # continue after a crash / outage
uv run physforge status <request_id>                 # stage, round, labels, cost, history (no API calls)
uv run physforge grade <challenge.json> <submission.py>   # test the grader on its own
uv run physforge paper fetch <arxiv_id> --crosscheck  # download + parse a paper, compare eq numbers with its PDF
uv run physforge discover --subfield quant-ph -c configs/dev.yaml   # S1 only: find one anchor (writes lineage)
uv run python -m tests.eval_anchors -c configs/default.yaml --backend docker   # S1 live eval, separate lineage DB
uv run physforge construct runs/<request_id> -c configs/dev.yaml   # S2 only: build + validate one challenge
uv run python -m tests.eval_construct -c configs/default.yaml --backend docker  # S2 live eval on S1 eval anchors
uv run physforge solve <challenge.yaml|json> -c configs/dev.yaml   # S3 + S4 on one challenge (golden ones: tests/fixtures/golden/)
uv run physforge report runs/<request_id>             # human review page -> runs/<request_id>/report.html
uv run physforge summary [-o docs/pilot_summary.md]   # yield, labels, defects per round, cost over runs/
uv run physforge export --pool validated --format critpt   # exports/<pool>-<time>/{public,internal}.jsonl
```

## Development conventions

- Work through the Phases in `plan.md` in order; after finishing a Phase, check it off in plan.md and add a one-line completion note (date + key decisions).
- Each Phase's acceptance criteria are in plan.md; **a Phase is done only when its acceptance tests pass**.
- Grading, schemas, isolation, and repair invariants must have unit tests; when changing them, change/add the tests first.
- Use the hand-written golden challenges in `tests/fixtures/golden/` (known answers + variants with deliberately injected Rubric errors / missing Task conditions) to test S3–S6 independently of the constructor.
- Never write API keys into code or logs; keys come from environment variables (`.env`, git-ignored; template in `.env.example`).
- Commit messages in English, concisely describing what changed.
