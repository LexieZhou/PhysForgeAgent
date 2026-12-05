# PhysForge Implementation Plan

> Use together with `CLAUDE.md`. After finishing each Phase, check it off and add a one-line entry under that Phase's "Completion notes": date + key decisions/deviations.
> A Phase is done only when all tests in its acceptance criteria pass.

## Decisions settled in the requirements interview (2026-11-28)

| Topic | Decision |
|---|---|
| Goal | Pilot: run end to end and produce a few example challenges in each of 2 subfields for human review; expand systematically afterwards |
| Pilot subfields | `quant-ph` (quantum information/optics) and `cond-mat.stat-mech` (statistical physics) — results are mostly numbers or compact closed forms, well suited to automatic verification in a sandbox |
| Models | Fully configurable; role → model only in YAML. Default constructor/attributor = `claude-opus-5-5`; the solver must be a different model (default: another model family such as OpenAI/Gemini); a separate `strong_solver` is configured for rescuing unverified challenges |
| LLM client | A single `LiteLLMClient` for all roles, including Claude (decided 2026-11-28). A native `AnthropicClient` is added only if the Phase 3 live checks fail |
| Agent framework | Hand-written tool-use loop shared by all three agents; no LangGraph / Agent SDK |
| Solver harness | Hand-written loop with tool semantics mirroring Stirrup (`code_exec` + `finish`), behind a `SolverBackend` interface; an optional `StirrupSolverBackend` is in the last Phase |
| Sandbox | Following WorkGenesis: E2B + a custom template with packages preinstalled; plus a local Docker backend for development/CI; the solver sandbox has no network |
| Paper source | arXiv API + LaTeX source first (keeps `\label`/equation numbers for citation checks); fall back to PDF → text when no source exists; no PhD theses in the pilot |
| Open question 1: second-method cross-derivation | Best effort; each graded item records `cross_checked` and the method; does not affect acceptance |
| Open question 2: unverified | Re-run the failed items once with strong_solver; pass → validated (flag `rescued_by_strong_solver`), still failing → unverified pool (excluded from SFT, sampled for spot-check) |
| Output format | Internal custom Pydantic schema (one directory per challenge with all intermediate artifacts) + a CritPt-style exporter (JSONL / HF dataset) |
| Budget | < $20 per challenge, mostly serial; hard cap enforced by BudgetTracker |

## Implementation details to borrow from WorkGenesis (arXiv:2609.39325, Appendices A/D)

- Construction tools are fixed to `web_search / web_fetch / code_exec / view_image`; rendering uses the Stirrup harness + an E2B prebuilt image.
- Lineage memory records the source URL + **SHA-256**; a new anchor must match neither; it also stores short summaries of constructed scenarios to avoid near-duplicate scenarios.
- Anchor metadata records each check per candidate (pass/fail + a one-line reason), plus `rejected_candidates` and `search_log` — we copy this auditable format.
- Key design of the attribution prompt: JSON output per item; non-empty `labels`, `primary_cause`, at least one `evidence` entry (source + locator + exact quote/value), `justification`, `tie_break_applied`, `corrective_action` (`leave_as_is` when only Agent remains); the attribution stage **classifies only, never repairs** — repair is the next stage.
- Tie-break rule when unclear: if the materials cannot support the requirement → lean Rubric/Task; if the requirement is fair and supportable → lean Agent, and record which tie-break was applied. We add the design doc's "run the solver's method on the paper's original setting" probe on top.
- Their numbers: Rubric/Task defects per unit fell from 1.66/0.92 in the initial version to 0 after 3 rounds — a reference metric for our pilot.

---

## Phase 0 — Project scaffold

- [x] Install `uv`; `uv init` with Python 3.12 and a `src/physforge/` layout
- [x] Dependencies: `pydantic>=2`, `typer`, `jinja2`, `pyyaml`, `sympy`, `numpy`, `scipy`, `mpmath`, `litellm`, `e2b-code-interpreter`, `docker`, `arxiv`, `httpx`, `rich`, `structlog`; dev: `pytest`, `pytest-asyncio`, `ruff`, `mypy`
- [x] Directory skeleton:
  ```
  src/physforge/
    config.py  cli.py
    schemas/  llm/  agent/  sandbox/  sources/  memory/  grading/
    solvers/  stages/  pipeline/  prompts/  export/  report/
  configs/default.yaml  configs/subfields.yaml
  tests/  tests/fixtures/golden/
  docs/
  ```
- [x] `configs/default.yaml`: roles (constructor / solver / attributor / strong_solver: provider, model, effort, max_tokens), budget (`max_usd_per_challenge: 20`), sandbox (backend, template, timeout, memory), pipeline (`max_rounds: 3`, `max_reissue: 1`, `max_schema_retries: 3`, 2–4 checkpoints), paths
- [x] `configs/subfields.yaml`: `quant-ph → [quant-ph]`, `stat-mech → [cond-mat.stat-mech]` (add more here later)
- [x] `config.py`: load + validate (**fail if solver.model == constructor.model**)
- [x] `.env.example` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `E2B_API_KEY`), `.gitignore` (`.env`, `runs/`, `pools/`, `data/`)
- [x] ruff + mypy + pytest config; `physforge --help` runs

**Acceptance**: `uv run pytest` passes (including config validation tests); `uv run physforge --help` works; `ruff`/`mypy` report no errors.

Completion notes:
- 2026-11-28: Done. uv 0.13.10, Python 3.12, deps locked in `uv.lock`. `config.py` also rejects strong_solver == constructor model, Claude sampling params (temperature/top_p/top_k), disabled thinking, and unknown keys (`extra=forbid`). Default solver/strong_solver are `openai/gpt-5.5` placeholders (strong_solver at effort xhigh) — replace with the models you want. CLI stubs for later-phase commands exit 1 with the phase number. 20 tests pass; ruff + mypy --strict clean.

---

## Phase 1 — Data schemas + grading engine (no LLM, fully deterministic)

Pin down "what a challenge is" and "how answers are judged" first; every later stage depends on it.

### 1.1 Schemas (`physforge/schemas/`)
- [x] `request.py`: `SynthesisRequest` (request_id, subfield, arxiv_categories, instruction, tools, parent_request_id, reissue_count)
- [x] `anchor.py`: `Anchor` (arxiv_id + version, title, authors, categories, abstract, source_type `latex|pdf`, source_sha256, `PaperIndex`), `PaperIndex` (section tree; equations: label / number / latex / containing section), `AnchorCheck` (6 checks × pass/fail + reason)
- [x] `challenge.py`:
  - `ProblemType` = `modified_result | method_on_system | omitted_steps` (combinable, list)
  - `TaskPrompt`: setup, conventions (units / signs / normalization), challenge_question, checkpoints (2–4), answer_templates (one Python function signature + docstring + return form per graded item)
  - `RubricItem`: item_id (`cp1..cpN`, `final`), answer_form (`numeric|symbolic|function|set`), standard_answer, grading params (discriminated union by form), `cross_checked`, `cross_check_method`
  - `ReferenceSolution`: steps (id, text, latex, optional code, citations[section, eq_label, eq_number], assumptions), item → step mapping, `PaperConsistencyCheck` (executable code + target value/expression from the paper + its location)
  - `Challenge`: id, request_id, anchor_ids, problem_types, task, rubric, reference, round
  - `SolverView`: **constructible only from a `TaskPrompt`** (`SolverView.from_task(task)`)
- [x] `run.py`: `Trajectory` (messages, tool calls, stdout/stderr, final submitted code, tokens/cost), `ItemScore` (item_id, run `A|B`, passed, detail), `ScoreReport`
- [x] `attribution.py`: `Attribution` (item_id, labels ⊆ {Agent, Rubric, Task} non-empty, primary_cause, evidence[source ∈ {solver_trajectory, reference_solution, task_prompt, paper}, locator, quote_or_value, supports], justification, tie_break_applied, corrective_action, root_cause_item_id, probe_result?), `AttributionReport` (including the merged defect list)
- [x] `final.py`: `FinalRecord` (challenge, quality, difficulty, rounds_used, rescued_by_strong_solver, cost_usd, lineage info)
- [x] Field validators on each model: e.g. corrective_action consistent with labels; `defect_item_ids` is exactly the set of items labeled Rubric or Task

### 1.2 Grading engine (`physforge/grading/`)
- [x] `numeric.py`: rtol/atol; complex numbers; NaN/inf handling
- [x] `symbolic.py`: parse (string or `srepr`) → `simplify(a-b)==0` → on failure, numeric comparison at random parameter points (variable ranges, number of points, tolerance from the rubric; fixed random seed); handle assumptions (positive/real)
- [x] `function.py`: compare the solver function against the reference implementation on the given test inputs (including edge cases)
- [x] `set_.py`: element-by-element comparison, each element with its own form/params; passes only if all match; optional order-insensitivity
- [x] `dispatcher.py`: `grade(item: RubricItem, submitted_value) -> ItemScore`
- [x] In this Phase the grader receives **already-evaluated values**; "execute solver code in the sandbox to obtain values" is wired up in Phase 2

**Acceptance**:
- At least 10 unit tests per form (correct, wrong, edge cases, tolerance boundary, equivalent symbolic forms such as `sin²+cos²` vs `1`, cases where symbolic equality fails but numeric agreement holds)
- `tests/test_isolation.py`: the serialized `SolverView` contains no rubric/reference/anchor fields; reflection checks that `SolverView` has no fields of those types
- Schema round-trip (model → JSON → model) tests

Completion notes:
- 2026-11-28: Done. 174 tests pass; ruff + mypy --strict clean. Decisions: `SolverView` construction is guarded by a pydantic validation context, so only `from_task` can build it. `ScoreReport.difficulty()` implements the solved/hard/unsolved rule here (Phase 4 just calls it). `Attribution` enforces evidence for every label and derives the required `corrective_action` from the labels. `AttributionReport.defect_roots` merges shared causes, with no chains allowed. Function-form grading compares precomputed `expected_outputs` (filled by S2) with sandbox-produced outputs. Unordered sets use bipartite matching (scipy `linear_sum_assignment`). Symbolic parsing of untrusted text is hardened: no dunders or keywords, empty builtins, filtered SymPy namespace, **no string literals** (srepr `Symbol('x')`/`Float('..')` are rewritten first), and no undefined functions. A test found that a runtime-built string passed to a SymPy function reaches `sympify` with builtins enabled.

---

## Phase 2 — Sandbox

- [x] `sandbox/base.py`: `Sandbox` protocol (async context manager): `run_python(code, timeout) -> ExecResult(stdout, stderr, exit_code, duration)`, `write_file`, `read_file`; constructor parameter `network: bool`
- [x] `sandbox/image/requirements.txt`: numpy, scipy, sympy, mpmath, matplotlib, qutip, networkx, etc. (shared by both backends)
- [x] *(as `sandbox/docker_sandbox.py`; verified on Colima 2026-11-30)* `sandbox/docker.py`: `DockerSandbox` (`--network none` when `network=False`, CPU/memory/timeout limits, non-root) + `sandbox/image/Dockerfile`
- [ ] *(code written as `sandbox/e2b_sandbox.py`; **not yet run** — no `E2B_API_KEY`)* `sandbox/e2b.py`: `E2BSandbox` (custom template, build files `sandbox/image/e2b.Dockerfile` + `e2b.toml`); confirm how E2B disables networking (template/sandbox network config); if networking cannot be fully disabled, give the solver no network tools and document this in the README
- [x] `grading/executor.py`: put the solver's submitted code + a harness into the sandbox, call the answer functions, serialize results to JSON (numbers, `sympy.srepr` strings; for the function form, evaluate on the test inputs inside the sandbox), then pass them to `dispatcher.grade` on the host
- [x] The same executor runs the **reference-solution code** and the `PaperConsistencyCheck`
- [x] Defense in depth for symbolic answers: parse submitted expressions inside the sandbox too and return a normalized `srepr`, so host-side parsing only ever sees sandbox-normalized text

**Acceptance**:
- Both backends pass the same contract test suite (parametrized): execution, timeout, exceptions, `urllib` requests fail when `network=False`
- End to end: a hand-written submission file → sandbox execution → grading → correct `ScoreReport`
- `physforge grade <challenge.json> <submission.py>` works

Status: everything passes on the `local` and `docker` backends (contract suite, executor, end-to-end, CLI). **Still open:** run the contract suite and the end-to-end test on `e2b` (set `E2B_API_KEY`, `physforge sandbox build --backend e2b`, `pytest -m live tests/sandbox tests/grading/test_executor.py`). The e2b tests are skipped automatically until then (they are also marked `live`).

Completion notes:
- 2026-11-30: Code complete; Docker/E2B verification pending (see Status). Deviations from the plan: backend modules are `docker_sandbox.py` / `e2b_sandbox.py`, and there is a third `local_sandbox.py` (subprocess + macOS `sandbox-exec` network deny; opt-in via `allow_unsafe_local`; trusted code only). The E2B template is built with the SDK's `Template()` builder from the same `requirements.txt` (no `e2b.Dockerfile`/`e2b.toml`). E2B blocks network with `allow_internet_access=False`, so no README caveat is needed. Added `ReferenceSolution.answer_code`, the reference implementation of every answer function, graded through the same harness as a submission. The harness (`grading/harness_script.py`) is the only code we place next to solver code; it receives function names, forms and function-form test inputs, never answers. Results carry a per-run nonce, so a forged result file is rejected. Symbolic answers are normalized to `srepr` inside the sandbox. New CLI: `physforge grade`, `physforge sandbox build|check`. Added matplotlib/networkx/qutip to dev deps so the local backend matches the image. 210 tests pass, 12 skipped (docker/e2b); ruff + mypy clean.
- 2026-11-30: Docker backend verified on Colima (macOS arm64): 9 contract tests + end-to-end grading pass, `physforge grade --backend docker` gives the correct pass/fail, and hand probes confirm a non-root user, read-only system dirs, OOM kill at the memory limit, fork limit (~253), and no DNS/network. 222 tests pass with docker enabled. Gotcha: a stale `"credsStore": "desktop"` in `~/.docker/config.json` (left over from Docker Desktop) breaks image builds; `build_docker_image` now explains this.

---

## Phase 3 — LLM layer + agent loop + budget

- [x] `llm/base.py`: `LLMClient` protocol: `complete(messages, tools, output_schema?, **role_params) -> LLMResponse` (content blocks, tool calls, stop_reason, usage, cost)
- [x] `llm/litellm_client.py`: the only client, used for every role and provider; normalized into `LLMResponse`. Must handle:
  - per-role params from config (effort / reasoning_effort, max_tokens); never send `temperature`/`top_p`/`top_k` or disabled thinking to Claude models
  - streaming for long outputs
  - preserving thinking blocks / reasoning fields in the returned assistant message so the agent loop can pass them back unchanged
  - prompt caching for Claude (system prompt + full paper text as a stable prefix with `cache_control`)
  - structured output (JSON schema) where the provider supports it, otherwise a JSON-only prompt + Pydantic validation + retry
  - finish reasons: map `refusal` and `max_tokens`/`length` to explicit errors
  - retries with backoff on rate limits / 5xx; no retry on 4xx validation errors
  - cost from LiteLLM's cost map, with per-model overrides from config
- [x] `llm/mock.py`: `MockLLMClient` (scripted responses / replay from recorded files), used by all unit tests
- [x] `llm/registry.py`: return a client for a role based on config
- [x] `llm/budget.py`: `BudgetTracker` (accumulates cost per request, raises `BudgetExceeded` over the cap); price table in config
- [x] *(as `llm/call_log.py`, to avoid shadowing the stdlib module)* `llm/logging.py`: write every call to `runs/<rid>/llm_calls.jsonl` (role, model, tokens, cost, latency, stop_reason)
- [x] `agent/tools.py`: `Tool` (name, description, Pydantic parameter model, async executor)
- [x] `agent/loop.py`: `run_agent(client, system, messages, tools, max_turns, finish_tool) -> AgentResult(trajectory, finish_args)`; supports **the caller appending user messages between runs and continuing** (required by Run B's oracle carryover); tool-result truncation policy; on schema validation failure, send the error back so the model can retry
- [x] `agent/structured.py`: `structured_call(role, prompt, OutputModel)` — a single structured-output call + validation + retry (for the constructor/attributor's non-agentic steps)

**Acceptance**:
- With MockLLMClient: multi-turn tool loop, finish, max_turns, schema retry, continuing after appended messages, budget exceeded
- `@pytest.mark.live` smoke test: one minimal request per configured role succeeds and its cost is recorded
- `@pytest.mark.live` **Claude-through-LiteLLM checks** (these decide whether a native client is needed):
  1. Multi-turn tool loop on `claude-opus-5-5` (≥3 tool calls): thinking blocks round-trip without a 400, and the final answer uses the earlier tool results
  2. Effort is applied: `high` vs `low` on the same prompt shows a clear difference in output tokens
  3. Prompt caching: the second identical-prefix call reports cache-read tokens > 0
  4. Structured output parses into a Pydantic model
  5. Recorded cost matches a hand calculation from the usage numbers and the provider's price list
- If any check fails and cannot be fixed by configuration or a LiteLLM upgrade: implement `llm/anthropic_client.py` with the official `anthropic` SDK behind the same `LLMClient` protocol (read the claude-api skill's Python README + tool-use docs first), route Claude roles to it via config, and record the reason in this Phase's completion notes

Status: code complete; MockLLMClient acceptance tests and 22 fake-endpoint tests pass. **Live checks passed on `configs/dev.yaml` (2026-11-30):** smoke test for all 4 roles (Sonnet 5.5 constructor/attributor, DeepSeek Flash solver, DeepSeek V4 Pro strong solver) and Claude checks 1–5 on Sonnet 5.5 — so LiteLLM is sufficient and **no native Anthropic client is needed**. **Still open before pilot runs:** run checks 1–5 once on Opus 5.5 (`uv run pytest -m live tests/llm -s` with `default.yaml`; < $1) — Opus 5.5 enforces preserved thinking more strictly — and replace the placeholder solver models in `default.yaml`.

Completion notes:
- 2026-11-30: Code complete; live checks pending (see Status). What the fake-endpoint tests pin down for Claude through LiteLLM 1.111: `effort` → `reasoning_effort` → `thinking={"type":"adaptive","display":"summarized"}` + `output_config.effort`; no effort → no thinking config sent (never `disabled`); thinking blocks round-trip byte-for-byte (assistant message stored as LiteLLM's dump in `Message.raw`); parallel tool results go back in one user message; streaming reassembles thinking + signature, text, tool-call JSON and cache usage; top-level `cache_control` passes through; LiteLLM does not retry on top of ours (`num_retries=0`). Decisions/deviations: LiteLLM's cost map is pinned to the bundled copy (`LITELLM_LOCAL_MODEL_COST_MAP=True`, no network fetch at import) and `budget.price_overrides` wins when set (Opus 5.5: $4/$20, cache read $0.2, cache write $5 — matches both the price list and the bundled map); Claude roles stream by default (`RoleConfig.stream`, plus `timeout_s`, `max_retries`); prompt caching = automatic top-level caching + up to 3 explicit breakpoints via `Message.cache`; structured output goes out as LiteLLM's top-level `output_format` (deprecated in favour of `output_config.format`) — live check 4 decides whether that is acceptable; refusals (`content_filter`) and `length` raise after the call is charged and logged; `structured_call(client, messages, Model)` takes a client rather than a role name; finish-tool validation errors and `ToolError`s go back to the model, other tool exceptions propagate. Added `configs/dev.yaml` (user's choice, 2026-11-30): Sonnet 5.5 constructor/attributor + DeepSeek Flash / V4 Pro solvers, $5 cap, docker sandbox; prices checked against Anthropic's and DeepSeek's price lists (DeepSeek at peak rates; `tests/price_list.py` + a config test keep overrides honest). DeepSeek thinking mode needs `reasoning_content` passed back in tool calls — covered by the `raw` replay and a fake-endpoint test. For OpenAI reasoning models with tools LiteLLM bridges to the Responses API, so the per-role smoke test runs a 2-turn tool loop to cover message replay. 278 tests pass; ruff + mypy clean.
- 2026-11-30: Live run on `dev.yaml` (cost: a few cents). Two checks were redesigned after looking at raw responses, not loosened: (a) adaptive thinking skips trivial steps — at low/medium effort, or on easy tool calls, Claude may not think at all — so check 1 now makes each next key depend on reasoning (NATO[value mod 26]) and asserts thinking blocks from *middle* turns were replayed (2 per run, signatures intact, no 400); (b) effort shows up in thinking tokens, not total output (low: 0 thinking, ~250 visible tokens; high: ~200–240 thinking, terse answer), so check 2 compares `reasoning_tokens`. Added `Usage.reasoning_tokens` (and to `llm_calls.jsonl`) to make thinking spend visible. Prompt caching: second call read 18.9k cached tokens; recorded cost == hand calculation from the price list, and LiteLLM's bundled map agrees.

---

## Phase 4 — Golden challenges + solver + S3 render + S4 grade

Run the first half of Module 2 end to end on hand-written challenges, without the constructor.

- [x] *(as YAML + `manifest.yaml`; variants derived by overrides)* `tests/fixtures/golden/`: 3 hand-written small challenges (one per problem type, based on classic papers/textbook results with well-established answers — e.g. a coupled quantum harmonic oscillator with a changed parameter, the Ising transfer-matrix method applied to a specific lattice, an intermediate step of a known derivation), each with a full `Challenge` JSON + reference-solution code, plus 3 **deliberately broken variants**:
  - `*_rubric_bug`: a wrong step in the reference solution → wrong standard answer
  - `*_task_missing`: the prompt omits a required condition (e.g. a normalization convention)
  - `*_agent_hard`: the challenge is fine but hard (Agent label expected)
- [x] `solvers/base.py`: `SolverBackend` protocol: `run_whole(view) -> Trajectory`, `run_checkpoints(view, oracle: Callable[[item_id], value]) -> Trajectory`
- [x] `solvers/native.py`: uses the hand-written loop; the only tools are `code_exec` (network-free sandbox) and `finish(code)`; prompt templates `prompts/solver_whole.md`, `prompts/solver_checkpoint.md`
- [x] `stages/s3_render.py`:
  - Run A: setup + challenge question → the final answer function
  - Run B: in one conversation, cp1..cpN → final; after each answer, the harness appends "the correct answer to this item is X" (value only)
  - Write `solver_view.json` (audit of exactly what the solver saw) and both trajectories
- [x] `stages/s4_score.py`: Run A grades only `final`; Run B grades every item; merge into "satisfied at least once" per item; compute difficulty (solved / hard / unsolved); output the list of unsatisfied items

**Acceptance**:
- Unit tests (mock solver): every branch of the difficulty logic; oracle injection contains values only
- Live: run the real solver on the 3 sound golden challenges, producing trajectories + scores at < $3 per challenge; `solver_view.json` contains no rubric/reference content

Completion notes:
- 2026-11-30: Done. Live acceptance on `configs/dev.yaml` (DeepSeek Flash solver, Docker sandbox): all 3 sound golden challenges rendered and scored, every item passed in both runs (difficulty `solved`), cost $0.009–$0.048 per challenge; `solver_view.json` holds only the task prompt. Golden set: G1 coupled oscillators (modified_result; symbolic, symbolic, numeric), G2 spin-1 Ising chain (method_on_system; symbolic, function, numeric), G3 trapped BEC (omitted_steps; symbolic, symbolic, set), each physics-checked numerically (closed forms vs. grid / transfer-matrix powers / exact Bose sums) and validated in tests (reference passes rubric, consistency check passes, `expected_outputs` reproduce). Deviations: fixtures are YAML with a manifest (expected label, defect item, notes); `*_agent_hard` is its own sound-but-demanding challenge (G4, BEC finite-size T_c shift — exact sum -0.0598 vs. the requested leading order -0.0563), and the broken variants are derived by overrides: `g2_spin1_chain_rubric_bug` (reference uses lambda_- instead of 2 sinh K; true answer fails its rubric) and `g1_coupled_oscillators_task_missing` (coupling term removed from the prompt; rubric unchanged). Solver: `finish` is checked on the host with `ast` only (function name + parameters, never executed); Run A gets setup + challenge question only (no checkpoints); Run B gives each item up to `solver_max_turns`, continues after a missed item, and the oracle shows numbers / the expression / for function items the reference values at the test inputs / for sets the list. Prompts: `solver_system.md`, `solver_whole.md`, `solver_checkpoint.md` (+ `_problem.md`, `_answer.md` includes) via `physforge.prompts.render` (StrictUndefined). Added `pipeline/artifacts.py` (atomic writes, run/round paths, trajectory JSONL = meta line + one line per message, JSON/YAML challenge loading) and `physforge solve` (S3+S4 on one challenge; refuses the local backend because solver code is untrusted). Note: the sound golden set does not exercise `hard`/`unsolved` live (DeepSeek Flash solved all three); those branches are covered by unit tests, and G4 + the broken variants are for Phase 5. 312 tests pass; ruff + mypy clean.

---

## Phase 5 — S5 attribution + S6 repair (validated on the broken golden challenges)

- [x] *(as `attributor_system.md` + `attributor_task.md`)* `prompts/attributor.md`: adapted from WorkGenesis D.6 for physics:
  - Inputs: task prompt, relevant sections of the anchor paper (the parts of the PaperIndex that are cited), rubric, reference solution, both solver trajectories, unsatisfied items
  - Per item: restate the requirement → find the first wrong step in the solver trajectory → check the corresponding reference-solution step (including its paper citation) → check whether the prompt is missing a condition / ambiguous → assign labels + evidence + tie-break
  - Shared-cause merging: when several failed items trace back to the same earliest error, set `root_cause_item_id` and count it as one defect
  - Classify only, never repair
- [x] Attributor tools: `code_exec` (re-run reference-solution code, recompute); `probe_original_setting`: run the solver's method (code extracted from its trajectory) on the paper's original setting and compare with the paper's number — reproducing the paper makes an Agent label less likely, failing makes it more likely (result written to `probe_result`)
- [x] `stages/s5_attribute.py`: fresh-context call; schema validation + consistency validation (each evidence locator must resolve in its material, e.g. the trajectory step number exists, the reference-solution step id exists); retry on failure
- [x] *(as `repair_system.md` + `repair_task.md`)* `prompts/repair.md` + `stages/s6_repair.py` (run by the constructor model):
  - Rubric defect: fix the wrong reference-solution step → regenerate the standard answer → re-run the reference-solution code and `PaperConsistencyCheck` in the sandbox
  - Task defect: change only the prompt; **automatically diff the standard answers; any change means an invalid repair, retry**
  - Anchors are immutable (in code: anchors are read-only in the repair input, and the output schema contains no anchors)
  - Write `repair.json` (what changed, and which defect it addresses)
- [x] *(S6 writes `round_<k+1>/challenge.json`; the loop itself is Phase 9; the eval harness re-renders once)* The repaired challenge returns to S3 for re-rendering (fresh context), round + 1

**Acceptance (the most important evaluation of the whole system)**:
- On the 9 broken variants: `rubric_bug` → primary label Rubric, `task_missing` → primary label Task, `agent_hard` *(as `agent_error`)* → Agent; at least 7/9 correct (record the confusion matrix in `docs/attribution_eval.md`)
- After repairing `task_missing`, standard answers are unchanged; after repairing `rubric_bug`, the standard answer equals the correct value
- Unit tests: invalid Task repairs (that change answers) are blocked; shared-cause merging logic

Status: done on `configs/dev.yaml`. **Still open before pilot runs:** repeat the eval on `default.yaml` (Opus 5.5 attributor/constructor; solvers now set provisionally, see Phase 9): `uv run python -m tests.eval_attribution -c configs/default.yaml`.

Completion notes:
- 2026-12-01: Done. Live eval on `dev.yaml` (Sonnet 5.5 attributor/constructor, DeepSeek Flash solver, Docker sandbox): **9/9 primary labels correct** (3 Agent, 3 Rubric, 3 Task; confusion matrix in `docs/attribution_eval.md`), all 6 repairs pass their checks (Task: standard answers unchanged; Rubric: the true answers pass the repaired rubric), and every repaired challenge was fully satisfied when re-rendered in round 1; $0.90 total, $0.02–0.20 per variant. Harness: `tests/eval_attribution.py` (S3 → S4 → S5 → S6 → check repair → re-render), dry-run in `tests/test_eval_attribution.py` with scripted clients. Deviations: the 9 broken variants are 3 `rubric_bug` + 3 `task_missing` + 3 `agent_error` (sound challenge + recorded trajectories with one injected solver mistake) instead of `agent_hard`; G4 stays as the separate agent_hard challenge. `g2_spin1_chain_task_missing` also uses recorded trajectories: every number in g2 is 1, so a live solver defaults the omitted J to 1 (= the rubric's assumption) and the defect never fires (first run: "no failure"); missing conditions that work live have no natural default (g1: kappa = 3/2, g3: N = 10^6) — a rule for S2 static checks later. Bug found by the first run and fixed: `litellm.Timeout` subclasses openai's `APIConnectionError` (not litellm's) with status 408, so it was never retried and one hung request failed the stage; it is now retryable, and streams have a per-chunk idle timeout (`RoleConfig.stream_idle_timeout_s`, default 180 s → `StreamStalled`, retried) instead of waiting out the 900 s request timeout. 398 tests pass; ruff + mypy clean.

---

## Phase 6 — Paper sources + lineage memory

- [x] `sources/arxiv.py`: search by category + keywords (`arxiv` package) with rate limiting; download the e-print source tarball; compute SHA-256; cache in `data/cache/arxiv/`
- [x] `sources/latex.py`: find the main tex file, expand `\input/\include`, strip comments; parse the section tree, equation environments, `\label`s, and numbering (per-section/global counters, handle `align`/`eqnarray`/`\nonumber`); output a `PaperIndex` + LLM-friendly flattened text (equation numbers annotated next to equations)
- [x] *(pdftotext only; no Marker)* `sources/pdf.py`: fallback when no source exists (`pdftotext`/Marker); equation numbers in the `PaperIndex` best effort, marked `source_type=pdf`
- [x] `memory/lineage.py` (SQLite): tables `anchors_used` (base arxiv_id, version, sha256, request_id, challenge_id, resulting quality, timestamp), `scenarios` (challenge_id, short scenario summary, problem types), `rejections` (reason); interface `is_used(arxiv_id|sha256)`, `recent_scenarios(subfield, k)`, `record(...)`
- [x] Citation checker `sources/citations.py`: given `Citation(section, eq_label/eq_number)`, check that it exists in the `PaperIndex` (used by S2 static validation)

**Acceptance**:
- 5 real quant-ph / stat-mech papers (cached as fixtures) parse successfully; manual spot-check that equation numbers match the PDF
- Lineage dedup: different versions of the same paper count as the same anchor

Completion notes:
- 2026-12-01: Done. 6 real papers cached as fixtures (`tests/fixtures/papers/`, text-only `source.tar.gz` + `expected.yaml`; rebuild with `uv run python -m tests.fixtures.papers.build`): quant-ph 2412.08724v2 (revtex4-2), 1003.1248v1 (revtex4, `\be`/`\bea` shortcuts), quant-ph/9709029v2 (LaTeX 2.09, old-style id); stat-mech 2604.16992v1 (revtex4-1, "III B 1" sections, subequations), 2310.11350v2 (SciPost, subequations + `subnumcases`), 2602.23209v1 (shortcuts defined in a local `.sty`, `\input`), plus PDF-only 2511.00451v2 (stored pdftotext output). Verification: for all 6, the set of equation numbers from the LaTeX parse equals the set recovered independently from the PDF (19–261 equations per paper), and 2–3 labelled equations per paper were compared by hand with the PDF text / a rendered page (`spot_checks` in each `expected.yaml`). Issues the real papers exposed and the parser now handles: `subnumcases`/`numcases` (cases package), shortcut macros and numbering settings inside local `.sty`/`.cls` files, headings containing `\ref`, and macOS `/var` → `/private/var` paths. Design: e-prints are untrusted — tar members go through the `data` filter, only text files are written, download and extracted size are capped, nothing is executed; downloads are version-pinned (bare id → latest version first); SHA-256 is over the bytes as downloaded. `ParsedPaper` (new schema) holds the index, flattened text (every numbered row gets `\tag{N}`; `\eqref`/`\ref`/`\cref` to known labels become printed numbers), section spans, preamble macro definitions and warnings. Section numbers are stored as printed (revtex `II A 1`, appendix `A`; other classes `2.1.1`, `A.1`); equation numbers likewise (`12`, `3b`, `A1`, `A.1`, `S2`). PDF fallback: `(N)` tokens at column gaps/line ends filtered to consecutive runs, parents of `Na`/`Nb` dropped, headings accepted only when they continue the numbering sequence; it recovered every LaTeX equation number on the papers above. Citation checker accepts notation variants (`Sec. III.B.1`, a title, a section label; `Eq. (12)`) but requires existence, label/number agreement, and that a cited equation lies in the cited section (or a subsection); on PDF-sourced papers missing sections/numbers are `unverifiable`, labels are errors. Lineage: `is_used` matches base arXiv id (all versions), SHA-256 or source URL; also `record_anchor`/`set_quality`/`record_scenario`/`record_rejection`/`was_rejected`. Withdrawn papers (e.g. 1409.2127v3) have metadata but a 404 e-print → `ArxivError` (S1 should reject them). New: `sources/paper.py` (`load_paper` LaTeX → PDF fallback, `LoadedPaper.to_anchor`, `crosscheck_numbers`), `sources:` config section, CLI `physforge paper fetch <id> [--crosscheck] [-o DIR]`. 505 tests pass (+1 live test that hits arXiv, free); ruff + mypy clean.

---

## Phase 7 — S1 anchor discovery

- [x] *(as `anchor_discovery_system.md` + `anchor_discovery_task.md`)* `prompts/anchor_discovery.md`: structured after WorkGenesis D.1 (task, subfield description, lineage memory, tools, per-check judgments, metadata format, report failure honestly)
- [x] Constructor tools: `arxiv_search` *(OpenAlex backend by default)*, `arxiv_fetch` (download + parse → returns abstract, table of contents, equation count), `read_section`, `code_exec`
- [x] Six checks (deterministic + LLM mix, each recorded as pass/fail + reason):
  1. **subfield fit**: arXiv primary category in the target categories + LLM judgment
  2. **parseable format**: LaTeX source parses and equation numbers can be extracted (otherwise PDF fallback, downgraded)
  3. **substance**: substantive derivations (threshold on numbered equations; not a review/erratum/conference abstract)
  4. **veracity**: published (has journal-ref / DOI) or credible authors and citations; not withdrawn
  5. **novelty**: arxiv_id/sha256 not in lineage; not a repeat of recent scenario summaries
  6. **solvability**: the constructor names a specific result in the paper that can be reproduced in the sandbox with graduate-level physics + numerical/symbolic computation, and sketches how
- [x] *(record of rejected candidates + search log in `anchors/discovery.json`; search via OpenAlex, see notes)* `stages/s1_anchors.py`: search ↔ judge loop, up to `max_search_attempts`; writes `anchors/<id>/checks.json` plus `rejected_candidates` and `search_log`

**Acceptance**: Live: 3 runs per subfield, each finding an anchor that passes all checks for < $2; human review finds checks.json reasonable; the second run does not pick the first run's paper.

Completion notes:
- 2026-12-02: **Done.** Live acceptance on `default.yaml` (Opus 5.5 constructor, Docker sandbox, OpenAlex search): 6/6 runs found an anchor passing all six checks, $0.15–0.35 each ($1.40 total, target < $2), 2–3 attempts and 7–11 turns each; all 6 anchors distinct and none repeats an earlier run's paper (shared eval lineage DB `runs/anchor_eval/lineage.db`, not `data/lineage.db`). quant-ph: 2412.03354 (quantum van der Pol steady state, PRA), 2305.03436 (non-equilibrium quantum thermometry, PRA), 2011.02148 (hidden TRS, PRX Quantum); stat-mech: 2304.09348 (cost of resetting, J. Phys. A), 2502.03225 (nested resetting), 2307.06770 (PASEP with a defect, PRE). Every solvability target was reproduced numerically by the constructor in the sandbox before judging (e.g. Eq. (72) of 2307.06770 against a direct Markov-generator steady state); I checked the dev run's target (2506.13397 Eq. (23)) against the parsed text. Full per-check record for review: `docs/anchor_eval.md`. Search-source change: the arXiv Atom API (`export.arxiv.org`) answered 403 to this machine's IP for hours (CDN-level, every query and User-Agent; the run's first request was already refused, so our traffic did not trigger it; `arxiv.org/abs` and `arxiv.org/src` e-prints kept working). S1 therefore searches OpenAlex (`sources/openalex.py`, `filter=indexed_in:arxiv`, optional `$OPENALEX_API_KEY`, no personal data sent) behind a `PaperSearch` interface (`anchors.search_backend: openalex | arxiv`); OpenAlex hits carry no arXiv category, so they show topic/venue/citation hints and the primary category comes from arXiv at fetch. Metadata falls back to parsing the `arxiv.org/abs` page (`parse_abs_page`; cross-checked field by field against the Atom metadata of 4 Phase 6 fixtures) after one refused Atom call, and the session then stops trying the API. OpenAlex citation counts are stored in `CandidateFacts.cited_by_count` and shown to the constructor. Observations for later: no candidate was rejected in any run (the constructor pre-filters from search results, so `rejected_candidates` is empty and the `search_log` is the audit trail); the novelty judgment had no scenarios to compare against yet (S2 records them); 2502.03225 has no journal-ref on arXiv but OpenAlex lists a PRL version — the veracity code half could also accept an OpenAlex venue. 567 tests pass; ruff + mypy clean.
- 2026-12-01 (implementation): Six checks split into code halves (`stages/anchor_checks.py`: primary category; LaTeX parse with equation numbers, PDF downgraded; equation/page thresholds + erratum/comment/review patterns; withdrawn / journal-ref / DOI; lineage by base id, SHA-256, URL + exclusions; the solvability citation must resolve in the `PaperIndex`) and constructor judgments given through `judge_candidate`; a check passes only if every applicable half passes (a judgment can never override a code failure); each result records `basis` (`code` / `llm` / `code+llm`). Thresholds in the new `anchors:` config section. `finish(outcome=anchor|no_anchor, reason)` ends the loop (one finish tool, no loop changes); `anchor` is refused unless that candidate passed all six. Each `arxiv_search`/`arxiv_fetch` uses one of `pipeline.max_search_attempts`; refusing an already-used/excluded paper is free and never downloads it. Outputs: `anchors/discovery.json` (outcome, selected record, `rejected_candidates` with per-check results and stage `fetch`/`judge`/`not_judged`/`not_selected`, `search_log`; also written with `outcome=error` before an exception propagates), trajectory, and for the anchor `<id>/{source/, parsed.json, checks.json, anchor.json}`. The anchor is recorded in lineage at S1 time (so a later request cannot pick it); judged/fetch rejections go to `rejections` (stage `s1`) and are shown to later searches. `load_discovery` for resume. CLI `physforge discover --subfield X [--lineage DB] [--no-record]`. The live run exposed one design flaw, fixed: an arXiv outage was treated as a search failure/candidate rejection (the agent burnt 7 attempts and a false rejection was logged). Now 403/429/5xx/network errors raise `ArxivUnavailable`, are retried with `sources.unavailable_backoff_s` ([30, 120] s; the `arxiv` package's own retries cut from 3 to 1), then fail S1 as `outcome=error` (infrastructure), never `no_anchor`.

---

## Phase 8 — S2 challenge construction

- [x] *(as `construct_system.md` + `construct_task.md`)* `prompts/construct.md`:
  - First choose the problem type (one of three or a combination) and state "how it is checked against the paper":
    - modified_result: change one condition (parameter, geometry, dimension, noise model, boundary condition); check = with the condition changed back, the answer reduces to the paper's result
    - method_on_system: apply the paper's method to a concrete system the paper did not treat; check = applied to the paper's own example, the method gives the paper's result
    - omitted_steps: ask for an intermediate quantity or special case the paper skips; check = the filled-in steps lead to the result the paper prints
  - Generate TaskPrompt, Rubric, ReferenceSolution (each step with section/equation citations and assumptions), and PaperConsistencyCheck code together
  - The setup must spell out conventions (units, signs, normalization) and state everything needed beyond standard graduate physics
  - Avoid yes/no; 2–4 checkpoints (intermediate step / simplified version / special case)
  - Best-effort second method: for items that can be recomputed by an independent method (analytic vs numeric, a different representation, limit checks), write the cross-check code
- [x] `stages/s2_construct.py` runs **static validation** after generation (all must pass before S3; otherwise send the errors back to the constructor to revise, counted against the budget):
  - Schema valid; answer templates map one-to-one to rubric items
  - Reference-solution code runs in the sandbox and its output matches the rubric's standard answers
  - `PaperConsistencyCheck` runs and passes in the sandbox (agrees with the paper's value)
  - Every citation exists in the `PaperIndex`
  - Cross-check code (if any) agrees → `cross_checked=true`
  - The TaskPrompt does not leak standard answers (string/number leak check)
- [x] S6 repairs reuse the same static validation *(`repair(..., anchor_paper=...)`)*

**Acceptance**: Live: for the anchors from Phase 7, construct 2 challenges per subfield, all passing static validation; human spot-check of problem-type choice and completeness of conventions.

Status: live acceptance passed (4/4 challenges pass static validation); **human spot-check pending** — review `docs/construct_eval.md` (full task prompts, rubrics, reference steps, consistency checks).

Completion notes:
- 2026-12-02: Done (pending the human spot-check). Live on `default.yaml` (Opus 5.5 constructor, Docker sandbox), one challenge from each of 4 Phase 7 anchors: all 4 passed static validation on the first submission, $0.56–0.97 each ($3.04 total), 4 graded items each, 2–3 items per challenge cross-checked by an independent method (exact master-equation / Markov-generator numerics, brute-force time optimisation, quadrature). Types: 3 modified_result, 1 modified_result + omitted_steps (k-photon loss in the quantum van der Pol oscillator; spin-echo thermometry; resetting with drift; long-chain scaling of nested resetting). Claude's preliminary physics review found no errors: e.g. the van der Pol critical distribution p(n) ∝ exp(-eta n^k/kappa) reduces at k=2 to the paper's N_a, Var and F_g, and the nested-resetting cp3 constant c = 2/sqrt(pi) equals the slope of the final Phi(u) at u=0. A dev run (Sonnet 5.5, $0.36) was refused once for three real mis-citations (equation cited in the wrong section) and fixed them. Design: the constructor sees the anchor's full parsed text (with `\tag{N}` numbers, prompt-cached, capped at `construction.max_paper_chars`), contents, macros, S1's solvability claim and recent lineage scenarios; tools `read_section` (shared with S1, `stages/paper_reader.py`), `code_exec`, `submit_challenge` (no ids/anchor fields: set in code). Static validation (`pipeline/validation.py`, also used by S6 with `anchor_paper`): schema + templates ↔ rubric, checkpoint count, the prompt must not refer to the paper (`Eq. (12)`, "the paper", arXiv, Ref.), at least one cited step, reference `answer_code` passes the rubric in a fresh sandbox, consistency check passes, cross-checks pass, citations exist in the `PaperIndex`, no answer leak, and the final answer must not be printed verbatim in the paper (recall vs derivation). Cross-checks are a new optional `ReferenceSolution.cross_checks` list (item, method, code); only passing ones set `cross_checked`, so a Rubric repair re-runs them and the flag never goes stale; the model's own `cross_checked` claims are reset. Outputs: `round_0/challenge.json`, `construction.json` (types, rationales, scenario, attempts with every refusal, outcome; written on failure too), trajectory; lineage gets the scenario summary and the anchor row's `challenge_id` (`LineageDB.assign_challenge`). Config section `construction:` (named so because `construct` clashes with pydantic's `BaseModel.construct`). CLI `physforge construct <run_dir>`; eval `tests/eval_construct.py`. Observations: the spin-echo challenge asks the same kind of quantity (saturated heat per shot at strong coupling) as the dev challenge on the same anchor — scenario memory steers the modification but not the question type; nested-resetting cp1 is a single instance of cp2 (redundant but harmless). 585 tests pass; ruff + mypy clean.

---

## Phase 9 — End-to-end orchestrator

- [x] `pipeline/state.py`: per-challenge state machine (`ANCHORED → CONSTRUCTED → RENDERED → SCORED → ATTRIBUTED → REPAIRED → ... → FINAL`), each transition written to disk; `resume` continues from the last completed state
- [x] `pipeline/orchestrator.py`:
  - S1 → S2 → [S3 → S4 → (all satisfied → accept) | S5 → (only Agent left → unverified candidate) | S6 → back to S3], at most 3 rounds
  - Rubric/Task defects still present after 3 rounds → rejected; reissue the same request **once** with a new anchor (`reissue_count`)
  - Unverified candidate → strong_solver re-runs the failed items (Run A + Run B) → pass: validated + `rescued_by_strong_solver=true`; otherwise unverified
  - Validated also requires "reference solution agrees with the paper" (PaperConsistencyCheck passes)
  - Write to lineage memory (anchor, scenario summary, outcome, rejection reason)
  - Write `final.json` and copy it to `pools/<quality>/`
  - Budget: any `BudgetExceeded` → rejected(reason=budget), written to disk
- [x] CLI: `physforge run --subfield ... --n ...`, `physforge resume <rid>`, `physforge status <rid>`

**Acceptance**:
- Mock end-to-end tests cover every branch: pass on first try, pass after repair, only Agent left → rescue succeeds, only Agent left → unverified, rejected after 3 rounds → reissue, budget exceeded, killed mid-run then resumed
- Live: `physforge run --subfield quant-ph --n 1` runs to completion at < $20 per challenge

Completion notes:
- 2026-12-02: Done. Mock end-to-end tests cover every branch (`tests/pipeline/test_orchestrator.py`, 10 tests: pass on first try, pass after repair, only Agent → rescued, only Agent → unverified, rejected after 3 rounds → reissue with a new anchor, budget exceeded, killed mid-run then resumed, plus no anchor and construction failure → reissue); S1 runs for real against the offline arXiv fake, S4/labels/pools/lineage/resume are real, S2/S5/S6 are deterministic fakes. Live on `dev.yaml` (Sonnet 5.5 + DeepSeek Flash, Docker): `physforge run --subfield quant-ph --n 1` ran S1 → S2 → S3 → S4 to `validated, solved` in round 0 for **$0.46** (target < $20) in ~10 min (8 of them the solver's two runs); the S5/S6/rescue paths are covered live only by the Phase 5 eval so far. Decisions: one request builds at most one challenge; `max_rounds: 3` = at most 3 rendered rounds (0–2), defects attributed in the last round → rejected; any rejection except budget reissues once (`<rid>-re1`), excluding every earlier anchor in the chain (passed to S1's `exclude`); a budget rejection never reissues; S1 finding no anchor ends the request (`no_anchor`, no reissue); rescue = the strong solver's full Run A + Run B in `round_k/rescue/`, validated iff it satisfies every item still unsatisfied (difficulty stays the solver's); finalization re-runs the paper-consistency check in a fresh sandbox (failing → rejected). Budget: one tracker per request (S1 + its challenge), restored from `llm_calls.jsonl` on resume (`BudgetTracker.restore`), so a crash/resume cannot spend the cap twice. Each stage re-reads its inputs from disk; the orchestrator itself writes `round_k/challenge.json` and `attribution.json`, so resume never depends on stage helpers. S5/S6 now get the cited anchor sections as paper material (`materials.paper_context_for`) and S6 validates against the anchor paper. `state.json` per request (stage, round, status, anchor, challenge, labels, parent/child, history). `dev.yaml` now writes to `runs/dev`, `runs/dev/pools`, `data/dev/lineage.db` (shared arXiv cache), so dev challenges never enter the pilot pools or lineage. Observation: the live challenge (strong-coupling heat in qubit thermometry, again from 2305.03436 since the dev lineage DB is new) was solved by DeepSeek Flash in Run A — the setup spelled out much of the method; difficulty is a Phase 10 concern. 596 tests pass; ruff + mypy clean.
- 2026-12-02: `default.yaml` solvers set provisionally (only Anthropic + DeepSeek keys exist): solver `deepseek/deepseek-flash` (effort high), strong_solver `deepseek/deepseek-v4-pro` (effort max), with DeepSeek price overrides; sandbox backend `docker` until an `E2B_API_KEY` is set. Revisit before the pilot's final runs.

---

## Phase 10 — Pilot run + review report + export

- [x] `report/`: `physforge report runs/<rid>` generates a single HTML/Markdown review page: the challenge (rendered LaTeX), rubric, reference solution (with paper citations linking to arXiv), per-round solver summaries and scores, attribution and repair records, cost
- [x] First inspect the schema of the CritPt HF dataset (`CritPt-Benchmark/CritPt`), then write `export/critpt.py`: export CritPt-style JSONL / HF dataset from the pools (a public version without hidden reference solutions + an internal version with them)
- [x] Pilot: ~3 requests each for `quant-ph` and `stat-mech`
- [x] *(draft; human spot-check table to fill)* Write `docs/pilot_report.md`: yield, quality/difficulty distribution, Rubric/Task defects per round (compared with WorkGenesis's 1.66/0.92 → 0), average cost, issues found in human spot-checks, next improvements

**Acceptance**: at least 1–2 validated challenges per subfield; human review confirms the physics is correct, answers are auto-gradable, and citations are accurate.

Status: everything built and the pilot ran; **acceptance pending the human review** (fill the spot-check table in `docs/pilot_report.md` from the review pages `runs/<request_id>/report.html`). The count part is met: 3 validated challenges per subfield (needed 1–2).

Completion notes:
- 2026-12-03 (pending human review): Pilot on `default.yaml` (Opus 5.5 constructor/attributor, provisional DeepSeek Flash/V4 Pro solvers, Docker): 6 requests → **6 validated** (3 quant-ph, 3 stat-mech), 5 `solved` + 1 `hard`, 0 rescued, 0 reissues; **$9.19 total, $1.53 per challenge**; median 26 min per request. Every challenge passed S2 validation on its first submission. Main finding: the challenges are too easy for the solver — fully specified models plus numeric answers at fixed parameters let the solver compute instead of derive (Run A 9–36 turns, all but one solved); the one `hard` challenge asks for a singularity's subleading constant as a function of a parameter. So S5/S6 never ran and the WorkGenesis defect comparison (1.66/0.92 → 0) is not meaningful yet (round 0: 0.00/0.00). Next: raise difficulty at construction time (brute-force-resistant answer types + a solver probe that sends "solved in Run A" drafts back), a stronger probe solver, problem-type steering, one lineage DB (two pilot anchors were reused from the evals by design). Bug found and fixed: a solver turn hitting `max_tokens` crashed the request (`LLMTruncatedError`); `run_agent(stop_on_truncation=True)` now ends that solver run without a submission (test first), and the stopped request was resumed with `physforge resume`. Built: `physforge report <run>` (single HTML page, MathJax; citations resolved against the paper index with the cited equation shown; aligned equations wrapped; checked in the browser — renders with 0 MathJax errors), `physforge export` (CritPt schema checked against the public `CritPt-Benchmark/CritPt` dataset: 70 `main` rows, answers withheld; we export one row per graded item, `checkpoint` rows as an extension; `public.jsonl` withholds answers exactly like CritPt and names no source paper, `internal.jsonl` has runnable `answer()` code, the standard answer, the grading spec and metadata; JSONL + dataset card since pyarrow is not installed; `exports/` git-ignored), `physforge summary` (yield, labels, defects per round, cost, time). 615 tests pass; ruff + mypy clean.

---

## Phase 10b — Harder challenges: difficulty guidance + construction-time probe

Pilot finding (Phase 10): 5/6 challenges were solved in Run A because fully specified models with numeric answers at fixed parameters let the solver compute instead of derive, so S5/S6 never ran.

- [x] Constructor prompt: a "Difficulty" section — brute-force-resistant final answers (closed forms over parameters; asymptotic coefficients, subleading constants, exponents, thresholds; `function` test inputs in regimes where direct numerics fail), do not hand over the method, and hard must not mean ambiguous, obscure or huge
- [x] Difficulty probe in S2 (`construction.probe`): after a submission passes static validation, the probe solver (`roles.solver` by default) runs Run A once on its `SolverView` in a fresh context; graded in a fresh sandbox. Solved → the constructor gets the solver's approach (its submitted code, turns, sandbox runs, last message) and must harden the challenge (same anchor, still checked against the paper), up to `max_hardening_rounds`; then `if_still_solved: accept | reject`
- [x] Every probe recorded in `construction.json` (`probes`, `hardening_rounds`, `probe_solved`) with its trajectory in `challenge_<cid>/probe_<k>.trajectory.jsonl`; probe cost counts against the request budget; S3 still renders the accepted challenge independently
- [x] Wired into the orchestrator and `physforge construct`; enabled in `default.yaml` / `dev.yaml`
- [x] Re-run the pilot (3 + 3) and compare the share of `hard`/`unsolved` and the Rubric/Task defects per round with Phase 10

**Acceptance**: unit tests cover probe failed → accepted, probe solved → hardening feedback → accepted, still solved after the last round → accepted (flagged) or rejected per config, probe disabled → unchanged behaviour, isolation (the probe solver gets only the `SolverView`); the re-run pilot has a clearly higher share of `hard`/`unsolved` than Phase 10's 1/6.

Status: done — acceptance met (hard/unsolved 3/6 vs 1/6); details in `docs/pilot_report.md` (Phase 10b section) and `docs/pilot2_summary.md`.

Completion notes:
- 2026-12-03 (code done, re-run pending): `construct_system.md` gets a Difficulty section (brute-force-resistant answers, method not handed over, hard ≠ ambiguous/obscure/huge; mentions the probe when on). `stages/difficulty_probe.py`: `probe_challenge` runs the probe solver's Run A on `challenge.solver_view()` (fresh conversation and sandbox, the solver gets nothing else) and grades `final` with S4's `grade_item` in a fresh sandbox; `hardening_feedback` renders `construct_harden.md` (the solver's model, turns, sandbox runs, first/last prose, submitted code; capped by `max_feedback_chars`). In S2 a probe-solved submission comes back to the constructor as a tool error in the same conversation (paper context and prompt cache kept), not counted as a refusal; `max_turns` grows by `extra_turns_per_round` per allowed hardening round. Decisions: probe = `roles.solver` by default (what S3 measures; `strong_solver` possible), 2 hardening rounds, `if_still_solved: accept` (keeps yield; the label records it as `probe_solved`); S3 still renders the accepted challenge independently (no reuse of the probe run, so the difficulty label is not selected on the same sample). `ConstructionRecord` gains `probes`, `hardening_rounds`, `probe_solved`; `physforge summary` reports probed/hardened/still-solved and a per-request probe trail; `physforge construct --probe/--no-probe`. S4's `_grade_one` → public `grade_item`. Enabled in `default.yaml` and `dev.yaml`. Tests: `tests/stages/test_difficulty_probe.py` (8), an orchestrator wiring test, a summary test.
- 2026-12-04 (pilot re-run, partial): the Anthropic credit ran out after 1 of 6 requests. The finished one (quant-ph, 2305.03436) shows the loop working — probe solved v1 (9 turns) and v2 (15 turns), the constructor hardened to the coefficient of the second fractional-power correction in a strong-coupling asymptotic expansion — but v3 "passed" only because the probe run was truncated (no submission), and S3's Run A then solved it: validated, solved, $4.07 (constructor $3.50). Fix (tests first): a probe without a submission is inconclusive and retried (`retries_without_submission: 1`); `ProbeRecord.submitted`; summary/CLI show "no submission". Two requests (`quant-ph-20261204T031823-dd9f` at S2, `stat-mech-20261204T032512-3b37` at S1) are resumable; 1 quant-ph + 2 stat-mech still to start.
- 2026-12-04 (done): pilot re-run finished (5 requests resumed/started after the credit top-up, `physforge resume` for the two stopped ones). Run A solved 3/6 (Phase 10: 5/6); difficulty solved 3, hard 2, unsolved 1; quality 5 validated (1 rescued) + 1 unverified; S5 ran for the first time (2 challenges, all Agent labels, 0 Rubric/Task defects, so S6 still untested on natural defects); 4/6 challenges hardened (7 rounds); probe agreed with S3 Run A on 4/6 (2 false negatives, one pre-fix). Cost $4.63 per validated challenge (was $1.53), median 147 min per request (was 26). Follow-ups: majority-of-two probe, spot-check the unverified f21f (strong solver also missed cp2/cp3 with different values: possible Task ambiguity), frontier probe/solver now that OpenAI/Gemini keys exist.

---

## Phase 11 — Later (schedule after the pilot)

- [ ] `StirrupSolverBackend`: first read the Stirrup source to confirm how multi-turn message injection and history export work, implement `SolverBackend`, and compare with the native backend on the golden challenges
- [ ] Support PhD theses / non-arXiv sources (web_search + web_fetch, following WorkGenesis's SerpAPI setup)
- [ ] Concurrency (asyncio parallel challenges, sandbox pool) and batched resume
- [ ] More subfields (hep-th, gr-qc, astro-ph, flu-dyn, …) — only `configs/subfields.yaml` + possibly subfield-specific prompt hints change
- [ ] SFT/RL export formats (messages JSONL; prompt + verifier)
- [ ] A systematic evaluation set for attribution quality (larger set of broken golden variants)
