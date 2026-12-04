# PhysForge pilot report (2026-12-03)

**Status: draft — human spot-check pending.** Phase 10's acceptance needs a human to confirm, per
challenge, that the physics is correct, the answers are auto-gradable and the citations are
accurate. Review pages: `runs/<request_id>/report.html` (one per request, listed below).

## Setup

- Config `configs/default.yaml`: constructor and attributor **Opus 5.5** (effort high); solver
  **DeepSeek V4.1 Flash** (effort high), strong solver **DeepSeek V4 Pro** (effort max) —
  provisional, the only non-Anthropic key available; Docker sandbox; $20 cap per request; at most
  3 rendered rounds, one reissue.
- 3 requests each for `quant-ph` and `stat-mech`, run serially with `physforge run`. Fresh pilot
  lineage DB (`data/lineage.db`), separate from the Phase 7/8 eval DB.
- Numbers below come from `physforge summary` (`docs/pilot_summary.md`).

## Results

| | |
|---|---|
| Requests | 6 (no reissues needed) |
| Validated challenges | **6 / 6** (3 quant-ph, 3 stat-mech); 0 unverified, 0 rejected |
| Difficulty (solver) | **5 solved, 1 hard, 0 unsolved** |
| Rescued by the strong solver | 0 (never needed) |
| Rubric / Task defects per challenge | round 0: **0.00 / 0.00** (6 challenges); no later rounds |
| Cost | **$9.19** total, **$1.53 per validated challenge** (constructor $8.01, solver $1.19) |
| Wall-clock | median 26 min per request, max 91 min |

| request | anchor | type | difficulty | final form | cross-checked items | S2 attempts | Run A turns | scenario |
|---|---|---|---|---|---|---|---|---|
| quant-ph-20261203T193243-1dc1 | 2409.17089v5 | modified_result | solved | function | 2/4 | 1 | 9 | GHZ-state distributed phase sensing with local depolarizing noise: fidelity threshold for a quantum advantage |
| quant-ph-20261203T194206-6a27 | 2506.13397v3 | modified_result | solved | set | 2/4 | 1 | 22 | d-level weakly decohering channel with a clock kick: interior minimum of the quantum capacity |
| quant-ph-20261203T195558-eda2 | 2204.02993v2 | modified_result | solved | set | 4/4 | 1 | 12 | Two qubits with unequal decay rates driven by two-mode squeezed light: optimal pump and Bell fidelity |
| stat-mech-20261203T201349-502d | 2304.09348v2 | modified_result | solved | function | 2/4 | 1 | 36 | Diffusion with drift, resetting and exponential cost: closed-form mean total cost |
| stat-mech-20261203T214448-c2b4 | 2409.16951v1 | modified_result | solved | function | 3/3 | 1 | 29 | Run-and-tumble particle in a harmonic trap starting outside the stationary support: mean first-passage time |
| stat-mech-20261203T230944-6e66 | 2501.18569v2 | modified_result | **hard** | function | 3/4 | 1 | 31 | Anisotropic square-lattice Ising model: amplitude A(r) and constant B(r) of the specific-heat log singularity |

Every challenge passed static validation on the first S2 submission. Export of the validated pool:
`exports/validated-20261203T234255/` (6 challenges → 23 CritPt-style rows: 6 `main`, 17
`checkpoint`; `public.jsonl` withholds answers, `internal.jsonl` keeps them).

## Findings

### 1. The challenges are too easy for the solver (main finding)

DeepSeek Flash solved 5 of 6 final answers on its own (Run A), and got every item right with the
checkpoints. It was not a giveaway — Run A took 9–36 turns and 7–35 sandbox runs — but the
challenges are solvable by **direct computation in the sandbox**:

- the prompts fully specify the model (Hamiltonian / master equation / stochastic process, all
  parameters), so the solver can simulate or integrate it numerically instead of deriving;
- most final answers are a number at fixed parameters or a function the solver can evaluate
  numerically; two ask for an optimum at fixed parameters, which brute-force optimisation finds;
- the one **hard** challenge asks for something brute force cannot reach: the subleading constant
  B(r) of a logarithmic singularity, as a function of the anisotropy. The solver failed it in
  Run A and passed only with the checkpoints' oracle carryover in Run B.

Consequences: no failures to attribute, so S5/S6 never ran in the pilot (they are tested on the
golden challenges, Phase 5: 9/9 labels on `dev.yaml`), and the **WorkGenesis comparison
(1.66 / 0.92 → 0) is not meaningful yet** — our 0.00 / 0.00 reflects easy challenges, not defect-
free construction.

### 2. A solver truncation crashed a request (fixed)

DeepSeek Flash hit its 32k-token output limit in one turn; the pipeline treated
`LLMTruncatedError` as fatal and stopped, so the next request never started. Fixed: the solver's
agent loop now ends that run with `stop_reason="truncated"` (no submission for the item, the
conversation stays valid), so a runaway turn is a solver failure like any other. The stopped
request was resumed with `physforge resume` and finished (budget restored from its call log).

### 3. Anchors were reused across lineage databases (by design, worth deciding)

Two pilot anchors (2304.09348, 2506.13397) had already been used by the Phase 7/8 evals, and the
stat-mech challenge repeats the eval's modification ("resetting with drift"). The pilot DB started
empty on purpose. For production, eval and pilot lineage should probably be merged, or eval
anchors imported into the production DB, so a paper is never built on twice.

### 4. Type diversity

All 6 challenges are `modified_result`. The constructor never chose `method_on_system` or
`omitted_steps` on its own (in the Phase 8 eval one of four combined omitted_steps).

## What worked

- End to end: 6/6 requests produced validated challenges with no human intervention; resume after
  a crash worked; cost ($1.53 per challenge) is well under the $20 cap.
- Static validation caught real errors during development (mis-cited equations, Phase 8 dev run);
  every pilot challenge cites the paper with resolvable citations and has 2–4 cross-checked items.
- The review page (`physforge report`) and the CritPt export (`physforge export`) work on the
  pilot output.

## Next improvements (proposed, in priority order)

1. **Raise difficulty at construction time.** Require final answers that resist brute force:
   closed forms over parameters, limits and asymptotics, scaling functions, constants of
   singularities. Add to the constructor prompt and, as a check, a cheap **brute-force probe**:
   run the solver (or a fixed numerical-simulation attempt) on the draft before accepting it, and
   send "solved in Run A" drafts back to be hardened. Track the share of `hard`/`unsolved`.
2. **Use a stronger probe solver for difficulty labels** (or report labels for both solvers), so
   "solved" means solved by a frontier model, as in CritPt.
3. **Steer problem types**: ask for `method_on_system` / `omitted_steps` when recent scenarios are
   all `modified_result`, and make the scenario memory compare the *kind of question*, not only
   the system.
4. **One lineage DB** for every run that produces kept challenges (or import eval anchors).
5. Then re-run the pilot and the WorkGenesis comparison once challenges fail often enough for
   S5/S6 to matter.

## Human spot-check (to fill in)

| request | physics correct | auto-gradable | citations accurate | notes |
|---|---|---|---|---|
| quant-ph-20261203T193243-1dc1 | | | | |
| quant-ph-20261203T194206-6a27 | | | | |
| quant-ph-20261203T195558-eda2 | | | | |
| stat-mech-20261203T201349-502d | | | | |
| stat-mech-20261203T214448-c2b4 | | | | |
| stat-mech-20261203T230944-6e66 | | | | |
