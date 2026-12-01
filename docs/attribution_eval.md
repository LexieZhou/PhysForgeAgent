# Attribution evaluation (Phase 5 acceptance)

Generated 2026-12-01 08:54 UTC by `tests/eval_attribution.py` with `configs/dev.yaml` solver = `deepseek/deepseek-flash`, attributor = `anthropic/claude-sonnet-5-5`, constructor = `anthropic/claude-sonnet-5-5`. Artifacts: `runs/eval-attribution-20261201T081439`.

**Primary label correct: 9/9** (9 variants produced a failure to attribute; target ≥ 7/9). Total cost $0.90.

## Confusion matrix (rows: expected, columns: predicted primary label)

| expected \ predicted | Agent | Rubric | Task | no failure | error |
|---|---|---|---|---|---|
| **Agent** | 3 | 0 | 0 | 0 | 0 |
| **Rubric** | 0 | 3 | 0 | 0 | 0 |
| **Task** | 0 | 0 | 3 | 0 | 0 |

## Per variant

| variant | expected | predicted | unsatisfied | labels | repair | round 1 unsatisfied | cost |
|---|---|---|---|---|---|---|---|
| `g2_spin1_chain_rubric_bug` | Rubric | ✅ Rubric | ['final'] | final: Rubric | ✅ standard answers now equal the true values: final | [] | $0.133 |
| `g1_coupled_oscillators_rubric_bug` | Rubric | ✅ Rubric | ['cp1'] | cp1: Rubric | ✅ standard answers now equal the true values: cp1, cp2, final | [] | $0.162 |
| `g3_trapped_bec_rubric_bug` | Rubric | ✅ Rubric | ['final'] | final: Rubric | ✅ standard answers now equal the true values: final | [] | $0.075 |
| `g1_coupled_oscillators_task_missing` | Task | ✅ Task | ['final'] | final: Task | ✅ prompt fixed, standard answers unchanged | [] | $0.177 |
| `g2_spin1_chain_task_missing` | Task | ✅ Task | ['cp2'] | cp2: Task | ✅ prompt fixed, standard answers unchanged | [] | $0.079 |
| `g3_trapped_bec_task_missing` | Task | ✅ Task | ['final'] | final: Task | ✅ prompt fixed, standard answers unchanged | [] | $0.200 |
| `g1_coupled_oscillators_agent_error` | Agent | ✅ Agent | ['cp1'] | cp1: Agent | — | — | $0.024 |
| `g2_spin1_chain_agent_error` | Agent | ✅ Agent | ['final'] | final: Agent | — | — | $0.026 |
| `g3_trapped_bec_agent_error` | Agent | ✅ Agent | ['final'] | final: Agent | — | — | $0.020 |

Notes: `agent_error` variants (and `g2_spin1_chain_task_missing`) use recorded trajectories; the other variants are rendered live, so a solver that happens to satisfy every item leaves nothing to attribute (`no failure`). The repair check for `task_missing` is that the standard answers are unchanged; for `rubric_bug`, that the sound base challenge's reference now passes the repaired rubric.
