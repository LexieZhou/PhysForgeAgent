# PhysForge

Synthesizes CritPt-style research physics challenges from published arXiv papers: a task prompt with
2–4 checkpoints, an auto-gradable rubric, and a hidden reference solution that cites the paper.
Each challenge is checked by an independent solver and labeled for quality and difficulty.

- Design: [docs/design.pdf](docs/design.pdf)
- Plan and progress: [plan.md](plan.md)
- Conventions for contributors and agents: [CLAUDE.md](CLAUDE.md)

## Quick start

```bash
uv sync
cp .env.example .env      # fill in API keys
uv run physforge config   # validate and print the resolved config
uv run pytest
```

## Configs

| Config | Constructor / attributor | Solver / strong solver | Budget per challenge |
|---|---|---|---|
| `configs/default.yaml` (pilot) | Claude Opus 5.5 | placeholders (`openai/gpt-5.5`) — set before real runs | $20 |
| `configs/dev.yaml` (cheap, for debugging) | Claude Sonnet 5.5 | DeepSeek Flash / DeepSeek V4 Pro | $5 |

Pick one with `--config configs/dev.yaml` or `PHYSFORGE_CONFIG=configs/dev.yaml`. The dev config needs
`ANTHROPIC_API_KEY` and `DEEPSEEK_API_KEY` in `.env`. Live LLM checks with it:

```bash
PHYSFORGE_CONFIG=configs/dev.yaml uv run pytest -m live tests/llm -s
```

## Rendering a challenge

`physforge solve` runs the solver on one challenge (S3: Run A on the whole problem, Run B step by step
with the correct value of each step carried over) and grades both runs (S4):

```bash
uv run physforge solve tests/fixtures/golden/g2_spin1_chain.yaml -c configs/dev.yaml
```

Artifacts go to `runs/solve-<time>-<challenge_id>/` (solver view, both trajectories, scores, LLM call
log, cost). Hand-written golden challenges with known answers live in `tests/fixtures/golden/`.

## Sandboxes

All solver code, reference code and grading harness runs happen in a sandbox with **no network**.

| Backend | Isolation | Setup |
|---|---|---|
| `e2b` (default) | Cloud microVM; `allow_internet_access=False` denies all outbound traffic | `E2B_API_KEY` in `.env`, then `uv run physforge sandbox build --backend e2b` |
| `docker` | Non-root container, `network_mode=none`, all capabilities dropped, PID/CPU/memory limits | A Docker daemon (Docker Desktop, Colima, OrbStack), then `uv run physforge sandbox build --backend docker` |
| `local` | **None** except network (macOS `sandbox-exec`). Trusted code only: development and tests | Nothing; opt in with `allow_unsafe_local: true` or `--backend local` |

Both isolated backends install the same packages from `src/physforge/sandbox/image/requirements.txt`.

```bash
uv run physforge sandbox check --backend docker   # runs Python and confirms the network is blocked
uv run physforge grade challenge.json submission.py --backend docker
```
