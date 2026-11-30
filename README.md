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
