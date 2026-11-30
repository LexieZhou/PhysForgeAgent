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
