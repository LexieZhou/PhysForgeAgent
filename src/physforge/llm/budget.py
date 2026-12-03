"""Per-challenge spending cap.

The orchestrator creates one :class:`BudgetTracker` per challenge and passes it to every client
it builds for that challenge. ``check()`` runs before each call (refuse to start once the cap is
reached) and ``add()`` after it (the call already happened, so its cost always counts).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any


class BudgetExceeded(RuntimeError):
    def __init__(self, spent: float, cap: float) -> None:
        super().__init__(f"budget exceeded: spent ${spent:.4f} of ${cap:.2f}")
        self.spent = spent
        self.cap = cap


class BudgetTracker:
    def __init__(self, cap_usd: float) -> None:
        if cap_usd <= 0:
            raise ValueError("cap_usd must be positive")
        self.cap_usd = cap_usd
        self._by_role: defaultdict[str, float] = defaultdict(float)
        self._calls: defaultdict[str, int] = defaultdict(int)

    @property
    def spent(self) -> float:
        return sum(self._by_role.values())

    @property
    def remaining(self) -> float:
        return max(0.0, self.cap_usd - self.spent)

    def check(self) -> None:
        """Raise if the cap has already been reached."""
        if self.spent >= self.cap_usd:
            raise BudgetExceeded(self.spent, self.cap_usd)

    def add(self, cost_usd: float, *, role: str) -> None:
        """Record a finished call's cost; raise if that pushed spending over the cap."""
        if cost_usd < 0:
            raise ValueError("cost must be non-negative")
        self._by_role[role] += cost_usd
        self._calls[role] += 1
        if self.spent > self.cap_usd:
            raise BudgetExceeded(self.spent, self.cap_usd)

    def restore(self, cost_usd: float, *, role: str) -> None:
        """Count a call made before a resume (from ``llm_calls.jsonl``); never raises, so the
        next ``check()`` decides whether the cap is already reached."""
        if cost_usd < 0:
            raise ValueError("cost must be non-negative")
        self._by_role[role] += cost_usd
        self._calls[role] += 1

    def summary(self) -> dict[str, Any]:
        """JSON-ready breakdown for ``cost.json``."""
        return {
            "cap_usd": self.cap_usd,
            "spent_usd": round(self.spent, 6),
            "by_role": {
                role: {"cost_usd": round(cost, 6), "calls": self._calls[role]}
                for role, cost in sorted(self._by_role.items())
            },
        }
