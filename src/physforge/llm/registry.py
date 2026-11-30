"""Role -> client, from config. The only place a role's model and parameters are resolved."""

from __future__ import annotations

from typing import Literal

from physforge.config import Config
from physforge.llm.base import LLMClient
from physforge.llm.budget import BudgetTracker
from physforge.llm.call_log import CallLogger

Role = Literal["constructor", "solver", "attributor", "strong_solver"]
ROLES: tuple[Role, ...] = ("constructor", "solver", "attributor", "strong_solver")


def client_for_role(
    cfg: Config,
    role: Role,
    *,
    budget: BudgetTracker | None = None,
    call_log: CallLogger | None = None,
) -> LLMClient:
    from physforge.llm.litellm_client import LiteLLMClient  # keeps litellm import lazy

    role_cfg = getattr(cfg.roles, role)
    return LiteLLMClient(
        role,
        role_cfg,
        price=cfg.budget.price_overrides.get(role_cfg.model),
        budget=budget,
        call_log=call_log,
    )
