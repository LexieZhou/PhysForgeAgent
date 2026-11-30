"""Provider-agnostic LLM layer.

Import types from here; get a configured client with ``physforge.llm.registry.client_for_role``.
LiteLLM is imported only by ``physforge.llm.litellm_client``.
"""

from physforge.llm.base import (
    LENGTH,
    REFUSAL,
    STOP,
    TOOL_CALLS,
    BaseLLMClient,
    LLMClient,
    LLMError,
    LLMRefusalError,
    LLMResponse,
    LLMTruncatedError,
    ToolSpec,
)
from physforge.llm.budget import BudgetExceeded, BudgetTracker
from physforge.llm.call_log import CallLogger, CallRecord

__all__ = [
    "LENGTH",
    "REFUSAL",
    "STOP",
    "TOOL_CALLS",
    "BaseLLMClient",
    "BudgetExceeded",
    "BudgetTracker",
    "CallLogger",
    "CallRecord",
    "LLMClient",
    "LLMError",
    "LLMRefusalError",
    "LLMResponse",
    "LLMTruncatedError",
    "ToolSpec",
]
