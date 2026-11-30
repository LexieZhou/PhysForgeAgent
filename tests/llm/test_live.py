"""Live checks against real providers (costs money; run with ``uv run pytest -m live tests/llm``).

1. Smoke test per configured role: a 2-turn tool loop (exercises replaying the provider's
   assistant message) whose cost is recorded.
2. Claude-through-LiteLLM checks on the configured constructor model that decide whether a
   native Anthropic client is needed (plan.md Phase 3): thinking round-trip in a >=3-call tool
   loop, effort, prompt caching, structured output, and cost vs. the provider's price list.

Uses the active config (``$PHYSFORGE_CONFIG``), e.g. the cheap one:
    PHYSFORGE_CONFIG=configs/dev.yaml uv run pytest -m live tests/llm -s
Each test skips when the provider's API key is not set.
"""

from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from physforge.agent import Tool, ToolError, run_agent, structured_call
from physforge.config import RoleConfig, load_config
from physforge.llm import BudgetTracker, CallLogger
from physforge.llm.litellm_client import LiteLLMClient
from physforge.llm.registry import ROLES, Role, client_for_role
from physforge.schemas.run import Message, Usage
from tests.price_list import PRICE_LIST, hand_cost

pytestmark = pytest.mark.live
load_dotenv()

CFG = load_config()
KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}


def require_key(model: str) -> None:
    provider = model.split("/", 1)[0]
    env = KEY_ENV.get(provider)
    if env and not os.environ.get(env):
        pytest.skip(f"{env} not set")


def claude_role(**update: object) -> RoleConfig:
    role = CFG.roles.constructor
    if not role.is_claude:
        pytest.skip("constructor is not a Claude model")
    require_key(role.model)
    return role.model_copy(update=update)


def claude_client(tmp_path, **update: object) -> LiteLLMClient:
    role = claude_role(**update)
    return LiteLLMClient(
        "constructor",
        role,
        price=CFG.budget.price_overrides.get(role.model),
        budget=BudgetTracker(5.0),
        call_log=CallLogger(tmp_path / "llm_calls.jsonl"),
    )


class AddArgs(BaseModel):
    a: int
    b: int


class IntAnswer(BaseModel):
    value: int


async def _add(args: AddArgs) -> str:
    return str(args.a + args.b)


ADD = Tool("add", "Add two integers and return the sum.", AddArgs, _add)
FINISH_INT = Tool("finish", "Submit the final integer answer.", IntAnswer)


@pytest.mark.parametrize("role", ROLES)
async def test_smoke_each_role(role: Role, tmp_path):
    require_key(getattr(CFG.roles, role).model)
    budget = BudgetTracker(2.0)
    log = CallLogger(tmp_path / "llm_calls.jsonl")
    client = client_for_role(CFG, role, budget=budget, call_log=log)
    msgs = [
        Message(role="system", content="You are a careful assistant. Use the tools provided."),
        Message(
            role="user",
            content="Use the add tool to compute 1234 + 4321, then call finish with the result.",
        ),
    ]
    result = await run_agent(client, msgs, [ADD], finish_tool=FINISH_INT, max_turns=6)
    assert result.finished, result.final_text
    assert isinstance(result.finish_args, IntAnswer)
    assert result.finish_args.value == 5555
    assert result.turns >= 2
    records = log.read()
    assert len(records) == result.turns
    assert all(r.cost_usd > 0 and r.error is None for r in records)
    assert budget.spent == pytest.approx(sum(r.cost_usd for r in records))


# --- Claude-through-LiteLLM checks -------------------------------------------------------------

NATO = [
    "alfa",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliett",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whiskey",
    "xray",
    "yankee",
    "zulu",
]
RULE = (
    "the next key is NATO[value mod 26], where NATO = alfa, bravo, charlie, ..., zulu is the "
    "NATO alphabet indexed from 0"
)
# The next key must be computed from each result, so Claude reasons on the middle turns and
# those thinking blocks are replayed on the following requests.
CHAIN = {
    "alpha": f"value: 1234; {RULE}",
    NATO[1234 % 26]: f"value: 5678; {RULE}",
    NATO[5678 % 26]: "value: 2407; this is the last key",
}
CHAIN_KEYS = list(CHAIN)
CHAIN_SUM = 1234 + 5678 + 2407


class LookupArgs(BaseModel):
    key: str


async def test_1_thinking_round_trip_in_tool_loop(tmp_path):
    lookups: list[str] = []

    async def lookup(args: LookupArgs) -> str:
        lookups.append(args.key)
        if args.key not in CHAIN:
            raise ToolError(f"no such key {args.key!r}")
        return CHAIN[args.key]

    # High effort and a task that combines earlier tool results, so adaptive thinking engages
    # (at low/medium effort Claude may skip thinking on easy steps, leaving nothing to replay).
    client = claude_client(tmp_path, effort="high")
    msgs = [
        Message(role="system", content="You solve tasks with tools. Think before each step."),
        Message(
            role="user",
            content=(
                "Call lookup with key 'alpha'. Each result gives a value and a rule for the next "
                "key; look the keys up one at a time until a result says it is the last key. "
                "Then call finish with the sum of all the values you collected."
            ),
        ),
    ]
    tool = Tool("lookup", "Look up a key.", LookupArgs, lookup)
    result = await run_agent(client, msgs, [tool], finish_tool=FINISH_INT, max_turns=10)
    assert result.finished, result.final_text
    assert isinstance(result.finish_args, IntAnswer)
    assert result.finish_args.value == CHAIN_SUM  # needs every earlier tool result
    assert lookups[:3] == CHAIN_KEYS
    assistant = [m for m in result.messages if m.role == "assistant" and m.raw]
    # thinking produced before the last model call, i.e. replayed on at least one later request
    replayed = [b for m in assistant[:-1] for b in m.raw.get("thinking_blocks") or []]  # type: ignore[union-attr]
    print("thinking tokens:", result.usage.reasoning_tokens, "replayed blocks:", len(replayed))
    assert replayed, "no thinking on a middle turn, so the round-trip was not exercised"
    assert all(b.get("signature") for b in replayed if b.get("type") == "thinking")


EFFORT_PROMPT = (
    "How many positive integers below 10000 have digits that sum to 20? Reply with the number only."
)


async def test_2_effort_changes_thinking(tmp_path):
    """Effort steers how much Claude thinks. Total output is a poor signal: at low effort the
    model may skip thinking and reason in the visible answer instead, so compare thinking tokens.
    """
    outputs: dict[str, Usage] = {}
    for effort in ("low", "high"):
        client = claude_client(tmp_path, effort=effort)
        resp = await client.complete([Message(role="user", content=EFFORT_PROMPT)])
        outputs[effort] = resp.usage
    low, high = outputs["low"], outputs["high"]
    print(f"low: {low}\nhigh: {high}")
    assert high.reasoning_tokens > 0
    assert high.reasoning_tokens > 1.5 * low.reasoning_tokens


def _long_system_prompt() -> str:
    para = (
        "Reference material, section {i}: the transverse-field Ising chain H = -J sum_i "
        "sigma^z_i sigma^z_(i+1) - h sum_i sigma^x_i is solved by a Jordan-Wigner transformation "
        "to free fermions with dispersion e(k) = 2 sqrt(J^2 + h^2 - 2 J h cos k). "
    )
    return "".join(para.format(i=i) for i in range(160))  # ~8k tokens, above the cache minimum


async def test_3_prompt_caching_and_5_cost(tmp_path):
    client = claude_client(tmp_path, effort="low")
    msgs = [
        Message(role="system", content=_long_system_prompt(), cache=True),
        Message(role="user", content="In one sentence: what is the gap at J = h?"),
    ]
    first = await client.complete(msgs)
    second = await client.complete(msgs)
    print("first:", first.usage, "\nsecond:", second.usage)
    assert first.usage.cache_write_tokens + first.usage.cache_read_tokens > 0
    assert second.usage.cache_read_tokens > 0

    # Check 5: recorded cost == hand calculation from usage and the provider's price list.
    price = PRICE_LIST.get(client.model)
    if price is None:
        pytest.skip(f"no price-list entry for {client.model} in tests/price_list.py")
    for resp in (first, second):
        assert resp.usage.cost_usd == pytest.approx(hand_cost(resp.usage, price), rel=1e-9)
    # and LiteLLM's own (bundled) cost map agrees with the price list
    client.price = None
    third = await client.complete(msgs)
    assert third.usage.cost_usd == pytest.approx(hand_cost(third.usage, price), rel=1e-6)


class Gap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gap_formula: str
    gap_at_critical_point: float
    is_gapless_at_critical_point: bool


async def test_4_structured_output(tmp_path):
    client = claude_client(tmp_path, effort="low")
    msgs = [
        Message(
            role="user",
            content=(
                "For the transverse-field Ising chain with dispersion "
                "e(k) = 2 sqrt(J^2 + h^2 - 2 J h cos k), give the gap formula, its value at "
                "J = h = 1, and whether the chain is gapless there."
            ),
        )
    ]
    res = await structured_call(client, msgs, Gap, max_retries=CFG.pipeline.max_schema_retries)
    print(res.value, "attempts:", res.attempts)
    assert res.value.gap_at_critical_point == pytest.approx(0.0, abs=1e-9)
    assert res.value.is_gapless_at_critical_point
