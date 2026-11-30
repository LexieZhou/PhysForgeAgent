"""BudgetTracker, CallLogger, the shared client bookkeeping, mock replay and the registry."""

from __future__ import annotations

import pytest

from physforge.config import load_config
from physforge.llm import (
    BudgetExceeded,
    BudgetTracker,
    CallLogger,
    LLMClient,
    LLMRefusalError,
    LLMTruncatedError,
)
from physforge.llm.base import LENGTH, REFUSAL
from physforge.llm.litellm_client import LiteLLMClient
from physforge.llm.mock import MockLLMClient, RecordingClient, ScriptExhausted, mock_text
from physforge.llm.registry import ROLES, client_for_role
from physforge.schemas.run import Message

MSGS = [Message(role="user", content="hi")]


def test_budget_tracks_by_role_and_raises_over_cap():
    b = BudgetTracker(1.0)
    b.add(0.3, role="solver")
    b.add(0.5, role="constructor")
    b.check()
    assert b.remaining == pytest.approx(0.2)
    with pytest.raises(BudgetExceeded) as exc:
        b.add(0.3, role="solver")
    assert exc.value.spent == pytest.approx(1.1)
    with pytest.raises(BudgetExceeded):
        b.check()
    s = b.summary()
    assert s["by_role"]["solver"] == {"cost_usd": 0.6, "calls": 2}
    assert s["spent_usd"] == pytest.approx(1.1)


def test_budget_rejects_bad_values():
    with pytest.raises(ValueError):
        BudgetTracker(0)
    with pytest.raises(ValueError):
        BudgetTracker(1).add(-1, role="x")


async def test_client_checks_budget_before_calling():
    budget = BudgetTracker(0.5)
    budget.add(0.5, role="constructor")
    client = MockLLMClient([mock_text("x")], budget=budget)
    with pytest.raises(BudgetExceeded):
        await client.complete(MSGS)
    assert client.calls == []  # no call was made


async def test_call_log_records_success_and_failure(tmp_path):
    log = CallLogger(tmp_path / "run" / "llm_calls.jsonl")
    client = MockLLMClient(
        [mock_text("ok", cost=0.02), RuntimeError("network down")], role="solver", call_log=log
    )
    await client.complete(MSGS)
    with pytest.raises(RuntimeError):
        await client.complete(MSGS)
    ok, failed = log.read()
    assert (ok.role, ok.model, ok.stop_reason, ok.cost_usd) == (
        "solver",
        "mock-model",
        "stop",
        0.02,
    )
    assert ok.input_tokens == 10 and ok.output_tokens == 5
    assert failed.error == "RuntimeError: network down"
    raw = (tmp_path / "run" / "llm_calls.jsonl").read_text()
    assert '"content"' not in raw and '"ok"' not in raw  # prompts/outputs are never logged


@pytest.mark.parametrize(("stop", "exc"), [(REFUSAL, LLMRefusalError), (LENGTH, LLMTruncatedError)])
async def test_stop_reasons_become_errors(stop, exc):
    client = MockLLMClient([mock_text("", stop_reason=stop)])
    with pytest.raises(exc):
        await client.complete(MSGS)


async def test_empty_messages_rejected():
    with pytest.raises(ValueError):
        await MockLLMClient([]).complete([])


async def test_script_exhausted_is_loud():
    with pytest.raises(ScriptExhausted):
        await MockLLMClient([]).complete(MSGS)


async def test_record_and_replay(tmp_path):
    path = tmp_path / "rec.jsonl"
    recorder = RecordingClient(MockLLMClient([mock_text("one"), mock_text("two")]), path)
    await recorder.complete(MSGS)
    await recorder.complete(MSGS)
    replay = MockLLMClient.from_file(path)
    assert (await replay.complete(MSGS)).text == "one"
    assert (await replay.complete(MSGS)).text == "two"


def test_mock_satisfies_protocol():
    assert isinstance(MockLLMClient([]), LLMClient)


def test_registry_builds_each_role_from_config():
    cfg = load_config()
    budget = BudgetTracker(cfg.budget.max_usd_per_challenge)
    for role in ROLES:
        client = client_for_role(cfg, role, budget=budget)
        assert isinstance(client, LiteLLMClient)
        assert client.role == role
        assert client.model == getattr(cfg.roles, role).model
        assert client.budget is budget
    constructor = client_for_role(cfg, "constructor")
    assert isinstance(constructor, LiteLLMClient)
    assert constructor.price == cfg.budget.price_overrides[cfg.roles.constructor.model]
    assert constructor.cfg.use_streaming  # Claude roles stream by default
