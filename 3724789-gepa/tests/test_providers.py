import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import dspy
import pytest
from dspy.clients import execution
from dspy.clients.backend_selection import select_backend
from dspy.clients.engines.lm15_engine import LM15Engine
from dspy.clients.requests import build_request
from dspy._vendor.lm15.providers.openai_chat import OpenAIChatLM
from dspy.lm15 import Message, Response, Usage
from dspy.utils.exceptions import LMProviderError

from src import config
from src.budget import Budget, BudgetExceeded
from src.config import DEEPSEEK, QWEN, MAX_TOTAL_BUDGET_USD, build_lm, model_token_cost, reservation_token_cost


@pytest.fixture(autouse=True)
def fake_credentials(monkeypatch):
    monkeypatch.setattr(config, "load_env", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-openrouter")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)


@pytest.mark.parametrize("model, max_tokens, routing", [
    (QWEN, 2048, {"max_price": {"prompt": 0.065, "completion": 0.26}}),
    (DEEPSEEK, 1536, {"max_price": {"prompt": 0.10, "completion": 0.30}}),
])
def test_provider_routing(model, max_tokens, routing):
    key, url = "sk-test-openrouter", "https://openrouter.ai/api/v1"
    lm = build_lm(model, temperature=0.0)
    try:
        assert lm.model == f"openai/{model}"
        assert lm.kwargs["api_base"] == url
        assert lm.kwargs["api_key"] == key
        assert lm.model_type == "chat"
        assert lm.num_retries == 0
        assert not lm.cache
        assert "extra_body" not in lm.kwargs
        assert lm.kwargs["reasoning"] == {"enabled": False}
        request = build_request(lm, "Offline sample")
        assert request.config.max_tokens == max_tokens
        assert request.config.reasoning.effort == "off"
        assert select_backend(lm, {}, request=request).native
        assert request.config.extensions["provider"] == routing
        adapter = OpenAIChatLM(api_key=key, base_url=url)
        assert adapter._payload(replace(request, model=model), False)["provider"] == routing
        assert key not in json.dumps(lm.dump_state())
    finally:
        lm.close()


@pytest.mark.parametrize("model, variable, wrong_url", [
    (QWEN, "OPENROUTER_BASE_URL", "https://api.openai.com/v1"),
    (DEEPSEEK, "OPENROUTER_BASE_URL", "https://api.openai.com/v1"),
])
def test_reject_wrong_provider(model, variable, wrong_url, monkeypatch):
    monkeypatch.setenv(variable, wrong_url)
    with pytest.raises(ValueError, match="must use"):
        build_lm(model)


@pytest.mark.parametrize("budgeted", [False, True])
@pytest.mark.parametrize("name", ["api_base", "base_url"])
@pytest.mark.parametrize("model, wrong_url", [
    (QWEN, "https://api.openai.com/v1"),
    (DEEPSEEK, "https://api.openai.com/v1"),
])
def test_reject_call_and_copy_provider_overrides(model, wrong_url, name, budgeted, monkeypatch):
    def unexpected_execution(*args, **kwargs):
        pytest.fail("Invalid endpoint reached provider execution")

    monkeypatch.setattr(execution, "execute", unexpected_execution)
    monkeypatch.setattr(execution, "aexecute", unexpected_execution)
    budget = Budget() if budgeted else None
    lm = build_lm(model, budget=budget)
    options = {name: wrong_url}
    try:
        with pytest.raises(ValueError, match="must use"):
            lm("Hello", **options)
        with pytest.raises(ValueError, match="must use"):
            asyncio.run(lm.acall("Hello", **options))
        with pytest.raises(ValueError, match="must use"):
            lm.copy(**options)
        if budget is not None:
            assert budget.spent == budget.reserved == 0
    finally:
        lm.close()


def test_partial_multi_generation_failure_charges_reservation(monkeypatch):
    reservations = []
    budget = Budget()

    def complete(engine, request):
        reservations.append(budget.reserved)
        if len(reservations) == 2:
            raise LMProviderError("Provider rejected request", status=400)
        return Response(id=None, model=request.model, message=Message.assistant("42"),
                        finish_reason="stop", usage=Usage(input_tokens=100, output_tokens=100))

    monkeypatch.setattr(LM15Engine, "complete", complete)
    lm = build_lm(QWEN, budget=budget)
    try:
        with pytest.raises(LMProviderError) as exc:
            lm("Hello", n=2)
        assert exc.value.status == 400
        assert len(reservations) == 2
        assert not lm.history
        assert budget.reserved == 0
        assert budget.spent == reservations[0] > 0
        usage = budget.snapshot()["model_breakdown"][QWEN]
        assert usage["calls"] == usage["unknown_usage_calls"] == 2
        assert usage["budget_charged_usd"] == budget.spent
    finally:
        lm.close()


def test_prices_and_provider_ledger(monkeypatch):
    def fake_call(lm, prompt, **options):
        lm.update_history({"usage": {"prompt_tokens": 1000, "completion_tokens": 500}})
        return ["42"]

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = Budget()
    qwen = build_lm(QWEN, budget=budget)
    deepseek = build_lm(DEEPSEEK, budget=budget)
    try:
        assert qwen("Test") == ["42"]
        assert deepseek("Test") == ["42"]
        assert deepseek("Test more") == ["42"]
    finally:
        qwen.close()
        deepseek.close()
    assert QWEN == "qwen/qwen3.5-flash-02-23"
    assert model_token_cost(QWEN, 1_000_000, 1_000_000) == 0.325
    assert model_token_cost(DEEPSEEK, 1_000_000, 1_000_000) == 0.149
    assert reservation_token_cost(DEEPSEEK, 1_000_000, 1_000_000) == 0.40
    assert reservation_token_cost(QWEN, 1_000_000, 1_000_000) == 0.325
    snapshot = budget.snapshot()
    for model, count, cost in (
        (QWEN, 1, 0.000195), (DEEPSEEK, 2, 0.000168)
    ):
        usage = snapshot["model_breakdown"][model]
        assert usage["calls"] == count
        assert usage["prompt_tokens"] == 1000 * count
        assert usage["completion_tokens"] == 500 * count
        assert usage["total_tokens"] == 1500 * count
        assert usage["cost_usd"] == pytest.approx(cost)
    assert set(snapshot["provider_breakdown"]) == {"openrouter"}
    combined = snapshot["provider_breakdown"]["openrouter"]
    assert combined["calls"] == 3
    assert combined["cost_usd"] == pytest.approx(0.000363)
    assert snapshot["spent_usd"] == pytest.approx(0.000363)
    assert snapshot["reserved_usd"] == 0


def test_shared_guard_blocks_before_provider_call(monkeypatch):
    calls = []

    def fake_call(lm, prompt, **options):
        calls.append(lm.model)
        lm.update_history({"usage": {"prompt_tokens": 100, "completion_tokens": 100}})
        return ["42"]

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = Budget(spent=0.89948)
    deepseek = build_lm(DEEPSEEK, budget=budget)
    qwen = build_lm(QWEN, budget=budget)
    try:
        assert deepseek("short") == ["42"]
        with pytest.raises(BudgetExceeded):
            qwen("short")
    finally:
        qwen.close()
        deepseek.close()
    assert calls == [f"openai/{DEEPSEEK}"]
    assert budget.spent <= MAX_TOTAL_BUDGET_USD == 0.90
    assert budget.reserved == 0
    with pytest.raises(ValueError):
        Budget(0.90001)


def test_dynamic_reported_cost_can_exceed_reservation(monkeypatch):
    def fake_call(lm, prompt, **options):
        assert lm.budget.reserved < 0.00042
        lm.update_history({"usage": {"prompt_tokens": 200, "completion_tokens": 1024,
                                    "cost": 0.00042}})
        return ["42"]

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = Budget(spent=0.00278)
    lm = build_lm(DEEPSEEK, max_tokens=1024, budget=budget)
    try:
        assert lm("short") == ["42"]
        budget.check()
        assert lm("short") == ["42"]
    finally:
        lm.close()
    assert budget.spent == pytest.approx(0.00362)
    assert budget.reserved == 0
    assert budget.snapshot()["provider_breakdown"]["openrouter"]["cost_usd"] == 0.00084


def test_settlement_blocks_on_total_budget_breach():
    budget = Budget(spent=0.899)
    budget.reserve(0.0004, DEEPSEEK)
    budget.reserve(0.0005, QWEN)
    with pytest.raises(BudgetExceeded):
        budget.settle(0.0004, 0.0006, DEEPSEEK)
    assert budget.spent == 0.8996
    assert budget.reserved == 0.0005
    with pytest.raises(BudgetExceeded):
        budget.reserve(0.00001, DEEPSEEK)
    budget.settle(0.0005, 0.0003, QWEN)
    assert budget.spent == 0.8999
    assert budget.reserved == 0
    with pytest.raises(BudgetExceeded):
        budget.check()


def test_settlement_records_actual_spend_above_limit():
    snapshots = []
    budget = Budget(spent=0.8999, on_change=snapshots.append)
    budget.reserve(0.0001, DEEPSEEK)
    with pytest.raises(BudgetExceeded):
        budget.settle(0.0001, 0.0002, DEEPSEEK)
    assert budget.spent == 0.9001
    assert budget.reserved == 0
    assert snapshots[-1]["spent_usd"] == 0.9001


def test_async_calls_use_the_same_guard(monkeypatch):
    def fake_call(lm, prompt, **options):
        lm.update_history({"usage": {"prompt_tokens": 100, "completion_tokens": 100}})
        return ["42"]

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = Budget(spent=0.898)
    lm = build_lm(QWEN, budget=budget)
    try:
        assert asyncio.run(lm.acall("Test")) == ["42"]
        assert budget.spent == 0.8980325
        assert budget.snapshot()["provider_breakdown"]["openrouter"]["calls"] == 1
    finally:
        lm.close()


def test_interrupted_reservation_recovered():
    snapshots = []
    budget = Budget(on_change=snapshots.append)
    budget.reserve(0.02, QWEN)
    budget.reserve(0.01, DEEPSEEK)
    budget.settle(0.01, 0.005, DEEPSEEK, usage={"prompt_tokens": 1000, "completion_tokens": 500},
                  cost=0.005)
    recovered = Budget(state=snapshots[-1])
    assert recovered.spent == 0.025
    assert recovered.reserved == 0
    assert recovered.snapshot()["model_breakdown"][QWEN]["unknown_usage_calls"] == 1
    assert recovered.snapshot()["model_breakdown"][QWEN]["budget_charged_usd"] == 0.02
    assert recovered.snapshot()["provider_breakdown"]["openrouter"]["budget_charged_usd"] == 0.025
    assert recovered.snapshot()["model_breakdown"][DEEPSEEK]["cost_usd"] == 0.005


def test_concurrent_reservations_cannot_overspend():
    budget = Budget(spent=0.89)

    def spend():
        try:
            budget.reserve(0.004, QWEN)
        except BudgetExceeded:
            return False
        budget.settle(0.004, 0.004, QWEN)
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(lambda _: spend(), range(8))) == 2
    assert budget.spent == 0.898
    assert budget.reserved == 0
