"""The weekly cap on paid model spend shared by the owner and public-trial visitors."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from types import SimpleNamespace

import pytest

from itinerary_system.product_app.openai_copilot import OpenAICopilotAdapter, OpenAICopilotError
from itinerary_system.product_app.provider_spend import SpendLimitReached, WeeklySpendBudget, usage_cost


def _usage(input_tokens: int, output_tokens: int, cached: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


def test_cost_uses_uncached_cached_and_output_rates() -> None:
    # The recorded live E2E-1 run: 7490 input, 217 output tokens cost USD 0.006594.
    assert usage_cost(_usage(7490, 217)) == Decimal("0.006594")
    assert usage_cost(_usage(1_000_000, 0, cached=1_000_000)) == Decimal("0.075000")
    assert usage_cost({"input_tokens": 0, "output_tokens": 0}) == Decimal("0")


def test_cap_blocks_new_calls_and_old_spend_leaves_the_window(tmp_path) -> None:
    now = [1_000_000.0]
    budget = WeeklySpendBudget(tmp_path / "spend.json", limit_usd=Decimal("1"), clock=lambda: now[0])
    budget.ensure_available()
    budget.record(_usage(0, 200_000))  # USD 0.90
    budget.ensure_available()
    budget.record(_usage(0, 50_000))  # USD 0.225, now over the cap
    with pytest.raises(SpendLimitReached):
        budget.ensure_available()
    # A new instance reads the same ledger: the cap survives a restart.
    again = WeeklySpendBudget(tmp_path / "spend.json", limit_usd=Decimal("1"), clock=lambda: now[0])
    assert again.spent_usd() == Decimal("1.125000")
    now[0] += 7 * 24 * 3600 + 1
    again.ensure_available()
    assert again.spent_usd() == Decimal("0")


class _FakeResponses:
    def __init__(self) -> None:
        self.calls = 0

    async def parse(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(output=[], output_parsed=None, usage=_usage(0, 300_000))  # USD 1.35


def test_the_adapter_stops_paid_calls_once_the_week_is_spent(tmp_path) -> None:
    responses = _FakeResponses()
    budget = WeeklySpendBudget(tmp_path / "spend.json", limit_usd=Decimal("1"))
    adapter = OpenAICopilotAdapter(
        model="fake-model", api_key="unused", client=SimpleNamespace(responses=responses), spend_budget=budget
    )
    client = adapter._require_client()
    asyncio.run(client.responses.parse(model="fake-model"))
    assert responses.calls == 1 and budget.spent_usd() == Decimal("1.350000")
    with pytest.raises(OpenAICopilotError) as raised:
        asyncio.run(client.responses.parse(model="fake-model"))
    assert raised.value.code == "copilot_weekly_budget_reached" and raised.value.http_status == 429
    assert responses.calls == 1, "no call is sent once the cap is reached"


def test_concurrent_calls_cannot_all_pass_the_same_check(tmp_path) -> None:
    import asyncio

    started = []

    class SlowResponses:
        async def parse(self, **kwargs):
            started.append(kwargs)
            await asyncio.sleep(0.05)
            return SimpleNamespace(output=[], output_parsed=None, usage=_usage(0, 10_000))  # USD 0.045

    budget = WeeklySpendBudget(tmp_path / "spend.json", limit_usd=Decimal("0.25"))
    adapter = OpenAICopilotAdapter(
        model="fake-model", api_key="unused", client=SimpleNamespace(responses=SlowResponses()), spend_budget=budget
    )
    client = adapter._require_client()

    async def burst():
        return await asyncio.gather(*(client.responses.parse(model="m") for _ in range(10)), return_exceptions=True)

    results = asyncio.run(burst())
    refused = [r for r in results if isinstance(r, OpenAICopilotError)]
    # Each in-flight call holds USD 0.10, so at most three start against a USD 0.25 cap.
    assert len(started) <= 3 and len(refused) == 10 - len(started)
    assert budget.spent_usd() <= Decimal("0.25")
