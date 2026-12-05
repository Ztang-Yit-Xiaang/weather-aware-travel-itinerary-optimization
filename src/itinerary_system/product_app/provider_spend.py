"""A rolling weekly cap on paid model spend, kept in the product state root.

The hosted service persists the state root in PostgreSQL, so the ledger survives
restarts. Each model call is checked before it is sent and charged afterwards from
the token usage the provider reports. Each call reserves a conservative amount
while it is in flight, so concurrent calls cannot all pass the same check; the
reservation is released once the actual cost is recorded.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from .persistence import LocalStateLayout

SCHEMA_VERSION = "openai-spend-v1"
WEEK_SECONDS = 7 * 24 * 3600
# Token rates of the default Copilot model, as used for the recorded live evidence.
INPUT_USD_PER_MILLION = Decimal("0.75")
CACHED_INPUT_USD_PER_MILLION = Decimal("0.075")
OUTPUT_USD_PER_MILLION = Decimal("4.50")
# Held per in-flight call: well above one Copilot call (the recorded live call cost USD 0.0066).
RESERVATION_USD = Decimal("0.10")


class SpendLimitReached(RuntimeError):
    """The cap for the current window is used up; no new paid call may start."""


def usage_cost(usage: Any) -> Decimal:
    """USD for one response's reported usage (uncached input, cached input, output)."""

    def number(owner: Any, name: str) -> int:
        value = getattr(owner, name, None) if not isinstance(owner, dict) else owner.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0

    input_tokens = number(usage, "input_tokens")
    details = (
        getattr(usage, "input_tokens_details", None)
        if not isinstance(usage, dict)
        else usage.get("input_tokens_details")
    )
    cached = min(number(details, "cached_tokens"), input_tokens) if details is not None else 0
    output_tokens = number(usage, "output_tokens")
    cost = (
        Decimal(input_tokens - cached) * INPUT_USD_PER_MILLION
        + Decimal(cached) * CACHED_INPUT_USD_PER_MILLION
        + Decimal(output_tokens) * OUTPUT_USD_PER_MILLION
    ) / Decimal(1_000_000)
    return cost.quantize(Decimal("0.000001"))


class WeeklySpendBudget:
    """Paid spend over the last seven days, capped at ``limit_usd``."""

    def __init__(
        self,
        path: Path,
        *,
        limit_usd: Decimal,
        window_seconds: int = WEEK_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(limit_usd, Decimal) or not limit_usd > 0:
            raise ValueError("spend_limit_invalid")
        self.path = path
        self.limit_usd = limit_usd
        self.window_seconds = window_seconds
        self.clock = clock
        self._lock = threading.Lock()
        self._reserved = Decimal(0)

    def _entries(self, now: float) -> list[list[Any]]:
        if not self.path.exists():
            return []
        record = json.loads(self.path.read_text(encoding="utf-8"))
        entries = record.get("entries") if isinstance(record, dict) else None
        if not isinstance(entries, list) or record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("spend_ledger_invalid")
        return [entry for entry in entries if now - float(entry[0]) < self.window_seconds]

    def spent_usd(self) -> Decimal:
        with self._lock:
            return sum((Decimal(entry[1]) for entry in self._entries(self.clock())), Decimal(0))

    def ensure_available(self) -> None:
        if self.spent_usd() >= self.limit_usd:
            raise SpendLimitReached("weekly_spend_limit_reached")

    def reserve(self) -> Decimal:
        """Hold room for one call, or refuse when spent plus held amounts reach the cap."""
        with self._lock:
            spent = sum((Decimal(entry[1]) for entry in self._entries(self.clock())), Decimal(0))
            if spent + self._reserved >= self.limit_usd:
                raise SpendLimitReached("weekly_spend_limit_reached")
            self._reserved += RESERVATION_USD
            return RESERVATION_USD

    def release(self, amount: Decimal) -> None:
        with self._lock:
            self._reserved = max(Decimal(0), self._reserved - amount)

    def record(self, usage: Any) -> Decimal:
        cost = usage_cost(usage)
        if cost <= 0:
            return cost
        with self._lock:
            now = self.clock()
            entries = [*self._entries(now), [now, str(cost)]]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            LocalStateLayout._atomic_json_write(self.path, {"schema_version": SCHEMA_VERSION, "entries": entries})
        return cost


class BudgetedClient:
    """Wraps an OpenAI client so every ``responses.parse`` call is checked and charged."""

    def __init__(self, client: Any, budget: WeeklySpendBudget, on_limit: Callable[[], Exception]) -> None:
        self._client = client
        self._budget = budget
        self._on_limit = on_limit
        self.responses = self

    async def parse(self, **kwargs: Any) -> Any:
        try:
            held = self._budget.reserve()
        except SpendLimitReached:
            raise self._on_limit() from None
        try:
            response = await self._client.responses.parse(**kwargs)
            usage = getattr(response, "usage", None)
            if usage is not None:
                self._budget.record(usage)
            return response
        finally:
            self._budget.release(held)
