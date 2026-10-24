"""Token usage and cost, per model, for the calls this process makes.

`_StructuredModel._parse` records every successful response's `usage` into `LEDGER`.
A replay runs inside `LEDGER.track()` and reports what it spent, so a model comparison
can show cost per draft beside the scores.

Prices are USD per million tokens as (input, output, cache read). Cache writes are billed
at 1.25x the input price. A model that is not in the table has no cost (`None`), and is
named in `unknown_models` rather than silently priced at zero.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

PRICES_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
CACHE_WRITE_MULTIPLIER = 1.25
_FIELDS = ("calls", "input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens")


def _tokens(usage: Any, name: str) -> int:
    value = getattr(usage, name, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def price_for(counters: dict[str, int], prices: tuple[float, float, float]) -> float:
    price_in, price_out, price_cache_read = prices
    return (
        counters["input_tokens"] * price_in
        + counters["output_tokens"] * price_out
        + counters["cache_write_tokens"] * price_in * CACHE_WRITE_MULTIPLIER
        + counters["cache_read_tokens"] * price_cache_read
    ) / 1_000_000


class UsageLedger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, dict[str, int]] = {}

    def record(self, model: str, usage: Any) -> None:
        """Add one call. Never raises: a response with no usable usage is skipped."""
        try:
            if usage is None:
                return
            counts = {
                "input_tokens": _tokens(usage, "input_tokens"),
                "output_tokens": _tokens(usage, "output_tokens"),
                "cache_write_tokens": _tokens(usage, "cache_creation_input_tokens"),
                "cache_read_tokens": _tokens(usage, "cache_read_input_tokens"),
            }
            with self._lock:
                row = self._models.setdefault(str(model), dict.fromkeys(_FIELDS, 0))
                row["calls"] += 1
                for key, value in counts.items():
                    row[key] += value
        except Exception:  # accounting must never break a draft
            return

    def reset(self) -> None:
        with self._lock:
            self._models.clear()

    @contextmanager
    def track(self) -> Iterator[UsageLedger]:
        """Reset on entry and yield the ledger; read `snapshot()` inside or after the block."""
        self.reset()
        yield self

    def models(self) -> list[str]:
        with self._lock:
            return list(self._models)

    def counters(self, model: str) -> dict[str, int]:
        with self._lock:
            return dict(self._models.get(model, dict.fromkeys(_FIELDS, 0)))

    def cost(self, model: str) -> float | None:
        """USD spent on `model`, or None when it is not in the price table."""
        prices = PRICES_PER_MTOK.get(model)
        if prices is None:
            return None
        return price_for(self.counters(model), prices)

    def total_cost(self) -> float:
        """Sum over models with a known price; see `has_unknown`."""
        return sum(c for m in self.models() if (c := self.cost(m)) is not None)

    @property
    def has_unknown(self) -> bool:
        return bool(self.unknown_models())

    def unknown_models(self) -> list[str]:
        return sorted(m for m in self.models() if m not in PRICES_PER_MTOK)

    def snapshot(self) -> dict[str, Any]:
        """JSON-serialisable: per-model counters and cost, plus totals."""
        models = {m: {**self.counters(m), "cost": self.cost(m)} for m in sorted(self.models())}
        return {
            "models": models,
            "total_cost": self.total_cost(),
            "calls": sum(row["calls"] for row in models.values()),
            "unknown_models": self.unknown_models(),
            "has_unknown": self.has_unknown,
        }


LEDGER = UsageLedger()
