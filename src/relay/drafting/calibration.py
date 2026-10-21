"""Base rates for the drafter's self-prediction.

The drafter predicted `accept` 12 times in the first 50-case backfill and was never right.
Instead of letting it guess how its drafts fare, the prompt carries what actually happened
to this user's drafts over the last 90 days, from the decision log:

- accept: the draft was sent as it was;
- edit for style: edited, and the judge called it a style / tone gap;
- rewrite for missing context: edited, and the judge called it a missing-context gap.

Edits with no verdict (the human only touched recipients or subject) and respond / ignore
decisions are not outcomes of the draft's text and are left out.

Only live `inbox` decisions are counted. Backfill decisions compare a draft with the reply
Atif really sent, so they are all edits (similarity never reaches the accept bar); counting
them would tell the drafter "accept 0%" and anchor it there. With fewer than `MIN_DECISIONS`
usable inbox decisions the shares are noise, so a neutral prior is used instead.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg

WINDOW_DAYS = 90
MIN_DECISIONS = 10
NEUTRAL = 1 / 3


@dataclass(frozen=True)
class BaseRates:
    """Shares of each outcome (they sum to 1). `n` is the usable decisions behind them;
    `is_prior` marks the neutral fallback used when the log is too thin. `n` and the shares
    only ever come from inbox decisions; `source_counts` records the usable decisions seen per
    source (`inbox`, `backfill`) so the trajectory shows what the rate was built from."""

    accept: float
    style_tone: float
    missing_context: float
    n: int = 0
    window_days: int = WINDOW_DAYS
    is_prior: bool = False
    source_counts: dict[str, int] = field(default_factory=lambda: {"inbox": 0, "backfill": 0})

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def line(self) -> str:
        def pct(v: float) -> str:
            return f"{round(v * 100)}%"

        shares = (
            f"accept {pct(self.accept)}, edit for style {pct(self.style_tone)}, "
            f"rewrite for missing context {pct(self.missing_context)}"
        )
        if self.is_prior:
            return (
                f"No usable history for this user yet ({self.n} decision(s) in the last "
                f"{self.window_days} days); neutral prior: {shares}."
            )
        return (
            f"Historically for this user: {shares} "
            f"(from {self.n} decisions in the last {self.window_days} days)."
        )


def neutral_prior(n: int = 0, source_counts: dict[str, int] | None = None) -> BaseRates:
    return BaseRates(
        NEUTRAL,
        NEUTRAL,
        NEUTRAL,
        n=n,
        is_prior=True,
        source_counts=dict(source_counts or {"inbox": n, "backfill": 0}),
    )


def compute_base_rates(
    conn: psycopg.Connection,
    account_id: UUID,
    *,
    now: datetime | None = None,
    window_days: int = WINDOW_DAYS,
    min_decisions: int = MIN_DECISIONS,
) -> BaseRates:
    """Outcome shares over inbox decisions on drafts in this account's threads, last
    `window_days`. Backfill decisions are tallied in `source_counts` but never in the rates."""
    since = (now or datetime.now(UTC)) - timedelta(days=window_days)
    rows = conn.execute(
        """
        select d.source, d.label, d.edit_category, count(*)
        from decisions d
        join drafts dr on dr.id = d.draft_id
        join threads t on t.id = dr.thread_id
        where t.account_id = %s
          and d.created_at >= %s
          and (d.label = 'accept' or (d.label = 'edit'
               and d.edit_category in ('style_tone', 'missing_context')))
        group by d.source, d.label, d.edit_category
        """,
        (account_id, since),
    ).fetchall()
    counts = {"accept": 0, "style_tone": 0, "missing_context": 0}
    source_counts = {"inbox": 0, "backfill": 0}
    for source, label, category, n in rows:
        source_counts[source] = source_counts.get(source, 0) + int(n)
        if source == "inbox":
            counts["accept" if label == "accept" else category] += int(n)
    total = sum(counts.values())
    if total < min_decisions:
        return neutral_prior(total, source_counts)
    return BaseRates(
        accept=counts["accept"] / total,
        style_tone=counts["style_tone"] / total,
        missing_context=counts["missing_context"] / total,
        n=total,
        window_days=window_days,
        source_counts=source_counts,
    )
