"""Base rates for the drafter's self-prediction.

The drafter predicted `accept` 12 times in the first 50-case backfill and was never right.
Instead of letting it guess how its drafts fare, the prompt carries what actually happened
to this user's drafts over the last 90 days, from the decision log:

- accept: the draft was sent as it was;
- edit for style: edited, and the judge called it a style / tone gap;
- rewrite for missing context: edited, and the judge called it a missing-context gap.

Edits with no verdict (the human only touched recipients or subject) and respond / ignore
decisions are not outcomes of the draft's text and are left out. With fewer than
`MIN_DECISIONS` usable decisions the shares are noise, so a neutral prior is used instead.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
    `is_prior` marks the neutral fallback used when the log is too thin."""

    accept: float
    style_tone: float
    missing_context: float
    n: int = 0
    window_days: int = WINDOW_DAYS
    is_prior: bool = False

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


def neutral_prior(n: int = 0) -> BaseRates:
    return BaseRates(NEUTRAL, NEUTRAL, NEUTRAL, n=n, is_prior=True)


def compute_base_rates(
    conn: psycopg.Connection,
    account_id: UUID,
    *,
    now: datetime | None = None,
    window_days: int = WINDOW_DAYS,
    min_decisions: int = MIN_DECISIONS,
) -> BaseRates:
    """Outcome shares over decisions on drafts in this account's threads, last `window_days`."""
    since = (now or datetime.now(UTC)) - timedelta(days=window_days)
    rows = conn.execute(
        """
        select d.label, d.edit_category, count(*)
        from decisions d
        join drafts dr on dr.id = d.draft_id
        join threads t on t.id = dr.thread_id
        where t.account_id = %s
          and d.created_at >= %s
          and (d.label = 'accept' or (d.label = 'edit'
               and d.edit_category in ('style_tone', 'missing_context')))
        group by d.label, d.edit_category
        """,
        (account_id, since),
    ).fetchall()
    counts = {"accept": 0, "style_tone": 0, "missing_context": 0}
    for label, category, n in rows:
        counts["accept" if label == "accept" else category] += int(n)
    total = sum(counts.values())
    if total < min_decisions:
        return neutral_prior(total)
    return BaseRates(
        accept=counts["accept"] / total,
        style_tone=counts["style_tone"] / total,
        missing_context=counts["missing_context"] / total,
        n=total,
        window_days=window_days,
    )
