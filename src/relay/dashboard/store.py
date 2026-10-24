"""Persist eval results (migration 0007). Aggregates only: never message text."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

KINDS = ("triage_eval", "replay", "calibration")


def insert_eval_run(
    conn: psycopg.Connection,
    kind: str,
    name: str,
    account_email: str | None,
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> UUID:
    """Append one eval run and return its id. `config` and `metrics` must be JSON-serialisable."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    row = conn.execute(
        """
        insert into eval_runs (kind, name, account_email, config, metrics)
        values (%s, %s, %s, %s, %s)
        returning id
        """,
        (kind, name, account_email, Jsonb(config), Jsonb(metrics)),
    ).fetchone()
    assert row is not None
    return row[0]
