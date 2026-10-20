"""Score decisions by what happened next, not by whether the user approved.

`decision_outcomes` joins decisions to their drafts and outcomes; `outcome_summary`
answers questions like "do accepted drafts get replies more often than edited ones".
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import psycopg
from psycopg.rows import dict_row

from relay.triage.context import account_id_for


def decision_outcomes(
    conn: psycopg.Connection, account_email: str | None = None
) -> list[dict[str, Any]]:
    """One row per decision with its draft's metadata and the outcome kinds recorded."""
    account_id = account_id_for(conn, account_email) if account_email else None
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select d.id as decision_id, d.draft_id, dr.thread_id,
                   d.label, d.edit_category, d.source,
                   d.created_at as decision_created_at,
                   dr.predicted_decision, dr.model, dr.prompt_version,
                   coalesce(
                       (select array_agg(distinct o.kind order by o.kind)
                        from outcomes o where o.draft_id = d.draft_id),
                       '{}'
                   ) as kinds
            from decisions d
            join drafts dr on dr.id = d.draft_id
            join threads t on t.id = dr.thread_id
            where (%(account_id)s::uuid is null or t.account_id = %(account_id)s::uuid)
            order by d.created_at, d.id
            """,
            {"account_id": account_id},
        )
        return [dict(r) for r in cur.fetchall()]


def reply_rates(rows: list[dict[str, Any]], key: str) -> dict[str, tuple[int, int]]:
    """{group: (replied, linked)} over accept/edit decisions that have any outcome.

    Decisions with no outcome row yet (unlinked or still pending) are left out of
    the denominator, so a young log does not look like a wall of non-replies.
    """
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["label"] not in ("accept", "edit") or not r["kinds"]:
            continue
        group = r.get(key) or "(none)"
        groups[group][1] += 1
        if "replied" in r["kinds"]:
            groups[group][0] += 1
    return {g: (v[0], v[1]) for g, v in sorted(groups.items())}


def _section(title: str, rates: dict[str, tuple[int, int]]) -> list[str]:
    lines = [title]
    if not rates:
        lines.append("  (no linked outcomes yet)")
    for group, (replied, n) in rates.items():
        lines.append(f"  {group:<24} {replied:>3}/{n:<3} replied  {replied / n:>6.1%}")
    return lines


def outcome_summary(rows: list[dict[str, Any]]) -> str:
    """Reply rate by decision label, edit category and prompt version."""
    edited = [r for r in rows if r["label"] == "edit"]
    lines = [
        *_section("Reply rate by decision (accept vs edit):", reply_rates(rows, "label")),
        "",
        *_section("Reply rate by edit category:", reply_rates(edited, "edit_category")),
        "",
        *_section("Reply rate by prompt version:", reply_rates(rows, "prompt_version")),
    ]
    return "\n".join(lines)
