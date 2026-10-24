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


DECISION_LABELS = ("accept", "edit", "respond", "ignore")
MODE_ORDER = ("ask-first", "not ask-first", "legacy")


def drafting_mode_counts(
    conn: psycopg.Connection, account_email: str | None = None
) -> dict[str, dict[str, int]]:
    """Live (source = 'inbox') decisions by label, per drafting mode.

    The mode is `drafts.trajectory->>'ask_first'`: 'ask-first' (true), 'not ask-first'
    (false), or 'legacy' for drafts written before the key existed.
    """
    account_id = account_id_for(conn, account_email) if account_email else None
    counts: dict[str, dict[str, int]] = {m: dict.fromkeys(DECISION_LABELS, 0) for m in MODE_ORDER}
    with conn.cursor() as cur:
        cur.execute(
            """
            select case dr.trajectory->>'ask_first'
                       when 'true' then 'ask-first'
                       when 'false' then 'not ask-first'
                       else 'legacy' end as mode,
                   d.label, count(*)
            from decisions d
            join drafts dr on dr.id = d.draft_id
            join threads t on t.id = dr.thread_id
            where d.source = 'inbox'
              and (%(account_id)s::uuid is null or t.account_id = %(account_id)s::uuid)
            group by 1, 2
            """,
            {"account_id": account_id},
        )
        for mode, label, n in cur.fetchall():
            if label in counts[mode]:
                counts[mode][label] = n
    return counts


def drafting_mode_summary(counts: dict[str, dict[str, int]]) -> str:
    """The "live decisions by drafting mode" block. Accept rate is accept / (accept + edit),
    as on the dashboard: a respond is a step toward a final answer, not a verdict on the
    draft, and ask-first cards are expected to show more of them."""
    lines = [
        "Live decisions by drafting mode (accept rate = accept / (accept + edit)):",
        f"  {'mode':<14} {'accept':>6} {'edit':>5} {'respond':>8} {'ignore':>7}  accept rate",
    ]
    for mode in MODE_ORDER:
        c = counts.get(mode, dict.fromkeys(DECISION_LABELS, 0))
        final = c["accept"] + c["edit"]
        rate = f"{c['accept'] / final:>6.1%}" if final else "   n/a"
        cells = f"{c['accept']:>6} {c['edit']:>5} {c['respond']:>8} {c['ignore']:>7}"
        lines.append(f"  {mode:<14} {cells}  {rate}")
    return "\n".join(lines)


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
