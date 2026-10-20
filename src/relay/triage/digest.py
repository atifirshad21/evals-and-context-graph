"""Making wrong skips visible.

A message triaged `ignore` or `notify` produces no feedback when it was wrong.
`skipped_digest` lists recent skips so the user can spot them, and
`detect_misses` logs a `TriageMiss` when the user replied by hand anyway.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg
import psycopg.errors

from relay import repo
from relay.models import TriageMiss
from relay.triage.context import account_id_for, not_draft_sql, not_reaction_sql

MISS_WINDOW_DAYS = 14

# Latest triage decision per message (the log is append-only, so a message can
# carry several; the newest one is the current verdict).
_LATEST_DECISION = """
    select distinct on (td.message_id)
        td.message_id, td.label, td.reason, td.created_at
    from triage_decisions td
    where td.account_id = %(account)s
    order by td.message_id, td.created_at desc, td.id desc
"""


def skipped_digest(
    conn: psycopg.Connection,
    account_email: str,
    days: int = 1,
    now: datetime | None = None,
) -> str:
    """Plain-text list of messages labeled ignore/notify in the last `days` days."""
    account_id = account_id_for(conn, account_email)
    since = (now or datetime.now(UTC)) - timedelta(days=days)
    rows = conn.execute(
        f"""
        select d.label, d.reason, m.sent_at, m.from_email, t.subject
        from ({_LATEST_DECISION}) d
        join messages m on m.id = d.message_id
        join threads t on t.id = m.thread_id
        where d.label in ('ignore', 'notify') and d.created_at >= %(since)s
        order by m.sent_at desc nulls last, d.message_id
        """,
        {"account": account_id, "since": since},
    ).fetchall()

    header = f"Skipped by triage in the last {days} day(s): {len(rows)} message(s)"
    if not rows:
        return header + "\n(nothing skipped)"
    lines = [header, ""]
    for label, reason, sent_at, sender, subject in rows:
        when = sent_at.strftime("%Y-%m-%d %H:%M") if sent_at else "unknown date"
        lines.append(f"[{label}] {when}  {sender or 'unknown sender'}")
        lines.append(f"    {subject or '(no subject)'}")
        lines.append(f"    why: {reason or '(no reason recorded)'}")
    return "\n".join(lines)


def detect_misses(conn: psycopg.Connection, account_email: str) -> int:
    """Log a `manual_reply` miss for each skipped message the user then replied to by hand.

    A message M whose latest decision is ignore or notify is a miss only when M is
    the latest inbound message before some outbound message O in the same thread
    and O was sent within 14 days after M. So a later question that O answers
    takes the blame, not the earlier messages it buried. Drafts are not sent mail
    and reactions (an emoji, "reacted via Gmail") are not replies, so neither
    ever counts as O. Idempotent: a message that already has a miss row is
    left alone. Returns the number of new misses.
    """
    account_id = account_id_for(conn, account_email)
    rows = conn.execute(
        f"""
        select d.message_id
        from ({_LATEST_DECISION}) d
        join messages m on m.id = d.message_id
        where d.label in ('ignore', 'notify')
          and m.direction = 'inbound'
          and exists (
              select 1 from messages o
              where o.thread_id = m.thread_id
                and o.direction = 'outbound'
                and {not_draft_sql("o")}
                and {not_reaction_sql("o")}
                and o.sent_at > m.sent_at
                and o.sent_at <= m.sent_at + make_interval(days => %(window)s)
                and not exists (
                    select 1 from messages i
                    where i.thread_id = m.thread_id
                      and i.direction = 'inbound'
                      and i.sent_at > m.sent_at
                      and i.sent_at < o.sent_at
                )
          )
          and not exists (select 1 from triage_misses x where x.message_id = d.message_id)
        order by m.sent_at, d.message_id
        """,
        {"account": account_id, "window": MISS_WINDOW_DAYS},
    ).fetchall()
    logged = 0
    for (message_id,) in rows:
        try:
            # Savepoint: a concurrent run may log the same miss first (unique index
            # on triage_misses.message_id); that is "already exists", not an error.
            with conn.transaction():
                repo.insert_triage_miss(
                    conn, TriageMiss(message_id=message_id, detected_via="manual_reply")
                )
        except psycopg.errors.UniqueViolation:
            continue
        logged += 1
    return logged
