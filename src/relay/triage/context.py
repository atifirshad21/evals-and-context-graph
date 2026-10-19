"""Small SQL helpers shared by the triage modules.

The repo layer has no read helpers for these lookups, so the queries live here.
"""

from __future__ import annotations

from datetime import datetime
from email.utils import parseaddr
from uuid import UUID

import psycopg


def normalize_email(value: str | None) -> str:
    """Lowercased bare address from 'Name <a@b.c>' or 'a@b.c' (empty string if none)."""
    if not value:
        return ""
    return parseaddr(value)[1].strip().lower()


def not_draft_sql(alias: str) -> str:
    """SQL predicate that excludes Gmail drafts for the messages table aliased `alias`.

    A draft is not mail the user sent, so it must never count as an outbound
    message (known-sender history, replies, "user spoke last"). Gmail sync is
    meant to stop storing drafts; this keeps the triage queries correct anyway.
    """
    return f"not ('DRAFT' = any(coalesce({alias}.labels, '{{}}')))"


def account_id_for(conn: psycopg.Connection, account_email: str) -> UUID:
    row = conn.execute("select id from accounts where email = %s", (account_email,)).fetchone()
    if row is None:
        raise ValueError(f"unknown account: {account_email}")
    return row[0]


def is_known_sender(conn: psycopg.Connection, email: str | None, before: datetime | None) -> bool:
    """True when `email` is a known person.

    Known means the address is in `person_emails`, or the user has sent an
    outbound message (to or cc, in any thread of any account) to it. Drafts do
    not count as sent mail. When `before` is given only outbound mail sent
    strictly earlier counts, so that replaying history (the backfill eval) never
    lets a later reply leak in.
    """
    addr = normalize_email(email)
    if not addr:
        return False
    row = conn.execute(
        f"""
        select
            exists (select 1 from person_emails where email = %(addr)s)
            or exists (
                select 1
                from messages m,
                     unnest(
                         coalesce(m.to_emails, '{{}}') || coalesce(m.cc_emails, '{{}}')
                     ) as t(raw_addr)
                where m.direction = 'outbound'
                  and {not_draft_sql("m")}
                  and lower(trim(coalesce(substring(t.raw_addr from '<([^>]*)>'), t.raw_addr)))
                      = %(addr)s
                  and (%(before)s::timestamptz is null or m.sent_at < %(before)s::timestamptz)
            )
        """,
        {"addr": addr, "before": before},
    ).fetchone()
    return bool(row and row[0])
