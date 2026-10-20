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


_REACTION_MARKER = "reacted via gmail"


def is_reaction_body(body_text: str | None) -> bool:
    """Python twin of `is_reaction_sql` for an outbound message body.

    A reaction is Gmail's emoji reaction mail ("... reacted via Gmail <link>") or a
    body of 1-2 characters once stripped (a bare emoji, possibly with a modifier).
    """
    body = body_text or ""
    if _REACTION_MARKER in body.lower():
        return True
    return 1 <= len(body.strip()) <= 2


def is_reaction_sql(alias: str) -> str:
    """SQL predicate that is true for a reaction, for the messages table aliased `alias`.

    A reaction is an outbound message whose body is Gmail's emoji-reaction mail
    (contains "reacted via Gmail", case-insensitive) or is 1-2 characters long once
    stripped (a bare emoji). It is the user acknowledging mail, not replying to it,
    so it must not count as "the user sent something". Inbound mail is never a
    reaction. Use `not_reaction_sql` to exclude reactions.

    Written with `position(...)` rather than `like '%...%'` so the text stays safe
    to embed in queries that use psycopg placeholders.
    """
    body = f"coalesce({alias}.body_text, '')"
    return (
        f"({alias}.direction = 'outbound' and ("
        f"position('{_REACTION_MARKER}' in lower({body})) > 0 "
        rf"or char_length(regexp_replace({body}, '^\s+|\s+$', '', 'g')) between 1 and 2))"
    )


def not_reaction_sql(alias: str) -> str:
    """SQL predicate that excludes reactions (see `is_reaction_sql`)."""
    return f"not {is_reaction_sql(alias)}"


def account_id_for(conn: psycopg.Connection, account_email: str) -> UUID:
    row = conn.execute("select id from accounts where email = %s", (account_email,)).fetchone()
    if row is None:
        raise ValueError(f"unknown account: {account_email}")
    return row[0]


def is_known_sender(conn: psycopg.Connection, email: str | None, before: datetime | None) -> bool:
    """True when `email` is a known person.

    Known means the address is in `person_emails`, or the user has sent an
    outbound message (to or cc, in any thread of any account) to it. Drafts and
    reactions (a bare emoji, Gmail's "reacted via" mail) do not count as sent mail.
    When `before` is given only outbound mail sent strictly earlier counts, so
    that replaying history (the backfill eval) never lets a later reply leak in.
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
                  and {not_reaction_sql("m")}
                  and lower(trim(coalesce(substring(t.raw_addr from '<([^>]*)>'), t.raw_addr)))
                      = %(addr)s
                  and (%(before)s::timestamptz is null or m.sent_at < %(before)s::timestamptz)
            )
        """,
        {"addr": addr, "before": before},
    ).fetchone()
    return bool(row and row[0])
