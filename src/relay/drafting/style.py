"""The user's voice as a document: a versioned, append-only style profile per mailbox.

The drafting prompt carries the latest profile as of the draft's `as_of`, so the voice
rules are data that can be learned and replayed, not text baked into the system prompt.
With no stored version, `DEFAULT_STYLE_PROFILE` applies.
"""

from __future__ import annotations

from datetime import datetime

import psycopg
from psycopg.types.json import Jsonb

DEFAULT_STYLE_PROFILE = """\
# How the user writes

## Openers
- Start with the answer or the ask. No filler openers.
- Never open with "I hope this finds you well", "Hope you're doing well" or "Thank you \
for reaching out".
- Reuse the thread's greeting (first name or not, "Hi" or "Hey"). If the thread has none, \
copy the greeting from the user's mail to this person.

## Length
- Short and plain. Say what needs saying and stop.
- Match the length and register of the user's past mail to this person.

## Structure
- Plain paragraphs. No bullet lists unless the thread itself uses them.
- Write the body only: no subject line, no quoted earlier messages.

## Sign-off
- Reuse the thread's sign-off ("Thanks,", "Best,", first name or none). If the thread has \
none, copy the sign-off from the user's mail to this person.

## Never
- No filler openers or pleasantries that carry no information.
- No bullet lists unless the thread uses them.
- No long preamble before the point.
"""


def latest_style_profile(
    conn: psycopg.Connection, account_email: str, *, as_of: datetime | None = None
) -> tuple[int, str] | None:
    """(version, markdown) of the newest profile of the mailbox, ignoring versions created
    after `as_of`; None when none is stored (callers then use `DEFAULT_STYLE_PROFILE`)."""
    row = conn.execute(
        """
        select version, profile_md from style_profiles
        where account_email = %(email)s
          and (%(as_of)s::timestamptz is null or created_at <= %(as_of)s::timestamptz)
        order by version desc
        limit 1
        """,
        {"email": account_email.strip().lower(), "as_of": as_of},
    ).fetchone()
    return (row[0], row[1]) if row else None


def insert_style_profile(
    conn: psycopg.Connection,
    account_email: str,
    profile_md: str,
    provenance: dict | None = None,
) -> int:
    """Append the next version for the mailbox and return its number. Never edits a row."""
    email = account_email.strip().lower()
    row = conn.execute(
        """
        insert into style_profiles (account_email, version, profile_md, provenance)
        select %(email)s, coalesce(max(version), 0) + 1, %(md)s, %(prov)s
        from style_profiles where account_email = %(email)s
        returning version
        """,
        {"email": email, "md": profile_md, "prov": Jsonb(provenance or {})},
    ).fetchone()
    return row[0]


def style_profile_or_default(
    conn: psycopg.Connection, account_email: str, *, as_of: datetime | None = None
) -> tuple[int | None, str]:
    """(version or None for the default, markdown)."""
    found = latest_style_profile(conn, account_email, as_of=as_of)
    return found if found else (None, DEFAULT_STYLE_PROFILE)
