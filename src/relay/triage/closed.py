"""Thread closure and nudge counting, for the follow-up policy.

A thread is closed when the counterpart has told the user no (a rejection, a filled
role). Only inbound mail counts: the user's own words never close a thread. A thread is
capped when the user has already nudged it twice without an answer. Both are used by the
silence detector, the drafting gate and the nudge prompt.

The pure helpers (`closure_in`, `tail_outbound_in`) work on a list of `Mail`, so the
drafting context can reuse them on messages it already holds; `closure` and `nudge_count`
read the thread from the database.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import NamedTuple
from uuid import UUID

import psycopg

from relay.drafting.quoting import strip_quoted
from relay.triage.context import is_reaction_body, not_draft_sql

MAX_NUDGES = 2
CLOSURE_CHARS = 2_000

# Phrases a counterpart uses to close a thread. A tuple so it can be extended.
REJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"unfortunately",
        r"not (?:be )?moving forward",
        r"decided (?:not )?to (?:move|proceed|go) (?:forward|ahead) with (?:other|another)",
        r"other candidates",
        r"position (?:has been|is) filled",
        r"no longer (?:hiring|considering|accepting)",
        r"not selected",
        r"will not be (?:moving|proceeding)",
        r"won't be moving forward",
        r"pass on (?:your|this)",
        r"regret to inform",
        r"not a (?:good )?fit at this time",
        r"decided to go (?:in )?a different direction",
        r"we have filled",
        r"closed the (?:role|position)",
    )
)


@dataclass
class Closure:
    message_id: UUID | None
    sent_at: datetime | None
    matched: str  # the phrase that matched, as written in the message


class Mail(NamedTuple):
    """The slice of a message the policy needs."""

    id: UUID | None
    direction: str
    sent_at: datetime | None
    body_text: str | None


def match_rejection(text: str | None) -> str | None:
    """The first rejection phrase found in `text` (as written), or None."""
    for pattern in REJECTION_PATTERNS:
        found = pattern.search(text or "")
        if found:
            return found.group(0)
    return None


def _newest_first(mail: Iterable[Mail]) -> list[Mail]:
    floor = datetime.min.replace(tzinfo=UTC)
    return sorted(mail, key=lambda m: (m.sent_at or floor, str(m.id)), reverse=True)


def closure_in(mail: Iterable[Mail]) -> Closure | None:
    """The newest inbound message in `mail` (already without drafts, reactions and mail
    after the cut-off) whose own words match a rejection phrase."""
    for m in _newest_first(mail):
        if m.direction != "inbound":  # the user's own mail never closes a thread
            continue
        matched = match_rejection(strip_quoted(m.body_text or "")[:CLOSURE_CHARS])
        if matched:
            return Closure(message_id=m.id, sent_at=m.sent_at, matched=matched)
    return None


def tail_outbound_in(mail: Iterable[Mail]) -> int:
    """How many of the user's outbound messages sit at the tail of `mail`, after the last
    inbound one (reactions ignored)."""
    count = 0
    for m in _newest_first(mail):
        if m.direction == "inbound":
            break
        if m.direction == "outbound" and not is_reaction_body(m.body_text):
            count += 1
    return count


def nudges_sent(tail_outbound: int) -> int:
    """Nudges among the tail: the first outbound message is the original, the rest nudge."""
    return max(0, tail_outbound - 1)


def thread_mail(
    conn: psycopg.Connection, thread_id: UUID, *, as_of: datetime | None = None
) -> list[Mail]:
    """The thread's real mail (no drafts, no reactions) sent at or before `as_of`."""
    rows = conn.execute(
        f"""
        select m.id, m.direction, m.sent_at, m.body_text
        from messages m
        where m.thread_id = %s
          and {not_draft_sql("m")}
          and (%s::timestamptz is null or m.sent_at <= %s::timestamptz)
        """,
        (thread_id, as_of, as_of),
    ).fetchall()
    return [Mail(*r) for r in rows if not (r[1] == "outbound" and is_reaction_body(r[3]))]


def closure(
    conn: psycopg.Connection, thread_id: UUID, *, as_of: datetime | None = None
) -> Closure | None:
    """The newest inbound message at or before `as_of` that closes the thread, or None."""
    return closure_in(thread_mail(conn, thread_id, as_of=as_of))


def nudge_count(conn: psycopg.Connection, thread_id: UUID, *, as_of: datetime | None = None) -> int:
    """The user's consecutive outbound messages at the tail of the thread, after the last
    inbound one: 0 when the counterpart spoke last. The first is the original message and
    each further one is a nudge, so the nudges sent are `nudges_sent(nudge_count(...))`."""
    return tail_outbound_in(thread_mail(conn, thread_id, as_of=as_of))


def mail_of(messages: Sequence) -> list[Mail]:
    """`Mail` from `Message` models (drafting context)."""
    return [Mail(m.id, m.direction, m.sent_at, m.body_text) for m in messages]
