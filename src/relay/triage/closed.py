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

# Decision clauses a counterpart uses to turn down the user's candidacy. Each one says
# something about the candidacy itself: a bare "unfortunately", "other candidates" or "not
# selected" also turns up in scheduling mail, newsletters and "if you are not selected" boilerplate,
# so none of those is a pattern on its own. A tuple so it can be extended.
_CANDIDATES = r"(?:other|another) (?:candidates?|applicants?)"
REJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        # "decided to move forward with other candidates", "went with another candidate",
        # "proceed with other candidates", "pursue other candidates"
        rf"\b(?:mov(?:e|ed|ing)|went|go(?:ing)?|proceed(?:ed|ing)?)(?: forward| ahead)? (?:with )?"
        rf"{_CANDIDATES}",
        rf"\bpursu(?:e|ed|ing) {_CANDIDATES}",
        # "decided not to proceed with your candidacy", "decided not to move forward"
        r"\bdecided not to (?:move|proceed|go) (?:forward|ahead|with)",
        # "will not be moving forward with you", "won't be progressing your application any
        # further", "not proceeding with your candidacy"
        r"(?:\bnot|n['’]t) (?:be )?(?:moving|proceeding|progressing)"
        r" (?:forward|ahead|on with|with your|with you|your|any further|further)",
        r"\bdecided to go (?:in )?a different direction",
        r"\bregret to inform",
        r"\bnot a (?:good )?fit at this time",
        r"\bpass on (?:your|this) (?:application|candidacy|profile|proposal|resume|cv)",
        # "we have filled the position", "the position has been filled", "closed the role"
        r"\b(?:have|has) filled (?:the|this|that) (?:position|role)",
        r"\b(?:position|role) (?:has been|is|was) filled",
        r"\bclosed the (?:role|position)",
        # "we are no longer hiring / recruiting for this role" (not "no longer accepting")
        r"\b(?:we are|we['’]re|is|are) no longer (?:hiring|considering|recruiting)",
        # "your application wasn't selected", "you were not selected for the next round"
        r"\b(?:you (?:were not|weren['’]t|have not been|haven['’]t been|are not|aren['’]t)"
        r"|you['’]re not"
        r"|(?:application|candidacy|profile) (?:was not|wasn['’]t|has not been|hasn['’]t been"
        r"|is not|isn['’]t)) selected",
        # "unable to offer you a position", "do not have an appropriate position for you"
        r"\bunable to offer you (?:a|the|this) (?:position|role|job)",
        r"\b(?:do not|don['’]t) have (?:an? )?(?:appropriate|suitable|available|immediate|open)"
        r" (?:position|role|opening)",
        # "other folks who have presented as a stronger fit"
        r"\bother (?:folks|people|candidates|applicants)\b[^.!?\n]{0,60}\b(?:stronger|better) fit",
    )
)

# A match preceded (within 25 characters) by one of these is boilerplate or a hypothesis, not a
# decision: "If you are not selected, keep an eye on our careers page".
_GUARD_WINDOW = 25
_GUARD = re.compile(r"\b(?:if you are|if you['’]re|if we|in case)\b", re.IGNORECASE)


@dataclass
class Closure:
    message_id: UUID | None
    sent_at: datetime | None
    matched: str  # the phrase that matched, as written in the message
    via_thread_id: UUID | None = None  # set when a sibling thread of the same opportunity closed it


class Mail(NamedTuple):
    """The slice of a message the policy needs."""

    id: UUID | None
    direction: str
    sent_at: datetime | None
    body_text: str | None


def match_rejection(text: str | None) -> str | None:
    """The first rejection clause found in `text` (as written), or None. A clause that sits
    in an "if you are ... / if we ... / in case ..." sentence is not a decision and is skipped."""
    body = text or ""
    for pattern in REJECTION_PATTERNS:
        for found in pattern.finditer(body):
            if not _GUARD.search(body[max(0, found.start() - _GUARD_WINDOW) : found.end()]):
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
    """The newest inbound message at or before `as_of` that closes the thread, or None.

    The thread's own mail is checked first. When it holds no rejection, the thread's
    opportunity (the graph, `relay.graph`) is checked: a rejection in a sibling thread about
    the same application closes this thread too, and comes back with `via_thread_id` set."""
    own = closure_in(thread_mail(conn, thread_id, as_of=as_of))
    if own is not None:
        return own
    # imported here: the graph package imports this module
    from relay.graph.link import opportunity_for_thread, opportunity_status

    opportunity = opportunity_for_thread(conn, thread_id, as_of=as_of)
    if opportunity is None:
        return None
    status = opportunity_status(conn, opportunity.id, as_of=as_of)
    if status.closed_by is None or status.closed_via_thread_id in (None, thread_id):
        return None
    return status.closed_by


def nudge_count(conn: psycopg.Connection, thread_id: UUID, *, as_of: datetime | None = None) -> int:
    """The user's consecutive outbound messages at the tail of the thread, after the last
    inbound one: 0 when the counterpart spoke last. The first is the original message and
    each further one is a nudge, so the nudges sent are `nudges_sent(nudge_count(...))`."""
    return tail_outbound_in(thread_mail(conn, thread_id, as_of=as_of))


def mail_of(messages: Sequence) -> list[Mail]:
    """`Mail` from `Message` models (drafting context)."""
    return [Mail(m.id, m.direction, m.sent_at, m.body_text) for m in messages]
