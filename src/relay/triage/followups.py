"""Silence detector for `draft_followup`.

A thread is a follow-up candidate when the user spoke last, a known person has
written in it, and nothing has arrived for `silence_days` (but not for longer than
`max_silence_days`, past which the conversation is treated as closed). A thread whose
last inbound message was triaged `ignore` is a loop the user chose to drop, so it is
skipped. Candidates are logged as `draft_followup` triage decisions keyed to the
user's last outbound message.

Two policies keep the agent from nudging a thread that is over. A thread holding a
rejection from the counterpart is `closed`; a thread where the user has already nudged
twice (or the agent already drafted two follow-ups since the last inbound) is `capped`.
Skipped threads are returned with the reason but get no decision row.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

import psycopg
import psycopg.errors

from relay import repo
from relay.models import TriageDecision
from relay.triage.closed import MAX_NUDGES, Closure, closure, nudge_count, nudges_sent
from relay.triage.context import (
    account_id_for,
    is_known_sender,
    not_draft_sql,
    not_reaction_sql,
)

SILENCE_RULE_ID = "rule:silence"
SILENCE_VERSION = "triage-silence-v2"

SKIP_CLOSED = "closed"
SKIP_CAPPED = "capped"
AGENT_FOLLOWUP_CAP = 2


@dataclass
class FollowupCandidate:
    thread_id: UUID
    message_id: UUID  # the user's last outbound message
    account_id: UUID
    subject: str | None
    last_sent_at: datetime
    days_silent: int
    already_recorded: bool = False
    decision: TriageDecision | None = None  # set only when this call inserted one
    skip_reason: str | None = None  # "closed" or "capped": no decision is written
    skip_detail: str | None = None  # the matched phrase, or how many nudges / drafts

    @property
    def skipped(self) -> bool:
        return self.skip_reason is not None


def _last_inbound_ignored(conn: psycopg.Connection, thread_id: UUID) -> bool:
    """True if the thread's last inbound message's latest triage decision is `ignore`."""
    row = conn.execute(
        f"""
        select td.label
        from (
            select m.id
            from messages m
            where m.thread_id = %s
              and m.direction = 'inbound'
              and {not_draft_sql("m")}
              and {not_reaction_sql("m")}
            order by m.sent_at desc nulls last, m.id desc
            limit 1
        ) li
        join triage_decisions td on td.message_id = li.id
        order by td.created_at desc, td.id desc
        limit 1
        """,
        (thread_id,),
    ).fetchone()
    return row is not None and row[0] == "ignore"


def agent_followups_since_last_inbound(conn: psycopg.Connection, thread_id: UUID) -> int:
    """Follow-up drafts the agent made on the thread since its last inbound message that
    the user has decided on (any label)."""
    row = conn.execute(
        f"""
        select count(*)
        from drafts d
        where d.thread_id = %s
          and d.kind = 'followup'
          and exists (select 1 from decisions dc where dc.draft_id = d.id)
          and d.created_at > coalesce((
              select max(m.sent_at)
              from messages m
              where m.thread_id = d.thread_id
                and m.direction = 'inbound'
                and {not_draft_sql("m")}
                and {not_reaction_sql("m")}
          ), '-infinity'::timestamptz)
        """,
        (thread_id,),
    ).fetchone()
    return int(row[0])


def closed_detail(conn: psycopg.Connection, found: Closure) -> str:
    """The detail of a closed skip: the matched phrase, and for a rejection in a sibling thread
    of the same opportunity, which thread it came from."""
    if found.via_thread_id is None:
        return found.matched
    row = conn.execute(
        "select subject from threads where id = %s", (found.via_thread_id,)
    ).fetchone()
    return f'closed in "{(row[0] if row else None) or "(no subject)"}": {found.matched}'


def skip_reason(
    conn: psycopg.Connection, thread_id: UUID, *, as_of: datetime | None = None
) -> tuple[str, str] | None:
    """(reason, detail) when the thread must not be nudged, else None. A thread is closed by
    a rejection in its own mail or in a sibling thread about the same opportunity."""
    found = closure(conn, thread_id, as_of=as_of)
    if found is not None:
        return SKIP_CLOSED, closed_detail(conn, found)
    sent = nudges_sent(nudge_count(conn, thread_id))
    if sent >= MAX_NUDGES:
        return SKIP_CAPPED, f"{sent} nudges already sent"
    drafted = agent_followups_since_last_inbound(conn, thread_id)
    if drafted >= AGENT_FOLLOWUP_CAP:
        return SKIP_CAPPED, f"{drafted} follow-up drafts since their last message"
    return None


def find_followup_candidates(
    conn: psycopg.Connection,
    account_email: str,
    silence_days: int = 7,
    max_silence_days: int = 30,
    dry_run: bool = False,
    now: datetime | None = None,
) -> list[FollowupCandidate]:
    """Find silent threads and (unless `dry_run`) log one decision per new candidate.

    A candidate that already has a `draft_followup` decision for the same last
    outbound message is returned with `already_recorded=True` and not duplicated.
    Threads silent for more than `max_silence_days` are not candidates. A closed or
    capped thread comes back with `skip_reason` set and no decision is written for it.
    """
    account_id = account_id_for(conn, account_email)
    now = now or datetime.now(UTC)
    cutoff = now - timedelta(days=silence_days)
    oldest = now - timedelta(days=max_silence_days)

    # Last message of each thread, kept only if it is the user's own and old enough.
    # Drafts are not sent mail, and a reaction (emoji, "reacted via Gmail") is not the
    # user's last word, so neither can be "the user spoke last" nor hide the real last message.
    rows = conn.execute(
        f"""
        select last.id, last.thread_id, t.subject, last.sent_at,
               exists (
                   select 1 from triage_decisions td
                   where td.message_id = last.id and td.label = 'draft_followup'
               ) as recorded
        from (
            select distinct on (m.thread_id) m.id, m.thread_id, m.direction, m.sent_at
            from messages m
            where m.account_id = %s
              and {not_draft_sql("m")}
              and {not_reaction_sql("m")}
            order by m.thread_id, m.sent_at desc nulls last, m.id desc
        ) last
        join threads t on t.id = last.thread_id
        where last.direction = 'outbound'
          and last.sent_at is not null
          and last.sent_at <= %s
          and last.sent_at >= %s
        order by last.sent_at
        """,
        (account_id, cutoff, oldest),
    ).fetchall()

    candidates: list[FollowupCandidate] = []
    for message_id, thread_id, subject, sent_at, recorded in rows:
        senders = conn.execute(
            """
            select distinct from_email
            from messages
            where thread_id = %s and direction = 'inbound' and from_email is not null
            """,
            (thread_id,),
        ).fetchall()
        if not any(is_known_sender(conn, sender, None) for (sender,) in senders):
            continue
        if _last_inbound_ignored(conn, thread_id):
            continue

        days = (now - sent_at).days
        skip = skip_reason(conn, thread_id)
        if skip is not None:
            candidates.append(
                FollowupCandidate(
                    thread_id=thread_id,
                    message_id=message_id,
                    account_id=account_id,
                    subject=subject,
                    last_sent_at=sent_at,
                    days_silent=days,
                    already_recorded=recorded,
                    skip_reason=skip[0],
                    skip_detail=skip[1],
                )
            )
            continue
        cand = FollowupCandidate(
            thread_id=thread_id,
            message_id=message_id,
            account_id=account_id,
            subject=subject,
            last_sent_at=sent_at,
            days_silent=days,
            already_recorded=recorded,
        )
        if not recorded and not dry_run:
            thread_message_ids = [
                str(r[0])
                for r in conn.execute(
                    f"select m.id from messages m where m.thread_id = %s "
                    f"and {not_draft_sql('m')} order by m.sent_at nulls last, m.id",
                    (thread_id,),
                ).fetchall()
            ]
            event = TriageDecision(
                message_id=message_id,
                account_id=account_id,
                label="draft_followup",
                reason=(
                    f"No reply for {days} days after the user's last message "
                    f"in a thread with a known person (threshold {silence_days} days)."
                ),
                confidence=1.0,
                model=SILENCE_RULE_ID,
                prompt_version=SILENCE_VERSION,
                trajectory={
                    "messages_read": thread_message_ids,
                    "rule": SILENCE_RULE_ID,
                    "ctx": {
                        "silence_days": silence_days,
                        "days_silent": days,
                        "nudges_sent": nudges_sent(nudge_count(conn, thread_id)),
                        "closure": None,  # a closed thread is skipped before this point
                    },
                },
            )
            try:
                # Savepoint: a unique violation (a concurrent run logged the same
                # follow-up first) must not poison the caller's transaction.
                with conn.transaction():
                    cand.decision = repo.insert_triage_decision(conn, event)
            except psycopg.errors.UniqueViolation:
                cand.already_recorded = True
        candidates.append(cand)
    return candidates


@dataclass
class AuditRow:
    draft_id: UUID
    thread_id: UUID
    subject: str | None
    created_at: datetime
    verdict: str  # "closed", "capped" or "allowed"
    detail: str | None = None
    linked: bool = False  # closed by a rejection in another thread about the same opportunity


def audit_followup_drafts(conn: psycopg.Connection, account_email: str) -> list[AuditRow]:
    """For every existing follow-up draft on the account: would today's rules have blocked
    it at the moment it was created? Closure and nudge count are both read as of the
    draft's `created_at`, so mail that arrived or was sent later does not count."""
    account_id = account_id_for(conn, account_email)
    drafts = conn.execute(
        """
        select d.id, d.thread_id, t.subject, d.created_at
        from drafts d join threads t on t.id = d.thread_id
        where d.kind = 'followup' and t.account_id = %s
        order by d.created_at, d.id
        """,
        (account_id,),
    ).fetchall()
    out: list[AuditRow] = []
    for draft_id, thread_id, subject, created_at in drafts:
        found = closure(conn, thread_id, as_of=created_at)
        sent = nudges_sent(nudge_count(conn, thread_id, as_of=created_at))
        if found is not None:
            row = AuditRow(
                draft_id, thread_id, subject, created_at, SKIP_CLOSED,
                closed_detail(conn, found), linked=found.via_thread_id is not None,
            )  # fmt: skip
        elif sent >= MAX_NUDGES:
            detail = f"{sent} nudges already sent"
            row = AuditRow(draft_id, thread_id, subject, created_at, SKIP_CAPPED, detail)
        else:
            row = AuditRow(draft_id, thread_id, subject, created_at, "allowed")
        out.append(row)
    return out


def audit_text(rows: list[AuditRow]) -> str:
    """One line per draft (subject and verdict, no bodies) and the totals."""
    lines = [
        f"{r.created_at:%Y-%m-%d}  {r.verdict:<7}  {r.subject or '(no subject)'}"
        + (f"  [{r.detail}]" if r.detail else "")
        for r in rows
    ]
    closed_here = sum(r.verdict == SKIP_CLOSED and not r.linked for r in rows)
    closed_linked = sum(r.verdict == SKIP_CLOSED and r.linked for r in rows)
    capped = sum(r.verdict == SKIP_CAPPED for r in rows)
    allowed = len(rows) - closed_here - closed_linked - capped
    lines.append(
        f"{len(rows)} follow-up draft(s): closed (this thread) {closed_here}, "
        f"closed (linked thread) {closed_linked}, capped {capped}, allowed {allowed}"
        " under today's rules"
    )
    return "\n".join(lines)
