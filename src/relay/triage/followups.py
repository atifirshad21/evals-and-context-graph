"""Silence detector for `draft_followup`.

A thread is a follow-up candidate when the user spoke last, a known person has
written in it, and nothing has arrived for `silence_days` (but not for longer than
`max_silence_days`, past which the conversation is treated as closed). A thread whose
last inbound message was triaged `ignore` is a loop the user chose to drop, so it is
skipped. Candidates are logged as `draft_followup` triage decisions keyed to the
user's last outbound message.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

import psycopg
import psycopg.errors

from relay import repo
from relay.models import TriageDecision
from relay.triage.context import (
    account_id_for,
    is_known_sender,
    not_draft_sql,
    not_reaction_sql,
)

SILENCE_RULE_ID = "rule:silence"
SILENCE_VERSION = "triage-silence-v1"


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
    Threads silent for more than `max_silence_days` are not candidates.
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
                    "ctx": {"silence_days": silence_days, "days_silent": days},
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
