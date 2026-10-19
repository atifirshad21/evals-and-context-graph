"""Silence detector for `draft_followup`.

A thread is a follow-up candidate when the user spoke last, a known person has
written in it, and nothing has arrived for `silence_days`. Candidates are logged
as `draft_followup` triage decisions keyed to the user's last outbound message.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

import psycopg

from relay import repo
from relay.models import TriageDecision
from relay.triage.context import account_id_for, is_known_sender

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


def find_followup_candidates(
    conn: psycopg.Connection,
    account_email: str,
    silence_days: int = 7,
    dry_run: bool = False,
    now: datetime | None = None,
) -> list[FollowupCandidate]:
    """Find silent threads and (unless `dry_run`) log one decision per new candidate.

    A candidate that already has a `draft_followup` decision for the same last
    outbound message is returned with `already_recorded=True` and not duplicated.
    """
    account_id = account_id_for(conn, account_email)
    now = now or datetime.now(UTC)
    cutoff = now - timedelta(days=silence_days)

    # Last message of each thread, kept only if it is the user's own and old enough.
    rows = conn.execute(
        """
        select last.id, last.thread_id, t.subject, last.sent_at,
               exists (
                   select 1 from triage_decisions td
                   where td.message_id = last.id and td.label = 'draft_followup'
               ) as recorded
        from (
            select distinct on (m.thread_id) m.id, m.thread_id, m.direction, m.sent_at
            from messages m
            where m.account_id = %s
            order by m.thread_id, m.sent_at desc nulls last, m.id desc
        ) last
        join threads t on t.id = last.thread_id
        where last.direction = 'outbound'
          and last.sent_at is not null
          and last.sent_at <= %s
        order by last.sent_at
        """,
        (account_id, cutoff),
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
                    "select id from messages where thread_id = %s "
                    "order by sent_at nulls last, id",
                    (thread_id,),
                ).fetchall()
            ]
            cand.decision = repo.insert_triage_decision(
                conn,
                TriageDecision(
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
                ),
            )
        candidates.append(cand)
    return candidates
