"""Thin insert/upsert helpers over the schema.

Every helper takes an open psycopg connection first and a model second, uses
parameterized SQL only, and returns the stored row as a model (with `id` and
`created_at` populated). Helpers never commit: `db.connect()` returns an
autocommit connection, and callers wrap multi-statement work in
`with conn.transaction():`.

Event tables are append-only, so they only get `insert_*` helpers. A caller may
set `created_at` on an event model (for backfills and tests); otherwise the
database default `now()` is used.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, TypeVar
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from relay.models import (
    Account,
    Decision,
    Draft,
    Meeting,
    MeetingFact,
    Message,
    Outcome,
    Thread,
    TriageDecision,
    TriageMiss,
)

M = TypeVar("M")


def _jsonb(value: Any) -> Jsonb | None:
    return None if value is None else Jsonb(value)


def _one(conn: psycopg.Connection, query: str, params: dict[str, Any], model: type[M]) -> M:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(query, params)
        row = cur.fetchone()
    if row is None:  # pragma: no cover - every statement below uses RETURNING
        raise RuntimeError("statement returned no row")
    return model(**row)  # type: ignore[call-arg]


# --- reference tables -------------------------------------------------------


def upsert_account(conn: psycopg.Connection, account: Account) -> Account:
    return _one(
        conn,
        """
        insert into accounts (email, provider, display_name)
        values (%(email)s, %(provider)s, %(display_name)s)
        on conflict (email) do update set
            provider = excluded.provider,
            display_name = coalesce(excluded.display_name, accounts.display_name)
        returning *
        """,
        account.model_dump(include={"email", "provider", "display_name"}),
        Account,
    )


def upsert_thread(conn: psycopg.Connection, thread: Thread) -> Thread:
    return _one(
        conn,
        """
        insert into threads (account_id, provider_thread_id, subject, last_message_at)
        values (%(account_id)s, %(provider_thread_id)s, %(subject)s, %(last_message_at)s)
        on conflict (account_id, provider_thread_id) do update set
            subject = coalesce(excluded.subject, threads.subject),
            last_message_at = greatest(excluded.last_message_at, threads.last_message_at)
        returning *
        """,
        thread.model_dump(
            include={"account_id", "provider_thread_id", "subject", "last_message_at"}
        ),
        Thread,
    )


def upsert_message(conn: psycopg.Connection, message: Message) -> Message:
    """Idempotent on (account_id, provider_message_id).

    On conflict only the mutable fields (labels, snippet, body_text, raw) are
    refreshed; identity, direction, sender and recipients are left as first seen.
    """
    params = message.model_dump(
        include={
            "thread_id",
            "account_id",
            "provider_message_id",
            "direction",
            "from_email",
            "to_emails",
            "cc_emails",
            "sent_at",
            "snippet",
            "body_text",
            "labels",
        }
    )
    params["raw"] = _jsonb(message.raw)
    return _one(
        conn,
        """
        insert into messages (
            thread_id, account_id, provider_message_id, direction, from_email,
            to_emails, cc_emails, sent_at, snippet, body_text, labels, raw
        ) values (
            %(thread_id)s, %(account_id)s, %(provider_message_id)s, %(direction)s,
            %(from_email)s, %(to_emails)s::text[], %(cc_emails)s::text[], %(sent_at)s,
            %(snippet)s, %(body_text)s, %(labels)s::text[], %(raw)s
        )
        on conflict (account_id, provider_message_id) do update set
            snippet = coalesce(excluded.snippet, messages.snippet),
            body_text = coalesce(excluded.body_text, messages.body_text),
            labels = coalesce(excluded.labels, messages.labels),
            raw = coalesce(excluded.raw, messages.raw)
        returning *
        """,
        params,
        Message,
    )


def upsert_meeting(conn: psycopg.Connection, meeting: Meeting) -> Meeting:
    """Idempotent on source_id. A meeting without a source_id is always inserted.

    A re-import that carries no transcript keeps the stored one.
    """
    params = meeting.model_dump(
        include={
            "source",
            "source_id",
            "title",
            "meeting_at",
            "participant_emails",
            "summary_md",
            "transcript_md",
        }
    )
    params["raw"] = _jsonb(meeting.raw)
    return _one(
        conn,
        """
        insert into meetings (
            source, source_id, title, meeting_at, participant_emails, summary_md,
            transcript_md, raw
        ) values (
            %(source)s, %(source_id)s, %(title)s, %(meeting_at)s,
            %(participant_emails)s::text[], %(summary_md)s, %(transcript_md)s, %(raw)s
        )
        on conflict (source_id) do update set
            source = excluded.source,
            title = excluded.title,
            meeting_at = excluded.meeting_at,
            participant_emails = excluded.participant_emails,
            summary_md = excluded.summary_md,
            transcript_md = coalesce(excluded.transcript_md, meetings.transcript_md),
            raw = excluded.raw
        returning *
        """,
        params,
        Meeting,
    )


def fetch_thread_messages(conn: psycopg.Connection, thread_id: UUID) -> list[Message]:
    """All messages in a thread, oldest first (messages without sent_at last)."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "select * from messages where thread_id = %s order by sent_at asc nulls last, id",
            (thread_id,),
        )
        return [Message(**row) for row in cur.fetchall()]


# --- append-only event tables ----------------------------------------------


def insert_triage_decision(conn: psycopg.Connection, event: TriageDecision) -> TriageDecision:
    params = event.model_dump(
        include={
            "message_id",
            "account_id",
            "label",
            "reason",
            "confidence",
            "model",
            "prompt_version",
            "created_at",
        }
    )
    params["trajectory"] = _jsonb(event.trajectory)
    return _one(
        conn,
        """
        insert into triage_decisions (
            message_id, account_id, label, reason, confidence, model,
            prompt_version, trajectory, created_at
        ) values (
            %(message_id)s, %(account_id)s, %(label)s, %(reason)s, %(confidence)s,
            %(model)s, %(prompt_version)s, %(trajectory)s, coalesce(%(created_at)s, now())
        )
        returning *
        """,
        params,
        TriageDecision,
    )


def insert_draft(conn: psycopg.Connection, event: Draft) -> Draft:
    params = event.model_dump(
        include={
            "thread_id",
            "trigger_message_id",
            "kind",
            "body",
            "rationale",
            "model",
            "prompt_version",
            "predicted_decision",
            "prediction_confidence",
            "created_at",
        }
    )
    params["trajectory"] = _jsonb(event.trajectory)
    return _one(
        conn,
        """
        insert into drafts (
            thread_id, trigger_message_id, kind, body, rationale, model, prompt_version,
            trajectory, predicted_decision, prediction_confidence, created_at
        ) values (
            %(thread_id)s, %(trigger_message_id)s, %(kind)s, %(body)s, %(rationale)s,
            %(model)s, %(prompt_version)s, %(trajectory)s, %(predicted_decision)s,
            %(prediction_confidence)s, coalesce(%(created_at)s, now())
        )
        returning *
        """,
        params,
        Draft,
    )


def insert_decision(conn: psycopg.Connection, event: Decision) -> Decision:
    params = event.model_dump(
        include={
            "draft_id",
            "label",
            "final_body",
            "edit_category",
            "feedback",
            "source",
            "created_at",
        }
    )
    params["diff"] = _jsonb(event.diff)
    params["judge"] = _jsonb(event.judge)
    return _one(
        conn,
        """
        insert into decisions (
            draft_id, label, final_body, edit_category, feedback, diff, judge, source, created_at
        ) values (
            %(draft_id)s, %(label)s, %(final_body)s, %(edit_category)s, %(feedback)s,
            %(diff)s, %(judge)s, %(source)s, coalesce(%(created_at)s, now())
        )
        returning *
        """,
        params,
        Decision,
    )


def insert_outcome(conn: psycopg.Connection, event: Outcome) -> Outcome:
    params = event.model_dump(
        include={"thread_id", "draft_id", "kind", "observed_at", "created_at"}
    )
    params["evidence"] = _jsonb(event.evidence)
    return _one(
        conn,
        """
        insert into outcomes (thread_id, draft_id, kind, observed_at, evidence, created_at)
        values (
            %(thread_id)s, %(draft_id)s, %(kind)s, %(observed_at)s, %(evidence)s,
            coalesce(%(created_at)s, now())
        )
        returning *
        """,
        params,
        Outcome,
    )


def insert_triage_miss(conn: psycopg.Connection, event: TriageMiss) -> TriageMiss:
    return _one(
        conn,
        """
        insert into triage_misses (message_id, detected_via, created_at)
        values (%(message_id)s, %(detected_via)s, coalesce(%(created_at)s, now()))
        returning *
        """,
        event.model_dump(include={"message_id", "detected_via", "created_at"}),
        TriageMiss,
    )


def insert_meeting_facts(conn: psycopg.Connection, facts: list[MeetingFact]) -> list[MeetingFact]:
    """Append one extraction batch. Facts without a `created_at` share a single timestamp, so
    "the newest extraction of a meeting" is the set of its rows with the latest `created_at`."""
    batch_at = datetime.now(UTC)
    out: list[MeetingFact] = []
    for fact in facts:
        params = fact.model_dump(
            include={
                "meeting_id",
                "kind",
                "text",
                "attributed_to",
                "due_hint",
                "model",
                "prompt_version",
                "created_at",
            }
        )
        params["created_at"] = params["created_at"] or batch_at
        out.append(
            _one(
                conn,
                """
                insert into meeting_facts (
                    meeting_id, kind, text, attributed_to, due_hint, model, prompt_version,
                    created_at
                ) values (
                    %(meeting_id)s, %(kind)s, %(text)s, %(attributed_to)s, %(due_hint)s,
                    %(model)s, %(prompt_version)s, %(created_at)s
                )
                returning *
                """,
                params,
                MeetingFact,
            )
        )
    return out
