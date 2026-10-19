from datetime import UTC, datetime

import psycopg
import pytest

from relay import repo
from relay.models import (
    Account,
    Decision,
    Draft,
    Meeting,
    Message,
    Outcome,
    Thread,
    TriageDecision,
    TriageMiss,
)


def count(conn, table, where="true", params=()):
    return conn.execute(f"select count(*) from {table} where {where}", params).fetchone()[0]


def test_upsert_account_and_thread_are_idempotent(conn):
    a1 = repo.upsert_account(conn, Account(email="me@example.test"))
    a2 = repo.upsert_account(conn, Account(email="me@example.test", display_name="Me"))
    assert a1.id == a2.id and a2.display_name == "Me"
    # A later upsert without a display name must not erase it.
    assert repo.upsert_account(conn, Account(email="me@example.test")).display_name == "Me"

    t1 = repo.upsert_thread(conn, Thread(account_id=a1.id, provider_thread_id="t"))
    t2 = repo.upsert_thread(
        conn,
        Thread(
            account_id=a1.id,
            provider_thread_id="t",
            subject="Hi",
            last_message_at=datetime(2024, 1, 2, tzinfo=UTC),
        ),
    )
    assert t1.id == t2.id and t2.subject == "Hi"
    assert count(conn, "accounts") == 1 and count(conn, "threads") == 1


def test_upsert_message_twice_does_not_duplicate(conn, seed):
    account, thread, message = seed
    again = repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id="m-1",
            direction="inbound",
            labels=["INBOX", "UNREAD"],
            raw={"id": "m-1"},
        ),
    )
    assert again.id == message.id
    assert again.labels == ["INBOX", "UNREAD"]
    assert again.raw == {"id": "m-1"}
    # Fields not supplied on the second sync keep their first-seen values.
    assert again.from_email == "alice@example.test"
    assert count(conn, "messages") == 1


def test_same_provider_message_id_allowed_across_accounts(conn, seed):
    account, thread, _ = seed
    other = repo.upsert_account(conn, Account(email="other@example.test"))
    other_thread = repo.upsert_thread(conn, Thread(account_id=other.id, provider_thread_id="t-1"))
    repo.upsert_message(
        conn,
        Message(
            thread_id=other_thread.id,
            account_id=other.id,
            provider_message_id="m-1",
            direction="inbound",
        ),
    )
    assert count(conn, "messages") == 2


def test_upsert_meeting_is_idempotent_on_source_id(conn):
    m1 = repo.upsert_meeting(conn, Meeting(source_id="g-1", title="Intro", raw={"a": 1}))
    m2 = repo.upsert_meeting(
        conn,
        Meeting(source_id="g-1", title="Intro call", participant_emails=["a@example.test"]),
    )
    assert m1.id == m2.id
    assert m2.title == "Intro call" and m2.source == "granola"
    assert m2.participant_emails == ["a@example.test"]
    assert count(conn, "meetings") == 1


def test_fetch_thread_messages_orders_by_sent_at(conn, seed):
    account, thread, _ = seed
    for pid, day in [("m-late", 9), ("m-early", 2), ("m-mid", 5)]:
        repo.upsert_message(
            conn,
            Message(
                thread_id=thread.id,
                account_id=account.id,
                provider_message_id=pid,
                direction="outbound",
                sent_at=datetime(2024, 3, day, tzinfo=UTC),
            ),
        )
    ids = [m.provider_message_id for m in repo.fetch_thread_messages(conn, thread.id)]
    # seed's own message is dated 2024-03-04
    assert ids == ["m-early", "m-1", "m-mid", "m-late"]


def test_insert_event_rows_round_trip(conn, seed):
    account, thread, message = seed
    triage = repo.insert_triage_decision(
        conn,
        TriageDecision(
            message_id=message.id,
            account_id=account.id,
            label="draft_reply",
            confidence=0.9,
            trajectory={"looked_at": ["thread"]},
        ),
    )
    draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=thread.id,
            trigger_message_id=message.id,
            kind="reply",
            body="Thanks!",
            predicted_decision="accept",
            prediction_confidence=0.7,
            trajectory=[{"tool": "search"}],
        ),
    )
    decision = repo.insert_decision(
        conn,
        Decision(draft_id=draft.id, label="edit", edit_category="style_tone", diff={"ops": []}),
    )
    outcome = repo.insert_outcome(
        conn, Outcome(thread_id=thread.id, draft_id=draft.id, kind="replied", evidence={"x": 1})
    )
    miss = repo.insert_triage_miss(
        conn, TriageMiss(message_id=message.id, detected_via="manual_reply")
    )
    for row in (triage, draft, decision, outcome, miss):
        assert row.id is not None and row.created_at is not None
    assert triage.trajectory == {"looked_at": ["thread"]}
    assert draft.trajectory == [{"tool": "search"}]
    assert decision.source == "inbox" and decision.diff == {"ops": []}


def test_check_constraints_reject_bad_values(conn, seed):
    _, thread, _ = seed
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            "insert into drafts (thread_id, kind, body) values (%s, 'bogus', 'x')", (thread.id,)
        )
