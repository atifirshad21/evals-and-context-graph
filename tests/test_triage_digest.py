"""Skipped-message digest and manual-reply miss detection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from relay import repo
from relay.models import Account, Message, Thread, TriageDecision, TriageMiss
from relay.triage.digest import detect_misses, skipped_digest

NOW = datetime.now(UTC)


def ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


def add(conn, account, thread_key, mid, direction, sent_at, subject="Subject", **kw):
    thread = repo.upsert_thread(
        conn, Thread(account_id=account.id, provider_thread_id=thread_key, subject=subject)
    )
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id=mid,
            direction=direction,
            from_email=kw.pop("from_email", "alice@example.test")
            if direction == "inbound"
            else account.email,
            to_emails=[account.email],
            sent_at=sent_at,
            **kw,
        ),
    )


def decide(conn, account, message, label, reason="because", created_at=None):
    return repo.insert_triage_decision(
        conn,
        TriageDecision(
            message_id=message.id,
            account_id=account.id,
            label=label,
            reason=reason,
            created_at=created_at,
        ),
    )


def miss_rows(conn):
    return conn.execute("select message_id, detected_via from triage_misses").fetchall()


@pytest.fixture
def account(conn):
    return repo.upsert_account(conn, Account(email="me@example.test"))


def test_digest_lists_recent_skips_with_sender_subject_reason(conn, account):
    ignored = add(
        conn, account, "t1", "m1", "inbound", ago(0.5), subject="Big sale", from_email="a@shop.test"
    )
    notified = add(conn, account, "t2", "m2", "inbound", ago(0.4), subject="Invitation: Sync")
    needs_reply = add(conn, account, "t3", "m3", "inbound", ago(0.3), subject="Quick question")
    old = add(conn, account, "t4", "m4", "inbound", ago(5), subject="Ancient news")
    decide(conn, account, ignored, "ignore", "Bulk promo mail.")
    decide(conn, account, notified, "notify", "Calendar invitation.")
    decide(conn, account, needs_reply, "draft_reply")
    decide(conn, account, old, "ignore", created_at=ago(5))

    text = skipped_digest(conn, account.email, days=1)

    assert "2 message(s)" in text
    assert "a@shop.test" in text and "Big sale" in text and "Bulk promo mail." in text
    assert "Invitation: Sync" in text and "Calendar invitation." in text
    assert "[ignore]" in text and "[notify]" in text
    assert "Quick question" not in text and "Ancient news" not in text
    # newest message first
    assert text.index("Invitation: Sync") < text.index("Big sale")


def test_digest_uses_the_latest_decision_per_message(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(0.5), subject="Flip-flop")
    decide(conn, account, msg, "ignore", created_at=ago(0.4))
    decide(conn, account, msg, "draft_reply", created_at=ago(0.2))
    assert "Flip-flop" not in skipped_digest(conn, account.email)


def test_digest_when_nothing_skipped(conn, account):
    assert "nothing skipped" in skipped_digest(conn, account.email)


def test_ignored_message_followed_by_user_reply_is_one_miss_and_idempotent(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "ignore")

    assert detect_misses(conn, account.email) == 1
    assert miss_rows(conn) == [(msg.id, "manual_reply")]
    assert detect_misses(conn, account.email) == 0
    assert len(miss_rows(conn)) == 1


def test_notified_message_followed_by_reply_is_a_miss(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "notify")
    assert detect_misses(conn, account.email) == 1


def test_no_miss_without_a_later_user_reply(conn, account):
    skipped = add(conn, account, "t1", "m1", "inbound", ago(3))
    decide(conn, account, skipped, "ignore")
    # A reply that predates the skipped message is not a reply to it.
    earlier = add(conn, account, "t2", "m2", "outbound", ago(5))
    later_inbound = add(conn, account, "t2", "m3", "inbound", ago(3))
    decide(conn, account, later_inbound, "ignore")
    # Another inbound message after the skipped one is not the user's reply either.
    add(conn, account, "t1", "m4", "inbound", ago(2))
    assert earlier.id is not None
    assert detect_misses(conn, account.email) == 0
    assert miss_rows(conn) == []


def test_replied_messages_the_agent_did_not_skip_are_not_misses(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "draft_reply")
    assert detect_misses(conn, account.email) == 0


def test_a_later_reply_label_overrides_an_earlier_skip(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "ignore", created_at=ago(2.5))
    decide(conn, account, msg, "draft_reply", created_at=ago(2.4))
    assert detect_misses(conn, account.email) == 0


def test_existing_miss_row_is_not_duplicated(conn, account):
    msg = add(conn, account, "t1", "m1", "inbound", ago(3))
    add(conn, account, "t1", "m2", "outbound", ago(2))
    decide(conn, account, msg, "ignore")
    repo.insert_triage_miss(conn, TriageMiss(message_id=msg.id, detected_via="digest_flag"))
    assert detect_misses(conn, account.email) == 0
    assert len(miss_rows(conn)) == 1
