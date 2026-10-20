"""Silence detector for draft_followup."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from relay import repo
from relay.models import Account, Message, Thread, TriageDecision
from relay.triage.followups import find_followup_candidates

NOW = datetime.now(UTC)


def ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


def add(conn, account, thread_key, mid, direction, sent_at, peer="alice@example.test", body=None):
    thread = repo.upsert_thread(
        conn,
        Thread(account_id=account.id, provider_thread_id=thread_key, subject=f"S {thread_key}"),
    )
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id=mid,
            direction=direction,
            from_email=peer if direction == "inbound" else account.email,
            to_emails=[account.email] if direction == "inbound" else [peer],
            sent_at=sent_at,
            body_text=mid if body is None else body,
        ),
    )


def make_known(conn, email):
    person = conn.execute("insert into people (name) values ('P') returning id").fetchone()[0]
    conn.execute("insert into person_emails (email, person_id) values (%s, %s)", (email, person))


@pytest.fixture
def account(conn):
    return repo.upsert_account(conn, Account(email="me@example.test"))


def count_followups(conn):
    return conn.execute(
        "select count(*) from triage_decisions where label = 'draft_followup'"
    ).fetchone()[0]


def test_user_spoke_last_ten_days_ago_to_known_person_is_candidate(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(12))
    last = add(conn, account, "t1", "out1", "outbound", ago(10))

    found = find_followup_candidates(conn, account.email, silence_days=7)

    assert [c.message_id for c in found] == [last.id]
    cand = found[0]
    assert cand.thread_id == last.thread_id and cand.days_silent == 10
    d = cand.decision
    assert d is not None and d.id is not None
    assert d.label == "draft_followup"
    assert d.model == "rule:silence"
    assert d.message_id == last.id
    assert "10 days" in d.reason
    assert d.trajectory["rule"] == "rule:silence"
    assert len(d.trajectory["messages_read"]) == 2
    assert count_followups(conn) == 1


def test_known_because_user_replied_to_them_earlier(conn, account):
    # alice is not in person_emails, but the user has emailed her in this thread.
    add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "out1", "outbound", ago(10))
    assert len(find_followup_candidates(conn, account.email)) == 1


def test_other_party_sent_last_is_not_a_candidate(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "out1", "outbound", ago(12))
    add(conn, account, "t1", "in1", "inbound", ago(10))
    assert find_followup_candidates(conn, account.email) == []
    assert count_followups(conn) == 0


def test_not_silent_long_enough(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(5))
    add(conn, account, "t1", "out1", "outbound", ago(3))
    assert find_followup_candidates(conn, account.email, silence_days=7, dry_run=True) == []
    assert len(find_followup_candidates(conn, account.email, silence_days=2, dry_run=True)) == 1


def test_outbound_only_thread_with_no_inbound_is_not_a_candidate(conn, account):
    add(conn, account, "t1", "out1", "outbound", ago(10), peer="cold@example.test")
    assert find_followup_candidates(conn, account.email) == []


def test_inbound_from_unknown_sender_does_not_qualify(conn, account):
    # Unknown sender, and the user never wrote to them before this thread ended
    # with a message to someone else.
    add(conn, account, "t1", "in1", "inbound", ago(12), peer="stranger@example.test")
    add(conn, account, "t1", "out1", "outbound", ago(10), peer="someone-else@example.test")
    assert find_followup_candidates(conn, account.email) == []


def test_running_twice_does_not_duplicate(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "out1", "outbound", ago(10))

    first = find_followup_candidates(conn, account.email)
    second = find_followup_candidates(conn, account.email)

    assert first[0].decision is not None and not first[0].already_recorded
    assert second[0].decision is None and second[0].already_recorded
    assert count_followups(conn) == 1


def test_new_outbound_after_a_followup_gets_its_own_decision(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(30))
    add(conn, account, "t1", "out1", "outbound", ago(20))
    find_followup_candidates(conn, account.email)
    add(conn, account, "t1", "out2", "outbound", ago(10))
    find_followup_candidates(conn, account.email)
    assert count_followups(conn) == 2


def test_dry_run_inserts_nothing(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "out1", "outbound", ago(10))
    found = find_followup_candidates(conn, account.email, dry_run=True)
    assert len(found) == 1 and found[0].decision is None
    assert count_followups(conn) == 0


def test_other_accounts_threads_are_ignored(conn, account):
    other = repo.upsert_account(conn, Account(email="other@example.test"))
    make_known(conn, "alice@example.test")
    add(conn, other, "t1", "in1", "inbound", ago(12))
    add(conn, other, "t1", "out1", "outbound", ago(10))
    assert find_followup_candidates(conn, account.email) == []


def test_concurrent_run_logging_the_same_followup_is_treated_as_already_recorded(
    conn, fresh_db, account, monkeypatch
):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(12))
    last = add(conn, account, "t1", "out1", "outbound", ago(10))

    real_insert = repo.insert_triage_decision

    def racing_insert(c, event):
        # Another process commits the same follow-up between our check and our insert.
        with psycopg.connect(fresh_db[1], autocommit=True) as other:
            real_insert(
                other,
                TriageDecision(
                    message_id=last.id,
                    account_id=account.id,
                    label="draft_followup",
                    reason="other process",
                ),
            )
        return real_insert(c, event)

    monkeypatch.setattr("relay.triage.followups.repo.insert_triage_decision", racing_insert)

    with conn.transaction():  # an outer transaction must survive the violation
        found = find_followup_candidates(conn, account.email)
        assert count_followups(conn) == 1
    assert len(found) == 1
    assert found[0].already_recorded and found[0].decision is None
    assert count_followups(conn) == 1


REACTION = "\U0001f44d\n\nAtif Irshad reacted via Gmail <https://www.google.com/gmail/about/>"


def test_a_reaction_is_not_the_users_last_word(conn, account):
    make_known(conn, "alice@example.test")
    # alice wrote, the user only reacted: the user did not "speak last".
    add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "react", "outbound", ago(10), body=REACTION)
    assert find_followup_candidates(conn, account.email, silence_days=7, dry_run=True) == []

    # A bare emoji is the same.
    add(conn, account, "t2", "in2", "inbound", ago(12))
    add(conn, account, "t2", "emoji", "outbound", ago(10), body="\U0001f44d")
    assert find_followup_candidates(conn, account.email, silence_days=7, dry_run=True) == []


def test_a_reaction_after_the_users_real_last_message_does_not_hide_it(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(15))
    real = add(conn, account, "t1", "out1", "outbound", ago(12), body="Can you send the deck?")
    add(conn, account, "t1", "react", "outbound", ago(2), body=REACTION)

    found = find_followup_candidates(conn, account.email, silence_days=7, dry_run=True)

    assert [c.message_id for c in found] == [real.id]
    assert found[0].days_silent == 12


def test_thread_silent_beyond_max_silence_days_is_excluded(conn, account):
    make_known(conn, "alice@example.test")
    add(conn, account, "t1", "in1", "inbound", ago(50))
    last = add(conn, account, "t1", "out1", "outbound", ago(45))

    assert find_followup_candidates(conn, account.email, dry_run=True) == []

    found = find_followup_candidates(conn, account.email, max_silence_days=60, dry_run=True)
    assert [c.message_id for c in found] == [last.id]
    assert found[0].days_silent == 45


def test_thread_whose_last_inbound_was_ignored_is_excluded(conn, account):
    make_known(conn, "alice@example.test")
    inbound = add(conn, account, "t1", "in1", "inbound", ago(12))
    add(conn, account, "t1", "out1", "outbound", ago(10))
    repo.insert_triage_decision(
        conn,
        TriageDecision(
            message_id=inbound.id, account_id=account.id, label="ignore", reason="closed"
        ),
    )
    assert find_followup_candidates(conn, account.email, dry_run=True) == []

    # A different last-inbound decision (not ignore) leaves the thread a candidate.
    add(conn, account, "t2", "in2", "inbound", ago(12))
    add(conn, account, "t2", "out2", "outbound", ago(10))
    other = add(conn, account, "t2", "in2b", "inbound", ago(11))
    repo.insert_triage_decision(
        conn,
        TriageDecision(
            message_id=other.id, account_id=account.id, label="draft_reply", reason="r"
        ),
    )
    found = find_followup_candidates(conn, account.email, dry_run=True)
    assert [c.subject for c in found] == ["S t2"]
