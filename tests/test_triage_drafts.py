"""Gmail drafts are not mail the user sent: they must not count anywhere in triage."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from relay import repo
from relay.models import Account, Message, Thread, TriageDecision
from relay.triage.backfill import NO_REPLY, build_labeled_set
from relay.triage.context import is_known_sender
from relay.triage.digest import detect_misses
from relay.triage.followups import find_followup_candidates
from relay.triage.graph import triage_message
from relay.triage.prompts import TriageOutput

NOW = datetime.now(UTC)


def ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


class Stub:
    model_name = "stub"

    def __init__(self):
        self.payloads = []

    def invoke(self, payload):
        self.payloads.append(payload)
        return TriageOutput(label="notify", reason="Fine.", confidence=0.5)


def add(conn, account, thread_key, mid, direction, sent_at, labels=None, peer="alice@example.test"):
    thread = repo.upsert_thread(
        conn, Thread(account_id=account.id, provider_thread_id=thread_key, subject="S")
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
            labels=labels if labels is not None else ["INBOX"],
            body_text=mid,
        ),
    )


@pytest.fixture
def account(conn):
    return repo.upsert_account(conn, Account(email="me@example.test"))


def test_a_draft_labelled_outbound_message_does_not_count_anywhere(conn, account):
    # Known-sender history: a draft to bob, and nothing else.
    add(conn, account, "tb", "draft-bob", "outbound", ago(40), ["DRAFT"], peer="bob@example.test")
    assert is_known_sender(conn, "bob@example.test", None) is False
    assert is_known_sender(conn, "bob@example.test", ago(1)) is False
    # A real sent message to carol does count (control).
    add(conn, account, "tc", "sent-carol", "outbound", ago(40), ["SENT"], peer="carol@example.test")
    assert is_known_sender(conn, "carol@example.test", None) is True

    # Thread context + backfill truth + misses: inbound from alice with only a draft reply.
    inbound = add(conn, account, "ta", "a-in", "inbound", ago(30))
    draft = add(conn, account, "ta", "a-draft", "outbound", ago(29), ["DRAFT"])

    stub = Stub()
    decision = triage_message(conn, inbound.id, model=stub, dry_run=True)
    assert decision.trajectory["ctx"]["sender_known"] is False
    assert decision.trajectory["ctx"]["prior_outbound_in_thread"] == 0
    assert str(draft.id) not in decision.trajectory["messages_read"]

    later = add(conn, account, "ta", "a-in2", "inbound", ago(20))
    decision = triage_message(conn, later.id, model=stub, dry_run=True)
    assert decision.trajectory["ctx"]["prior_outbound_in_thread"] == 0
    assert "a-draft" not in stub.payloads[-1].user
    assert "prior_user_messages_in_thread: 0" in stub.payloads[-1].user

    truth = {c.message_id: c.truth for c in build_labeled_set(conn, account.email)}
    assert truth[inbound.id] == NO_REPLY

    repo.insert_triage_decision(
        conn,
        TriageDecision(message_id=inbound.id, account_id=account.id, label="ignore", reason="x"),
    )
    assert detect_misses(conn, account.email) == 0

    # Follow-ups: a thread whose newest message is a draft after the other party's
    # message is not "user spoke last"; a real outbound followed by a draft still is.
    person = conn.execute("insert into people (name) values ('D') returning id").fetchone()[0]
    conn.execute(
        "insert into person_emails (email, person_id) values ('dana@example.test', %s)", (person,)
    )
    add(conn, account, "td", "d-in", "inbound", ago(20), peer="dana@example.test")
    add(conn, account, "td", "d-draft", "outbound", ago(10), ["DRAFT"], peer="dana@example.test")
    assert find_followup_candidates(conn, account.email, dry_run=True) == []

    sent = add(
        conn, account, "td", "d-sent", "outbound", ago(12), ["SENT"], peer="dana@example.test"
    )
    found = find_followup_candidates(conn, account.email, dry_run=True)
    assert [c.message_id for c in found] == [sent.id]
