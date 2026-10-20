"""Reaction detection: an emoji reaction is not a reply and not "the user sent something"."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from relay import repo
from relay.models import Account, Message, Thread
from relay.triage.context import is_known_sender, is_reaction_body, is_reaction_sql

NOW = datetime.now(UTC)
REACTION_BODY = (
    "\U0001f44d\n\nAtif Irshad reacted via Gmail "
    "<https://www.google.com/gmail/about/?utm_source=emojireactionemail>"
)

CASES = [
    (REACTION_BODY, True),
    ("Someone REACTED VIA GMAIL to your message", True),  # case-insensitive
    ("\U0001f44d", True),  # bare emoji
    ("  \U0001f44d\n", True),  # stripped before measuring
    ("❤️", True),  # emoji plus variation selector: two characters
    ("ok", True),  # 1-2 characters is the rule, whatever they are
    ("yes", False),
    ("Sounds good, see you then.", False),
    ("", False),  # an empty body is not a reaction (attachment-only reply)
    ("   \n", False),
    (None, False),
]


@pytest.mark.parametrize(("body", "expected"), CASES)
def test_python_and_sql_agree_on_what_a_reaction_is(conn, body, expected):
    assert is_reaction_body(body) is expected
    row = conn.execute(
        f"select {is_reaction_sql('m')} from (select 'outbound'::text as direction, "
        "%s::text as body_text) m",
        (body,),
    ).fetchone()
    assert row[0] is expected


def test_inbound_mail_is_never_a_reaction(conn):
    row = conn.execute(
        f"select {is_reaction_sql('m')} from (select 'inbound'::text as direction, "
        "'\U0001f44d'::text as body_text) m"
    ).fetchone()
    assert row[0] is False


def _outbound(conn, account, to, body, key="t0"):
    thread = repo.upsert_thread(
        conn, Thread(account_id=account.id, provider_thread_id=key, subject="S")
    )
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id=f"{key}-out",
            direction="outbound",
            from_email=account.email,
            to_emails=[to],
            sent_at=NOW - timedelta(days=3),
            body_text=body,
        ),
    )


def test_a_reaction_does_not_make_a_sender_known(conn):
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    _outbound(conn, account, "bob@example.test", REACTION_BODY, key="t1")
    _outbound(conn, account, "carol@example.test", "\U0001f44d", key="t2")
    _outbound(conn, account, "dave@example.test", "Thanks Dave, will do.", key="t3")

    assert is_known_sender(conn, "bob@example.test", None) is False
    assert is_known_sender(conn, "carol@example.test", None) is False
    assert is_known_sender(conn, "dave@example.test", None) is True
