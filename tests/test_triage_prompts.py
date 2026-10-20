"""Prompt payload builder: pure functions, no database, no model."""

from __future__ import annotations

from uuid import uuid4

from relay.models import Message
from relay.triage.prompts import AUTOMATED_SENDER_NOTE, PROMPT_VERSION, build_payload
from relay.triage.rules import TriageContext


def msg(**kw) -> Message:
    base = {
        "thread_id": uuid4(),
        "account_id": uuid4(),
        "provider_message_id": "m",
        "direction": "inbound",
        "from_email": "alice@example.test",
        "labels": ["INBOX"],
        "body_text": "hello",
    }
    return Message(**{**base, **kw})


def test_prompt_version_bumped():
    assert PROMPT_VERSION == "triage-v3"
    assert build_payload(msg(), TriageContext(), []).prompt_version == "triage-v3"


def test_automated_sender_gets_the_decide_for_yourself_line():
    payload = build_payload(msg(from_email="notifications@app.bamboohr.test"), TriageContext(), [])
    assert AUTOMATED_SENDER_NOTE in payload.user
    assert "Sender is an automated address; decide whether the content needs a human reply" in (
        payload.user
    )
    assert "interview scheduling request" in payload.user


def test_person_sender_does_not_get_the_line():
    assert AUTOMATED_SENDER_NOTE not in build_payload(msg(), TriageContext(), []).user
