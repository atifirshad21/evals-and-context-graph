"""Prompt payload builder: pure functions, no database, no model."""

from __future__ import annotations

from uuid import uuid4

from relay.models import Message
from relay.triage.prompts import (
    AUTOMATED_SENDER_NOTE,
    PREFERENCES_NOTE,
    PROMPT_VERSION,
    build_payload,
)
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
    assert PROMPT_VERSION == "triage-v4"
    assert build_payload(msg(), TriageContext(), []).prompt_version == "triage-v4"


def test_automated_sender_gets_the_decide_for_yourself_line():
    payload = build_payload(msg(from_email="notifications@app.bamboohr.test"), TriageContext(), [])
    assert AUTOMATED_SENDER_NOTE in payload.user
    assert "Sender is an automated address; decide whether the content needs a human reply" in (
        payload.user
    )
    assert "interview scheduling request" in payload.user


def test_person_sender_does_not_get_the_line():
    assert AUTOMATED_SENDER_NOTE not in build_payload(msg(), TriageContext(), []).user


def test_preferences_block_only_when_there_are_some():
    from datetime import UTC, datetime

    from relay.preferences import Preference

    assert "user_preferences" not in build_payload(msg(), TriageContext(), []).user
    assert "user_preferences" not in build_payload(msg(), TriageContext(), [], []).user
    prefs = [
        Preference(
            "ignore_reason",
            "ignore: school newsletters",
            datetime(2026, 9, 1, tzinfo=UTC),
            "school@example.test",
            "Term dates",
        )
    ]
    user = build_payload(msg(), TriageContext(), [], prefs).user
    assert "What the user has told the agent" in user
    assert "ignore_reason [school@example.test]: ignore: school newsletters" in user
    assert PREFERENCES_NOTE in user
