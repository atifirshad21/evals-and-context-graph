"""Drafting prompt: version, payload contents, structured output schema."""

from __future__ import annotations

import pydantic
import pytest

from relay.drafting.context import gather
from relay.drafting.prompts import (
    DRAFT_PROMPT_VERSION,
    SYSTEM_PROMPT,
    DraftOutput,
    build_payload,
)
from test_drafting_support import add_feedback, add_message, add_thread, day, seed_world


def test_version_and_system_prompt_rules():
    assert DRAFT_PROMPT_VERSION == "draft-v3"
    for phrase in ("first person", "I hope this finds you well", "bullet", "[date]", "rationale"):
        assert phrase in SYSTEM_PROMPT


def test_payload_contains_every_kind_of_context(conn):
    w = seed_world(conn)
    p = build_payload(gather(conn, w.thread.id), "reply", None)

    assert p.prompt_version == DRAFT_PROMPT_VERSION
    assert "Pat Doe <me@example.test>" in p.system  # writes as the account's display name
    for needle in (
        "kind: reply",
        "to: alice@example.test",
        "name: Alice Smith",
        "company: Acme",
        'tag="msg-3"',
        "How about Thursday at 3pm",
        "thread-1",
        "Contract renewal",
        'tag="meeting-1"',
        "Orion room",
        "decision-1",
        "edit (missing_context)",
        'tag="style-1"',
    ):
        assert needle in p.user, needle
    assert "half-written draft" not in p.user  # drafts never reach the model
    assert "<user_feedback>" not in p.user


def test_feedback_and_previous_draft_are_included_on_a_redraft(conn):
    w = seed_world(conn)
    p = build_payload(
        gather(conn, w.thread.id), "reply", "Offer Friday", previous_body="Thursday works."
    )
    assert "<user_feedback>" in p.user and "Offer Friday" in p.user
    assert "<previous_draft>\nThursday works.\n</previous_draft>" in p.user


def test_followup_payload_and_name_fallback(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me2, "t-fu", "Still interested?")
    add_message(conn, w.me2, t, "fu1", "outbound", day(2), "Any update?",
                to_emails=["dana@example.test"])  # fmt: skip
    p = build_payload(gather(conn, t.id), "followup", None)
    assert "kind: followup" in p.user and "to: dana@example.test" in p.user
    assert "not a known person record" in p.user
    assert "me2 <me2@example.test>" in p.system


def test_long_threads_are_clipped(conn):
    w = seed_world(conn)
    for i in range(20):
        add_message(conn, w.me, w.thread, f"long{i}", "inbound", day(10 + i), f"msg number {i}")
    p = build_payload(gather(conn, w.thread.id), "reply", None)
    assert "earlier messages omitted" in p.user
    assert p.user.count("<message tag=") == 12


def test_draft_output_schema():
    ok = DraftOutput(
        body="b", rationale="r", context_used=[], predicted_decision="rewrite",
        prediction_confidence=0.2,
    )  # fmt: skip
    assert ok.predicted_decision == "rewrite"
    with pytest.raises(pydantic.ValidationError):
        DraftOutput(body="b", rationale="r", context_used=[], predicted_decision="send",
                    prediction_confidence=0.2)  # fmt: skip


def test_payload_includes_the_preferences_block_only_when_there_are_some(conn):
    w = seed_world(conn)
    empty = build_payload(gather(conn, w.thread.id), "reply", None)
    assert "What the user has told the agent" not in empty.user
    assert "user_preferences" not in empty.user

    add_feedback(conn, w.thread, "ignore", "from now on never draft for school emails", day(-2))
    add_feedback(conn, w.thread, "ignore", "ignore: family matter", day(-3))
    p = build_payload(gather(conn, w.thread.id), "reply", None)
    assert "What the user has told the agent" in p.user
    assert "instruction [alice@example.test]: from now on never draft for school emails" in p.user
    assert "ignore_reason [alice@example.test]: ignore: family matter" in p.user
    assert "Follow standing instructions. If an ignore reason says this kind of thread " in p.user
    assert "keep the draft minimal." in p.user
    assert p.user.index("from now on never") < p.user.index("ignore: family matter")
