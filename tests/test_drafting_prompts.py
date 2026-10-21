"""Drafting prompt: version, payload contents, structured output schema."""

from __future__ import annotations

import pydantic
import pytest

from relay.drafting.context import Exemplar, gather
from relay.drafting.prompts import (
    DRAFT_PROMPT_VERSION,
    SYSTEM_PROMPT,
    DraftOutput,
    build_payload,
)
from relay.drafting.style import DEFAULT_STYLE_PROFILE, insert_style_profile
from test_drafting_support import add_feedback, add_message, add_thread, day, seed_world


def test_version_and_system_prompt_rules():
    assert DRAFT_PROMPT_VERSION == "draft-v4"
    for phrase in ("first person", "[date]", "rationale", "<style_profile>", "<exemplars>"):
        assert phrase in SYSTEM_PROMPT
    # the voice rules moved out of the system prompt into the style profile
    for moved in ("I hope this finds you well", "bullet", "No filler openers"):
        assert moved not in SYSTEM_PROMPT
        assert moved in DEFAULT_STYLE_PROFILE
    assert (
        "Any sentence about what the user has done, built, decided, or will do must trace to a "
        "context item (message, meeting fact, person page, preference). If it does not, do not "
        "write it: leave a bracketed placeholder and add a question. Never describe the user's "
        "own work from assumption."
    ) in " ".join(SYSTEM_PROMPT.split())
    assert "list the context tag it rests on" in " ".join(SYSTEM_PROMPT.split())


def _earlier_note_to_alice(conn, w):
    t = add_thread(conn, w.me, "t-earlier", "Earlier")
    add_message(conn, w.me, t, "earlier", "outbound", day(-30), "Earlier note to Alice",
                to_emails=["alice@example.test"])  # fmt: skip


def test_payload_contains_every_kind_of_context(conn):
    w = seed_world(conn)
    _earlier_note_to_alice(conn, w)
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
        '<exemplar tag="style-1" kind="to_counterpart"',
        "Earlier note to Alice",
        "<style_profile>",
        "## Openers",
        "<exemplars",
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


def test_payload_style_block_is_the_default_until_a_profile_is_stored(conn):
    w = seed_world(conn)
    p = build_payload(gather(conn, w.thread.id), "reply", None)
    assert f"<style_profile>\n{DEFAULT_STYLE_PROFILE.strip()}\n</style_profile>" in p.user
    insert_style_profile(conn, w.me.email, "## Openers\nCustom voice rule.")
    p = build_payload(gather(conn, w.thread.id), "reply", None)
    assert "<style_profile>\n## Openers\nCustom voice rule.\n</style_profile>" in p.user
    assert "No filler openers" not in p.user
    # a replay as of an earlier date still sees the default
    past = build_payload(gather(conn, w.thread.id, as_of=day(1)), "reply", None)
    assert "Custom voice rule." not in past.user and "## Openers" in past.user


def test_payload_renders_each_exemplar_kind(conn):
    w = seed_world(conn)
    bundle = gather(conn, w.thread.id)
    bundle.style_samples = [
        Exemplar(kind="to_counterpart", text="Mail to her", counterpart="alice@example.test",
                 sent_at=day(-3), source_id=w.m1.id),
        Exemplar(kind="similar_inbound", text="My reply", counterpart="carol@example.test",
                 sent_at=day(-4), source_id=w.m2.id, prompt_snippet="Their question"),
        Exemplar(kind="before_after", text="What I sent", counterpart="dan@example.test",
                 sent_at=day(-5), source_id=w.m3.id, draft="What the agent wrote",
                 final="What I sent"),
    ]  # fmt: skip
    user = build_payload(bundle, "reply", None).user
    assert '<exemplar tag="style-1" kind="to_counterpart"' in user and "Mail to her" in user
    assert '<exemplar tag="style-2" kind="similar_inbound"' in user
    assert "<they_wrote>\nTheir question\n</they_wrote>" in user
    assert "<user_replied>\nMy reply\n</user_replied>" in user
    assert '<exemplar tag="style-3" kind="before_after"' in user
    assert "agent draft → what the user actually sent" in user
    assert "<agent_draft>\nWhat the agent wrote\n</agent_draft>" in user
    assert "<user_sent>\nWhat I sent\n</user_sent>" in user
    bundle.style_samples = []
    assert "<exemplars" in build_payload(bundle, "reply", None).user  # block stays, says (none)
