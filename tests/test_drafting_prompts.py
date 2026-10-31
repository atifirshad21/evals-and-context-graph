"""Drafting prompt: version, payload contents, structured output schema."""

from __future__ import annotations

import pydantic
import pytest

from relay.drafting.context import Exemplar, gather
from relay.drafting.prompts import (
    DRAFT_PROMPT_VERSION,
    SYSTEM_PROMPT,
    Checks,
    DraftOutput,
    UserClaim,
    build_payload,
    normalize_output,
)
from relay.drafting.style import DEFAULT_STYLE_PROFILE, insert_style_profile
from test_drafting_support import add_feedback, add_message, add_thread, day, seed_world


def test_version_and_system_prompt_rules():
    assert DRAFT_PROMPT_VERSION == "draft-v10"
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
    flat = " ".join(SYSTEM_PROMPT.split())
    # think before writing: checks first, null-source claims never reach the body
    for phrase in (
        "Fill `checks` first",
        "must not appear in the body",
        "bracketed placeholder that names the fact and add one specific question",
        "obeying every rule listed in `style_rules_applied`",
        "Problems are fixed before the body, never reported after it",
    ):
        assert phrase in flat, phrase
    assert "list the context tag it rests on" not in flat  # moved from rationale into checks
    assert "Do not use it to flag problems" in flat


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


def test_draft_output_generation_order_is_checks_first_rationale_last():
    assert list(DraftOutput.model_fields) == [
        "checks", "body", "questions", "rationale", "context_used",
        "predicted_decision", "prediction_confidence",
    ]  # fmt: skip
    assert list(DraftOutput.model_json_schema()["properties"]) == list(DraftOutput.model_fields)
    assert list(Checks.model_fields) == [
        "user_claims", "style_rules_applied", "already_said_avoided",
    ]  # fmt: skip
    assert list(UserClaim.model_fields) == ["sentence", "source_tag"]


def test_checks_default_to_empty_and_round_trip():
    bare = DraftOutput(
        body="b", rationale="r", context_used=[], predicted_decision="edit",
        prediction_confidence=0.5,
    )  # fmt: skip
    assert bare.checks.user_claims == [] and bare.checks.style_rules_applied == []
    full = DraftOutput(
        checks=Checks(
            user_claims=[
                UserClaim(sentence="Thursday works.", source_tag="msg-3"),
                UserClaim(sentence="I built it.", source_tag=None),
            ],
            style_rules_applied=["No filler openers"],
        ),
        body="Thursday works.", rationale="r", context_used=["msg-3"],
        predicted_decision="edit", prediction_confidence=0.5,
    )  # fmt: skip
    assert DraftOutput.model_validate(full.model_dump()) == full
    assert full.checks.user_claims[1].source_tag is None


def test_normalize_output_keeps_checks_and_still_maps_questions_to_rewrite():
    out = DraftOutput(
        checks=Checks(user_claims=[UserClaim(sentence="x", source_tag=None)]),
        body="b", questions=["Which day?", "  "], rationale="r", context_used=[],
        predicted_decision="accept", prediction_confidence=3.0,
    )  # fmt: skip
    norm = normalize_output(out)
    assert norm.questions == ["Which day?"] and norm.predicted_decision == "rewrite"
    assert norm.prediction_confidence == 1.0 and norm.checks == out.checks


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


def test_style_block_carries_only_the_counterparts_relationship_group(conn):
    from relay.drafting.selfcheck import profile_for

    w = seed_world(conn)
    profile = (
        "# How the user writes\n\n## Openers\n- Start plain.\n\n## By relationship\n\n"
        "### Recruiters\n- Length: typically 20-60 words\n\n"
        "### Friends and family\n- Length: typically 5-15 words\n"
    )
    groups = {"alice@example.test": {"group": "recruiters", "method": "model", "confidence": 0.9}}
    insert_style_profile(conn, w.me.email, profile, {"source": "seed", "groups": groups})
    bundle = gather(conn, w.thread.id)
    assert bundle.style_group == "recruiters"
    user = build_payload(bundle, "reply", None).user
    assert '<style_profile group="recruiters">' in user
    assert "20-60 words" in user and "Friends and family" not in user and "5-15" not in user
    assert "5-15" not in profile_for(bundle)

    bundle.style_profile = profile.replace("Recruiters", "Colleagues")  # a replay override
    bundle.style_group = None
    user = build_payload(bundle, "reply", None).user
    assert "<style_profile>" in user and "By relationship" not in user
    assert "relationship section" in SYSTEM_PROMPT


# --- already said -------------------------------------------------------------------------


def test_already_said_block_follows_the_thread_and_flags_a_counterpart_reply(conn):
    w = seed_world(conn)  # Alice (day 3) wrote after the user's day 1 reply
    p = build_payload(gather(conn, w.thread.id), "reply", None)
    assert 'counterpart_replied_after="true"' in p.user
    assert '<said tag="said-1" sent="' in p.user
    assert (
        p.user.index("</thread>")
        < p.user.index("<already_said")
        < p.user.index("<other_threads_with_counterpart>")
    )
    assert ">Sure, when are you free?</said>" in p.user

    add_message(conn, w.me, w.thread, "o4", "outbound", day(4), "Thursday at 3pm works for me.")
    p = build_payload(gather(conn, w.thread.id), "followup", None)
    assert 'counterpart_replied_after="false"' in p.user
    assert p.user.index('tag="said-1" sent="') < p.user.index('tag="said-2"')
    assert ">Thursday at 3pm works for me.</said>" in p.user.split('tag="said-1"', 1)[1]


def test_already_said_block_is_omitted_when_the_user_wrote_nothing(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-only-in", "Only inbound")
    add_message(conn, w.me, t, "only-in", "inbound", day(1), "Hello there?")
    p = build_payload(gather(conn, t.id), "reply", None)
    assert "<already_said" not in p.user and "<said " not in p.user


def test_system_prompt_teaches_not_to_restate_the_earlier_mail():
    assert DRAFT_PROMPT_VERSION == "draft-v10"
    flat = " ".join(SYSTEM_PROMPT.split())
    for phrase in (
        "Already said:",
        "Everything in <already_said> has reached the counterpart. Do not restate it",
        "respond to their answer, not to the thread's opening",
        "A follow-up nudge is one to three sentences",
        "say in `rationale` that the rest was already sent",
        "`already_said_avoided`",
    ):
        assert phrase in flat, phrase
    # the checks come before the body in the output schema
    assert list(DraftOutput.model_fields)[:2] == ["checks", "body"]


# --- nudge framing ---------------------------------------------------------------------


def _nudged_thread(conn, w, *, rejection=False, key="t-nudge"):
    """Alice wrote (day 0), the user answered (day 1) and nudged once (day 5)."""
    t = add_thread(conn, w.me2, key, "Proposal")
    add_message(conn, w.me2, t, f"{key}-1", "inbound", day(0),
                "We regret to inform you the role is gone." if rejection else "Send it over?",
                to_emails=["me2@example.test"])  # fmt: skip
    add_message(conn, w.me2, t, f"{key}-2", "outbound", day(1), "Here is the proposal.")
    add_message(conn, w.me2, t, f"{key}-3", "outbound", day(5), "Any thoughts on the proposal?")
    return t


def test_followup_task_names_the_unanswered_message_and_the_nudges_sent(conn):
    w = seed_world(conn)
    t = _nudged_thread(conn, w)
    p = build_payload(gather(conn, t.id, as_of=day(12), kind="followup"), "followup", None)

    task = p.user.split("</task>")[0]
    assert "kind: followup\n" in task
    assert "unanswered_message: msg-3 (yours, sent 2026-09-06, no reply for 7 days)" in task
    assert "nudges_already_sent: 1" in task
    assert "closed by the counterpart" not in p.user


def test_followup_marks_the_users_messages_and_the_unanswered_one(conn):
    w = seed_world(conn)
    t = _nudged_thread(conn, w)
    p = build_payload(gather(conn, t.id, as_of=day(12), kind="followup"), "followup", None)

    thread = p.user.split("<thread")[1].split("</thread>")[0]
    msgs = thread.split("<message ")[1:]
    assert len(msgs) == 3
    assert 'from="alice@example.test"' in msgs[0] and "unanswered" not in msgs[0]
    assert 'from="you"' in msgs[1] and "unanswered" not in msgs[1]
    assert 'from="you"' in msgs[2] and 'unanswered="true"' in msgs[2]
    assert p.user.count('unanswered="true"') == 1


def test_a_reply_has_no_nudge_fields(conn):
    w = seed_world(conn)
    p = build_payload(gather(conn, w.thread.id), "reply", None)
    assert "unanswered" not in p.user and "nudges_already_sent" not in p.user
    assert 'from="you"' not in p.user


def test_followup_without_a_prepared_bundle_gets_the_same_framing(conn):
    w = seed_world(conn)
    t = _nudged_thread(conn, w)
    bundle = gather(conn, t.id, as_of=day(12))  # no kind: no followup context stored
    assert bundle.followup is None
    p = build_payload(bundle, "followup", None)
    assert "unanswered_message: msg-3" in p.user and "nudges_already_sent: 1" in p.user


def test_system_prompt_teaches_the_nudge():
    assert DRAFT_PROMPT_VERSION == "draft-v10"
    flat = " ".join(SYSTEM_PROMPT.split())
    for phrase in (
        "the user wrote last and nobody has answered for N days",
        "The unanswered message is the user's own: do not answer it and do not restate it",
        "Write a nudge of one to three sentences: acknowledge the silence lightly, say what "
        "you are waiting for and, if it helps, offer the next step or a deadline",
        "If nudges_already_sent is 1, make it the last nudge: shorter, and give them an easy out",
        "nothing from the earlier message repeated",
    ):
        assert phrase in flat, phrase


def test_a_closed_thread_gets_the_closed_instruction(conn):
    w = seed_world(conn)
    t = _nudged_thread(conn, w, rejection=True, key="t-closed")
    bundle = gather(conn, t.id, as_of=day(12), kind="followup")
    assert bundle.followup.closure.matched == "regret to inform"

    p = build_payload(bundle, "followup", None)

    assert (
        "This thread was closed by the counterpart (regret to inform). Do not write a "
        "follow-up; return an empty body with a question explaining why."
    ) in p.user.split("</task>")[0]
