"""Rubric judge: verdict scoring, length band, prompt contents, model wrapper. No network."""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import pytest

from relay import repo
from relay.drafting import context as ctx
from relay.drafting.model import DraftModelError
from relay.drafting.rubric import (
    RUBRIC_MODEL,
    RUBRIC_PROMPT_VERSION,
    AnthropicRubricModel,
    RubricError,
    RubricPayload,
    RubricVerdict,
    band_for,
    judge_draft,
    length_band,
    rubric_record,
    trigger_text,
)
from relay.models import Account
from test_drafting_model import client_with
from test_drafting_support import (
    FailingRubric,
    StubRubric,
    add_message,
    add_thread,
    day,
    rubric_verdict,
    seed_world,
)

ME = "me@example.test"
ALICE = "alice@example.test"


# --- verdict ---------------------------------------------------------------------------------


def test_verdict_parses_and_scores_one_when_clean():
    v = RubricVerdict.model_validate(
        {
            "questions_addressed": True,
            "length_ok": True,
            "sendable": True,
            "reason": "ok",
        }
    )
    assert v.unanswered_questions == [] and v.failed() == []
    assert v.score() == 1.0


def test_score_takes_a_quarter_per_failed_dimension():
    v = rubric_verdict(questions_addressed=False, unanswered_questions=["when?"])
    assert v.failed() == ["questions"] and v.score() == 0.75
    v = rubric_verdict(unsupported_claims=["price is $5"], unsupported_commitments=["Friday 2pm"])
    assert v.failed() == ["claims", "commitments"] and v.score() == 0.5
    worst = rubric_verdict(
        questions_addressed=False,
        unsupported_claims=["x"],
        unsupported_commitments=["y"],
        length_ok=False,
        sendable=False,
    )
    assert worst.failed() == ["questions", "claims", "commitments", "length"]
    assert worst.score() == 0.0


def test_sendable_is_reported_separately_from_the_score():
    v = rubric_verdict(length_ok=False, sendable=True)
    assert v.score() == 0.75 and v.sendable is True
    clean_but_unsendable = rubric_verdict(sendable=False)
    assert clean_but_unsendable.score() == 1.0 and clean_but_unsendable.sendable is False


def test_rubric_record_is_json_ready():
    record = rubric_record(rubric_verdict(length_ok=False), "stub-rubric", (10.0, 40.0))
    assert record["score"] == 0.75 and record["failed"] == ["length"]
    assert record["band"] == [10.0, 40.0] and record["model"] == "stub-rubric"
    assert record["prompt_version"] == RUBRIC_PROMPT_VERSION == "rubric-v1"
    assert rubric_record(rubric_verdict(), "m")["band"] is None


# --- length band -----------------------------------------------------------------------------


def seed_outbound(conn, account, lengths, *, to=ALICE, start=0.0):
    thread = add_thread(conn, account, f"t-band-{to}-{start}", "Band")
    for i, n in enumerate(lengths):
        add_message(
            conn, account, thread, f"band-{to}-{start}-{i}", "outbound", day(start + i),
            " ".join(["word"] * n), to_emails=[to],
        )  # fmt: skip
    return thread


@pytest.fixture
def me(conn):
    return repo.upsert_account(conn, Account(email=ME, display_name="Pat Doe"))


def test_band_is_half_to_double_the_median(conn, me):
    seed_outbound(conn, me, [10, 20, 30, 40, 100])
    assert length_band(conn, ME, ALICE) == (15.0, 60.0)


def test_band_needs_five_messages(conn, me):
    seed_outbound(conn, me, [10, 20, 30, 40])
    assert length_band(conn, ME, ALICE) is None


def test_band_ignores_drafts_reactions_empty_other_people_and_other_accounts(conn, me):
    other = repo.upsert_account(conn, Account(email="me2@example.test"))
    seed_outbound(conn, me, [10, 10, 10, 10])  # four real ones: one short of a band
    thread = add_thread(conn, me, "t-noise", "Noise")
    add_message(conn, me, thread, "n1", "outbound", day(20), "word " * 500, labels=["DRAFT"])
    add_message(conn, me, thread, "n2", "outbound", day(21), "\U0001f44d")
    add_message(conn, me, thread, "n3", "outbound", day(22), "Pat reacted via Gmail")
    add_message(conn, me, thread, "n4", "outbound", day(23), "   ")
    add_message(conn, me, thread, "n5", "inbound", day(24), "word " * 50, to_emails=[ME])
    seed_outbound(conn, me, [10] * 6, to="bob@example.test", start=40)
    seed_outbound(conn, other, [10] * 6, start=60)
    assert length_band(conn, ME, ALICE) is None  # none of the noise counts toward Alice's band
    assert length_band(conn, ME, "bob@example.test") == (5.0, 20.0)
    assert length_band(conn, "me2@example.test", ALICE) == (5.0, 20.0)


def test_band_strips_quoted_text_and_matches_display_names(conn, me):
    thread = add_thread(conn, me, "t-quoted", "Quoted")
    body = (
        "one two three four\n\nOn Tue, Sep 2, 2026 at 10:15 AM Alice <a@example.test> wrote:\n"
        "> a very long quoted history that must not count towards the length"
    )
    for i in range(5):
        add_message(
            conn, me, thread, f"q{i}", "outbound", day(i), body,
            to_emails=["Alice Smith <Alice@Example.test>"],
        )  # fmt: skip
    assert length_band(conn, ME, ALICE) == (2.0, 8.0)  # four words, not the quoted ~25


def test_band_as_of_hides_later_mail(conn, me):
    seed_outbound(conn, me, [10] * 5)  # days 0-4
    seed_outbound(conn, me, [100] * 5, start=10)
    assert length_band(conn, ME, ALICE, as_of=day(4.5)) == (5.0, 20.0)
    assert length_band(conn, ME, ALICE, as_of=day(3.5)) is None
    assert length_band(conn, ME, ALICE) == (27.5, 110.0)  # ten messages, median 55


def test_band_for_uses_the_bundle_counterpart(conn):
    w = seed_world(conn)
    assert band_for(conn, ctx.gather(conn, w.thread.id, as_of=day(3.5))) is None  # little mail
    for i in range(5):
        add_message(
            conn, w.me, add_thread(conn, w.me, f"tb-{i}", "x"), f"bb-{i}", "outbound", day(-30 + i),
            "one two three four five six", to_emails=[ALICE],
        )  # fmt: skip
    assert band_for(conn, ctx.gather(conn, w.thread.id, as_of=day(3.5))) == (3.0, 12.0)


# --- prompt and model ------------------------------------------------------------------------


def test_judge_draft_prompt_carries_trigger_draft_context_and_band(conn):
    w = seed_world(conn)
    bundle = ctx.gather(conn, w.thread.id, as_of=day(3.5))
    model = StubRubric()
    verdict = judge_draft(
        trigger_text=trigger_text(bundle, "reply"),
        draft_body="Thursday at 3pm works for me.",
        bundle=bundle,
        band=(15.0, 60.0),
        model=model,
    )
    assert verdict.sendable
    (payload,) = model.calls
    assert isinstance(payload, RubricPayload) and payload.prompt_version == "rubric-v1"
    user = payload.user
    assert "How about Thursday at 3pm for the sync?" in user  # the inbound being answered
    assert "Thursday at 3pm works for me." in user
    assert "15 to 60 words" in user
    assert 'tag="msg-1"' in user and 'tag="meeting-1"' in user  # tagged context
    assert "Orion room" in user and "decision-1" in user
    assert "Style sample" not in user  # voice samples are not facts
    assert "unsupported_commitments" in payload.system


def test_no_band_tells_the_judge_to_use_the_thread(conn):
    w = seed_world(conn)
    bundle = ctx.gather(conn, w.thread.id, as_of=day(3.5))
    model = StubRubric()
    judge_draft(trigger_text="hi", draft_body="ok", bundle=bundle, band=None, model=model)
    assert "judge loosely against the thread" in model.calls[0].user


def test_trigger_text_is_the_inbound_for_replies_and_users_last_for_followups(conn):
    w = seed_world(conn)
    bundle = ctx.gather(conn, w.thread.id, as_of=day(2))
    assert trigger_text(bundle, "reply") == "Can we sync on the plan?"
    assert trigger_text(bundle, "followup") == "Sure, when are you free?"


def test_judge_draft_wraps_model_failures_in_rubric_error(conn):
    w = seed_world(conn)
    bundle = ctx.gather(conn, w.thread.id)
    with pytest.raises(RubricError, match="rubric down"):
        judge_draft(
            trigger_text="t", draft_body="d", bundle=bundle, band=None, model=FailingRubric()
        )

    class Broken:
        def invoke(self, payload):
            raise DraftModelError("refusal")

    with pytest.raises(RubricError, match="refusal"):
        judge_draft(trigger_text="t", draft_body="d", bundle=bundle, band=None, model=Broken())


PAYLOAD = RubricPayload(system="sys", user="usr")


def test_anthropic_rubric_model_sends_a_low_effort_haiku_structured_request():
    verdict = rubric_verdict()
    client = client_with(result=SimpleNamespace(parsed_output=verdict, stop_reason="end_turn"))
    assert AnthropicRubricModel(client=client).invoke(PAYLOAD) == verdict
    (call,) = client.messages.calls
    assert call["model"] == RUBRIC_MODEL == "claude-haiku-5-5"
    assert call["output_format"] is RubricVerdict
    assert call["output_config"] == {"effort": "low"}
    assert call["messages"] == [{"role": "user", "content": "usr"}]


def test_anthropic_rubric_model_errors_become_rubric_errors():
    err = anthropic.APIConnectionError(request=None)  # type: ignore[arg-type]
    with pytest.raises(RubricError, match="APIConnectionError"):
        AnthropicRubricModel(client=client_with(raises=err)).invoke(PAYLOAD)
    empty = client_with(result=SimpleNamespace(parsed_output=None, stop_reason="refusal"))
    with pytest.raises(RubricError, match="stop_reason=refusal"):
        AnthropicRubricModel(client=empty).invoke(PAYLOAD)


def test_constructing_the_model_builds_no_client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    model = AnthropicRubricModel()
    assert model._client is None
