"""Rubric judge: verdict scoring, length band, prompt contents, model wrapper. No network."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID

import anthropic
import pytest

from relay import repo
from relay.drafting import context as ctx
from relay.drafting.model import DraftModelError
from relay.drafting.rubric import (
    RUBRIC_MODEL,
    RUBRIC_PROMPT_VERSION,
    SYSTEM_PROMPT,
    AnthropicRubricModel,
    RubricError,
    RubricPayload,
    RubricVerdict,
    band_for,
    build_payload,
    judge_draft,
    length_band,
    prose_violations,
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
            "voice_match": 5,
            "prose_ok": True,
        }
    )
    assert v.unanswered_questions == [] and v.failed() == []
    assert v.score() == 1.0


def test_score_takes_a_quarter_per_failed_dimension():
    v = rubric_verdict(questions_addressed=False, unanswered_questions=["when?"])
    assert v.failed() == ["questions"] and v.score() == pytest.approx(5 / 6)
    assert v.correctness_score() == 0.75
    v = rubric_verdict(unsupported_claims=["price is $5"], unsupported_commitments=["Friday 2pm"])
    assert v.failed() == ["claims", "commitments"] and v.score() == pytest.approx(4 / 6)
    assert v.correctness_score() == 0.5
    worst = rubric_verdict(
        questions_addressed=False,
        unsupported_claims=["x"],
        unsupported_commitments=["y"],
        length_ok=False,
        sendable=False,
    )
    assert worst.failed() == ["questions", "claims", "commitments", "length"]
    assert worst.score() == pytest.approx(2 / 6) and worst.correctness_score() == 0.0


def test_sendable_is_reported_separately_from_the_score():
    v = rubric_verdict(length_ok=False, sendable=True)
    assert v.score() == pytest.approx(5 / 6) and v.sendable is True
    clean_but_unsendable = rubric_verdict(sendable=False)
    assert clean_but_unsendable.score() == 1.0 and clean_but_unsendable.sendable is False


def test_rubric_record_is_json_ready():
    record = rubric_record(rubric_verdict(length_ok=False), "stub-rubric", (10.0, 40.0))
    assert record["score"] == pytest.approx(5 / 6) and record["failed"] == ["length"]
    assert record["correctness_score"] == 0.75 and record["voice_match"] == 5
    assert record["prose_ok"] is True
    assert record["band"] == [10.0, 40.0] and record["model"] == "stub-rubric"
    assert record["prompt_version"] == RUBRIC_PROMPT_VERSION == "rubric-v3"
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
    assert isinstance(payload, RubricPayload) and payload.prompt_version == "rubric-v3"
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


def test_rubric_prompt_fails_a_followup_that_answers_the_users_own_message():
    from relay.drafting.rubric import SYSTEM_PROMPT as RUBRIC_SYSTEM

    flat = " ".join(RUBRIC_SYSTEM.split())
    assert (
        "a follow-up that answers or restates the user's own message fails questions_addressed"
    ) in flat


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
    assert call["model"] == RUBRIC_MODEL == "claude-sonnet-5-5"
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


# --- voice and prose (rubric-v2) ----------------------------------------------------------------


def test_voice_and_prose_failures_join_the_failed_list_in_dimension_order():
    v = rubric_verdict(voice_match=2, voice_mismatch="too formal", prose_ok=False,
                       prose_issues=["hedging"])  # fmt: skip
    assert v.failed() == ["voice", "prose"]
    assert v.score() == pytest.approx(4 / 6)
    assert v.correctness_score() == 1.0  # the old four-dimension score ignores both
    assert rubric_verdict(voice_match=3).failed() == []  # 3 is plausible but generic
    both = rubric_verdict(questions_addressed=False, length_ok=False, voice_match=1,
                          prose_ok=False)  # fmt: skip
    assert both.failed() == ["questions", "length", "voice", "prose"]
    assert both.score() == pytest.approx(2 / 6)
    assert both.correctness_score() == 0.5


def test_voice_does_not_change_sendable_and_a_wild_score_is_clamped():
    v = rubric_verdict(voice_match=1, sendable=True)
    assert v.sendable is True and v.failed() == ["voice"]
    assert rubric_verdict(voice_match=9).voice_match == 5
    assert rubric_verdict(voice_match=0).voice_match == 1


def test_rubric_record_carries_both_scores_and_the_voice_fields():
    v = rubric_verdict(voice_match=2, voice_mismatch="too formal", length_ok=False)
    record = rubric_record(v, "stub-rubric")
    assert record["score"] == pytest.approx(4 / 6)
    assert record["correctness_score"] == 0.75
    assert record["voice_match"] == 2 and record["prose_ok"] is True
    assert record["voice_mismatch"] == "too formal"
    assert record["failed"] == ["length", "voice"]


def test_system_prompt_asks_for_the_voice_and_prose_judgments():
    assert "voice_match" in SYSTEM_PROMPT and "exemplars" in SYSTEM_PROMPT
    assert "voice_mismatch" in SYSTEM_PROMPT and "prose_issues" in SYSTEM_PROMPT
    assert "just checking in" in SYSTEM_PROMPT and "circling back" in SYSTEM_PROMPT
    assert "voice references only" in SYSTEM_PROMPT


def _exemplar(n: int, text: str, days: float):
    return ctx.Exemplar(
        kind="to_counterpart", text=text, counterpart=ALICE, sent_at=day(days),
        source_id=UUID(int=n),
    )  # fmt: skip


def test_build_payload_renders_exemplars_newest_first_and_the_groups_profile(conn):
    w = seed_world(conn)
    bundle = ctx.gather(conn, w.thread.id, as_of=day(3.5))
    bundle.style_samples = [_exemplar(i, f"Sample {i}. " + "z" * 700, i) for i in range(1, 9)]
    bundle.style_group = "colleagues"
    bundle.style_profile = (
        "# How the user writes\n\n## Openers\n- Start with the answer.\n\n"
        "## By relationship\n### Colleagues\n- Casual, lowercase hi.\n"
        "### Recruiters\n- Formal and brief.\n"
    )
    user = build_payload(
        trigger_text="Can we meet?", draft_body="Sure.", bundle=bundle, band=None
    ).user
    block = user.split("<exemplars", 1)[1].split("</exemplars>", 1)[0]
    assert block.count("<exemplar ") == 6  # capped
    assert block.index('tag="style-8"') < block.index('tag="style-7"')  # newest first
    assert 'tag="style-1"' not in block and 'tag="style-2"' not in block
    assert "Sample 8." in block and "z" * 601 not in block  # cut to 600 characters
    profile = user.split("<style_profile>", 1)[1].split("</style_profile>", 1)[0]
    assert "Casual, lowercase hi." in profile and "Start with the answer." in profile
    assert "Formal and brief." not in profile  # only this counterpart's group


def test_build_payload_says_none_when_there_are_no_exemplars(conn):
    w = seed_world(conn)
    bundle = ctx.gather(conn, w.thread.id, as_of=day(3.5))
    bundle.style_samples = []
    user = build_payload(trigger_text="x", draft_body="y", bundle=bundle, band=None).user
    assert "(none)" in user.split("<exemplars", 1)[1].split("</exemplars>", 1)[0]
    assert "<style_profile>" in user  # the built-in default stands in


# --- prose_violations ---------------------------------------------------------------------------


def test_prose_violations_finds_a_bracketed_placeholder():
    found = prose_violations("Hi Alice,\n\nI can start on [your start date].\n\nPat")
    assert found == ["placeholder left in the body: [your start date]"]


@pytest.mark.parametrize(
    "phrase", ["I wanted to ask", "Just checking in", "I hope this finds you", "Circling back"]
)
def test_prose_violations_finds_hedging(phrase):
    (found,) = prose_violations(f"Hi Alice,\n\n{phrase} about Thursday.\n\nPat")
    assert found.startswith("hedging phrase")


def test_prose_violations_flags_a_sentence_over_forty_words_only():
    forty = " ".join(["word"] * 40) + "."
    assert prose_violations(forty) == []
    (found,) = prose_violations(" ".join(["word"] * 41) + ".")
    assert found.startswith("sentence of 41 words")
    # a line break ends a sentence, so a signature block does not run on
    assert prose_violations("Thanks\n" + forty) == []


def test_prose_violations_passes_a_clean_body():
    assert prose_violations("Hi Alice,\n\nThursday at 3pm works. See you then.\n\nPat") == []
    assert prose_violations("") == []


# --- voice signs (rubric-v3) ------------------------------------------------------------------


def test_system_prompt_names_the_voice_signs_and_the_deductions():
    for needle in (
        "voice_signs",
        "repeats himself",
        "NOT (a), never listed",
        "form-like",
        "stiff",
        "<already_said>",
        "<overlap_check>",
        "Deduct 1 for (a)",
        "never write a line saying a sign was not found",
    ):
        assert needle in SYSTEM_PROMPT, needle
    assert RUBRIC_PROMPT_VERSION == "rubric-v3"


def test_voice_signs_default_to_empty_and_are_recorded():
    assert rubric_verdict().voice_signs == []
    v = rubric_verdict(voice_match=2, voice_signs=["(a) repeats himself: 'I have attached'"])
    assert v.failed() == ["voice"]
    assert rubric_record(v, "m")["voice_signs"] == ["(a) repeats himself: 'I have attached'"]


def test_build_payload_marks_a_followup_trigger_as_the_users_own(conn):
    w = seed_world(conn)
    bundle = ctx.gather(conn, w.thread.id, as_of=day(3.5))
    reply = build_payload(
        trigger_text=trigger_text(bundle, "reply"), draft_body="ok", bundle=bundle, band=None
    ).user
    assert '<message_being_answered from="the counterpart">' in reply
    followup = build_payload(
        trigger_text=trigger_text(bundle, "followup"), draft_body="ok", bundle=bundle, band=None
    ).user
    assert '<message_being_answered from="the user: this draft is a follow-up' in followup
    assert "Sure, when are you free?" in followup.split("</message_being_answered>")[0]
    # the user's own earlier messages ride along as already_said, in both cases
    block = reply.split("<already_said", 1)[1].split("</already_said>", 1)[0]
    assert 'tag="said-1"' in block and "Sure, when are you free?" in block
    assert reply.index("</already_said>") < reply.index("<exemplars")


def test_build_payload_says_when_the_user_has_not_written_yet(conn):
    w = seed_world(conn)
    bundle = ctx.gather(conn, w.thread.id, as_of=day(3.5))
    bundle.already_said = []
    user = build_payload(trigger_text="x", draft_body="y", bundle=bundle, band=None).user
    assert "<already_said>(none: the user has not written in this thread yet)</already_said>" in (
        user
    )
    assert "none found" in user.split("<overlap_check", 1)[1].split("</overlap_check>", 1)[0]


def test_build_payload_reports_the_deterministic_overlap_with_the_users_earlier_mail(conn):
    w = seed_world(conn)
    add_message(
        conn, w.me, w.thread, "m-said", "outbound", day(3.2),
        "I have attached the plan and the budget sheet for your review.",
    )  # fmt: skip
    bundle = ctx.gather(conn, w.thread.id, as_of=day(3.5))
    assert bundle.already_said and bundle.already_said[0].text.startswith("I have attached")
    body = "Hi Alice,\n\nI have attached the plan and the budget sheet for your review.\n\nBest"
    restating = build_payload(trigger_text="thanks", draft_body=body, bundle=bundle, band=None).user
    overlap = restating.split("<overlap_check", 1)[1].split("</overlap_check>", 1)[0]
    assert "repeats what the user already sent" in overlap and "budget sheet" in overlap
    fresh = build_payload(
        trigger_text="thanks", draft_body="Thursday works, see you then.", bundle=bundle, band=None
    ).user
    assert "none found" in fresh.split("<overlap_check", 1)[1].split("</overlap_check>", 1)[0]
