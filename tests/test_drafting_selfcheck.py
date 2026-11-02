"""Self-check: deterministic filler and claim checks, the rubric, and the one revision.

No test calls a real model: the draft model and the rubric are stubs.
"""

from __future__ import annotations

import pytest

from relay.drafting.context import gather
from relay.drafting.model import DraftModelError
from relay.drafting.precedents import Precedent
from relay.drafting.prompts import DRAFT_PROMPT_VERSION, build_payload
from relay.drafting.rubric import RubricError
from relay.drafting.selfcheck import (
    BUILTIN_OPENER_PHRASES,
    REVISE_INSTRUCTION,
    banned_phrases,
    check_and_revise,
    filler_violations,
    precedent_copy_violations,
    profile_for,
    repetition_violations,
    unresolved_claims,
)
from relay.drafting.style import DEFAULT_STYLE_PROFILE
from test_drafting_support import (
    FailingRubric,
    StubDraftModel,
    StubRubric,
    add_message,
    add_thread,
    day,
    draft_output,
    rubric_verdict,
    seed_world,
)

CLEAN = "Hi Alice,\n\nThursday at 3pm works for me.\n\nPat"
FILLER = "Hi Alice,\n\nHope things are going well. Thursday at 3pm works for me.\n\nPat"


# --- filler_violations -------------------------------------------------------------------


def test_builtin_fillers_are_found_case_insensitively():
    assert filler_violations("I HOPE THIS FINDS YOU WELL. Thursday works.", "") == [
        "hope this finds you well"
    ]
    for phrase in BUILTIN_OPENER_PHRASES:
        assert filler_violations(f"{phrase.capitalize()}, and a question.", "") == [phrase]


def test_curly_apostrophes_still_match():
    assert filler_violations("Hope you’re doing well. Thursday works.", "") == [
        "hope you're doing well"
    ]


def test_a_phrase_inside_a_longer_match_is_listed_once():
    assert filler_violations("I hope this finds you well.", DEFAULT_STYLE_PROFILE) == [
        "i hope this finds you well"
    ]


def test_clean_body_has_no_violations():
    assert filler_violations(CLEAN, DEFAULT_STYLE_PROFILE) == []
    assert filler_violations("", DEFAULT_STYLE_PROFILE) == []


def test_openers_count_only_in_the_first_two_sentences():
    late = "Thursday works. See you then. Thanks for reaching out. Hope things are going well."
    assert filler_violations(late, DEFAULT_STYLE_PROFILE) == []
    second = "Thursday works. Hope things are going well. See you then."
    assert filler_violations(second, DEFAULT_STYLE_PROFILE) == ["hope things are going well"]


def test_a_leading_greeting_line_does_not_use_up_a_sentence():
    body = "Hi Alice,\n\nThanks. Thank you for reaching out about the plan."
    assert filler_violations(body, "") == ["thank you for reaching out"]
    assert filler_violations("Hi Alice,\n\nOk.\n\nSure.\n\nThanks for reaching out.", "") == []


def test_just_checking_in_is_banned_anywhere():
    body = "Thursday works. See you then. Also, just checking in on the invoice."
    assert filler_violations(body, "") == ["just checking in"]


def test_phrases_come_from_the_profile_never_and_openers_sections():
    profile = (
        "## Openers\n"
        '- Never open with "Quick question" or "Circling back".\n'
        '- Reuse the thread\'s greeting (first name or not, "Hi" or "Hey").\n'
        "## Never\n"
        '- No "let me know if you need anything" sign-offs.\n'
        '- Do not say "per my last email".\n'
        "## Sign-off\n"
        '- Never end with "Cheers".\n'
    )
    banned = banned_phrases(profile)
    assert "quick question" in banned.opener and "circling back" in banned.opener
    assert "let me know if you need anything" in banned.anywhere
    assert "per my last email" in banned.anywhere
    assert "hi" not in banned.opener and "hey" not in banned.opener  # an instruction to use them
    assert "cheers" not in banned.opener + banned.anywhere  # other sections are not scanned
    assert set(BUILTIN_OPENER_PHRASES) <= set(banned.opener)

    body = "Circling back on this. Thursday works. Let me know if you need anything."
    assert filler_violations(body, profile) == ["circling back", "let me know if you need anything"]
    deep = "Thursday works. See you then. Quick question: room? Cheers"
    assert filler_violations(deep, profile) == []  # opener phrase outside the opening
    assert filler_violations("Hi, Hey there. Thursday.", profile) == []


def test_default_profile_quotes_are_all_in_the_builtin_list():
    banned = banned_phrases(DEFAULT_STYLE_PROFILE)
    assert "i hope this finds you well" in banned.opener
    assert "hope you're doing well" in banned.opener
    assert "thank you for reaching out" in banned.opener
    assert "hi" not in banned.opener


# --- unresolved_claims -------------------------------------------------------------------


def test_unresolved_claims_are_null_source_sentences_still_in_the_body():
    out = draft_output(
        "Hi Alice,\n\nI've been working on a project. Thursday works for me.\n\nPat",
        claims=[
            ("I've been working on a project.", None),  # still in the body
            ("I'll send the deck on Friday.", None),  # null source but already removed
            ("Thursday works for me.", "msg-3"),  # sourced
        ],
    )
    assert unresolved_claims(out) == ["I've been working on a project."]


def test_unresolved_claims_match_after_normalising():
    out = draft_output(
        "Hi Alice,\n\nI've   been working\non a PROJECT, which is fun.",
        claims=[("i’ve been working on a project", None), ("", None)],
    )
    assert unresolved_claims(out) == ["i’ve been working on a project"]


def test_no_checks_means_no_unresolved_claims():
    assert unresolved_claims(draft_output(CLEAN)) == []


# --- check_and_revise --------------------------------------------------------------------


@pytest.fixture
def world(conn):
    w = seed_world(conn)
    bundle = gather(conn, w.thread.id)
    return bundle, build_payload(bundle, "reply")


def run(world, draft, outputs, rubric=None, **kw):
    bundle, payload = world
    return check_and_revise(
        payload=payload,
        output=outputs,
        draft_model=draft,
        rubric_model=rubric,
        bundle=bundle,
        band=None,
        trigger_text="How about Thursday at 3pm for the sync?",
        profile_md=kw.pop("profile_md", profile_for(bundle)),
        **kw,
    )


def test_a_clean_draft_is_returned_untouched_with_no_model_call(world):
    draft, rubric = StubDraftModel(), StubRubric()
    first = draft_output(CLEAN)
    final, record = run(world, draft, first, rubric)
    assert final is first and draft.calls == []
    assert record.revised is False
    assert record.violations_before == [] and record.violations_after == []
    assert record.rubric_before == record.rubric_after and record.rubric_before["sendable"] is True
    assert record.prompt_version == DRAFT_PROMPT_VERSION
    assert len(rubric.calls) == 1


def test_a_filler_is_revised_exactly_once_and_the_record_shows_before_and_after(world):
    draft = StubDraftModel([draft_output(CLEAN)])
    rubric = StubRubric()
    final, record = run(world, draft, draft_output(FILLER), rubric)

    assert final.body == CLEAN
    assert len(draft.calls) == 1  # exactly one revision call
    assert record.revised is True
    assert record.violations_before == [
        'filler phrase the style profile forbids: "hope things are going well"'
    ]
    assert record.violations_after == []
    assert len(rubric.calls) == 2  # once on the draft, once on the revision
    assert FILLER.split("\n\n", 1)[1] in rubric.calls[0].user
    assert CLEAN.split("\n\n", 1)[1] in rubric.calls[1].user

    revise = draft.calls[0].user
    assert revise.startswith(world[1].user)  # the original payload, unchanged
    block = revise.split("<revise>", 1)[1]
    assert "Hope things are going well." in block  # the draft being revised
    assert '- filler phrase the style profile forbids: "hope things are going well"' in block
    assert REVISE_INSTRUCTION in block
    assert "return the corrected draftoutput; remove or replace each listed sentence" in (
        block.lower()
    )
    assert "do not add new facts" in block
    assert draft.calls[0].system == world[1].system


def test_record_serialises_without_the_verdict_object(world):
    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output(FILLER), StubRubric())
    data = record.as_dict()
    assert "verdict_after" not in data
    assert set(data) == {
        "prompt_version", "violations_before", "revised", "violations_after",
        "rubric_before", "rubric_after", "rubric_error", "revision_error", "voice_gate",
        "repetition_before", "repetition_after", "precedent_copy_before",
        "precedent_copy_after",
    }  # fmt: skip
    assert record.verdict_after is not None and record.verdict_after.sendable


def test_the_revision_is_normalised(world):
    asking = draft_output(CLEAN, questions=["Which room?", " "], predicted_decision="accept")
    final, _ = run(world, StubDraftModel([asking]), draft_output(FILLER))
    assert final.questions == ["Which room?"] and final.predicted_decision == "rewrite"


def test_an_unresolved_claim_triggers_a_revision(world):
    first = draft_output(
        "Hi Alice,\n\nI've been working on a project. Thursday works.\n\nPat",
        claims=[("I've been working on a project.", None)],
    )
    draft = StubDraftModel([draft_output("Hi Alice,\n\nThursday works.\n\nPat")])
    final, record = run(world, draft, first)
    assert record.revised and "I've been working on a project." in record.violations_before[0]
    assert "no source in the context" in record.violations_before[0]
    assert "project" not in final.body and record.violations_after == []


def test_a_rubric_unsupported_claim_triggers_a_revision(world):
    verdicts = [
        rubric_verdict(unsupported_claims=["the Orion room"], sendable=False),
        rubric_verdict(),
    ]
    queue = iter(verdicts)
    rubric = StubRubric(lambda _p: next(queue))
    draft = StubDraftModel([draft_output(CLEAN)])
    final, record = run(world, draft, draft_output("Hi Alice,\n\nOrion room it is."), rubric)
    assert record.revised and final.body == CLEAN
    assert record.violations_before == ["unsupported claim: the Orion room"]
    assert record.violations_after == []
    assert record.rubric_before["unsupported_claims"] == ["the Orion room"]
    assert record.rubric_after["unsupported_claims"] == []
    assert record.rubric_after["sendable"] is True


def test_a_rubric_unsupported_commitment_triggers_a_revision(world):
    rubric = StubRubric(lambda _p: rubric_verdict(unsupported_commitments=["call on Friday"]))
    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output(CLEAN), rubric)
    assert record.revised
    assert record.violations_before == ["unsupported commitment: call on Friday"]
    assert record.violations_after == record.violations_before  # the stub never fixes it


def test_questions_unaddressed_alone_does_not_trigger_a_revision(world):
    rubric = StubRubric(
        lambda _p: rubric_verdict(
            questions_addressed=False, unanswered_questions=["when?"], sendable=False
        )
    )
    draft = StubDraftModel()
    asking = draft_output("Hi Alice,\n\nI can do [your availability].", questions=["When?"])
    final, record = run(world, draft, asking, rubric)
    assert final is asking and draft.calls == [] and record.revised is False
    assert record.violations_before == []
    assert record.rubric_after["failed"] == ["questions"]


def test_a_rubric_error_falls_back_to_the_deterministic_checks(world):
    draft = StubDraftModel([draft_output(CLEAN)])
    final, record = run(world, draft, draft_output(FILLER), FailingRubric())
    assert record.revised and final.body == CLEAN  # the filler is still caught
    assert record.rubric_error == "rubric down"
    assert record.rubric_before is None and record.rubric_after is None
    assert record.verdict_after is None

    clean_draft = StubDraftModel()
    final, record = run(world, clean_draft, draft_output(CLEAN), FailingRubric())
    assert record.rubric_error == "rubric down" and not record.revised
    assert clean_draft.calls == []


def test_a_rubric_error_only_on_the_revision_is_recorded(world):
    answers = iter([rubric_verdict(unsupported_claims=["x"]), RubricError("down")])
    rubric = StubRubric(lambda _p: next(answers))
    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output(CLEAN), rubric)
    assert record.revised and record.rubric_before is not None
    assert record.rubric_after is None and record.rubric_error == "down"


def test_without_a_rubric_model_only_deterministic_checks_run(world):
    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output(FILLER), None)
    assert record.revised and record.rubric_before is None and record.rubric_error is None


def test_max_revisions_is_honoured(world):
    stubborn = StubDraftModel([draft_output(FILLER)])  # keeps returning the filler
    final, record = run(world, stubborn, draft_output(FILLER), max_revisions=1)
    assert len(stubborn.calls) == 1 and final.body == FILLER
    assert record.revised and record.violations_after == record.violations_before

    stubborn = StubDraftModel([draft_output(FILLER)])
    _, record = run(world, stubborn, draft_output(FILLER), max_revisions=2)
    assert len(stubborn.calls) == 2

    third = StubDraftModel([draft_output(FILLER), draft_output(CLEAN)])
    final, record = run(world, third, draft_output(FILLER), max_revisions=3)
    assert len(third.calls) == 2 and final.body == CLEAN  # stops once the checks pass
    assert record.violations_after == []

    off = StubDraftModel([draft_output(CLEAN)])
    final, record = run(world, off, draft_output(FILLER), max_revisions=0)
    assert off.calls == [] and final.body == FILLER and not record.revised
    assert record.violations_before == record.violations_after != []


def test_a_failed_revision_keeps_the_original_draft(world):
    class Down:
        model_name = "down"

        def invoke(self, payload):
            raise DraftModelError("api down")

    first = draft_output(FILLER)
    final, record = run(world, Down(), first)
    assert final is first and record.revised is False
    assert record.revision_error == "api down"
    assert record.violations_after == record.violations_before


def test_profile_for_uses_the_bundle_profile_or_the_default(world):
    bundle, _ = world
    assert profile_for(bundle) == DEFAULT_STYLE_PROFILE.strip()
    bundle.style_profile = '## Never\n- No "per my last email".'
    assert "per my last email" in profile_for(bundle)


def test_an_empty_body_triggers_a_revision(world):
    from relay.drafting.selfcheck import EMPTY_BODY

    draft = StubDraftModel([draft_output(CLEAN)])
    final, record = run(world, draft, draft_output(""))
    assert record.revised and final.body == CLEAN
    assert record.violations_before[0] == EMPTY_BODY
    assert record.violations_after == []


def test_an_empty_body_is_accepted_only_when_the_thread_is_closed(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-closed", "Role")
    add_message(conn, w.me, t, "cl1", "inbound", day(0), "The role is filled.")
    add_message(conn, w.me, t, "cl2", "outbound", day(1), "Understood, thank you.")
    closed = gather(conn, t.id, kind="followup")
    assert closed.followup.closure is not None
    asking = draft_output("", questions=["The thread was closed by them. Do you still want one?"])

    draft = StubDraftModel([draft_output(CLEAN)])
    final, record = run(
        (closed, build_payload(closed, "followup")), draft, asking
    )  # fmt: skip
    assert final.body == "" and not record.revised and draft.calls == []
    assert record.violations_before == []

    # the same empty body on a thread that is open still triggers the revision
    open_bundle = gather(conn, w.thread.id, kind="followup")
    assert open_bundle.followup.closure is None
    draft = StubDraftModel([draft_output(CLEAN)])
    final, record = run((open_bundle, build_payload(open_bundle, "followup")), draft, asking)
    assert record.revised and final.body == CLEAN


# --- prose and voice ---------------------------------------------------------------------

HEDGED = "Hi Alice,\n\nJust checking in on Thursday at 3pm. It works for me.\n\nPat"
PLACEHOLDER = "Hi Alice,\n\nI can do [your availability].\n\nPat"
VOICE_OFF = rubric_verdict(voice_match=2, voice_mismatch="far too formal for a friend")


def test_a_deterministic_prose_violation_triggers_a_revision(world):
    draft = StubDraftModel([draft_output(CLEAN)])
    long_sentence = "Hi Alice,\n\n" + " ".join(["word"] * 45) + ".\n\nPat"
    final, record = run(world, draft, draft_output(long_sentence))
    assert final.body == CLEAN and record.revised is True
    (line,) = record.violations_before
    assert line.startswith("prose: sentence of 45 words")
    assert "prose: sentence" in draft.calls[0].user  # the revision prompt lists it


def test_a_hedging_phrase_the_profile_already_bans_is_listed_once(world):
    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output(HEDGED))
    assert record.violations_before == [
        'filler phrase the style profile forbids: "just checking in"'
    ]


def test_hedging_the_profile_does_not_ban_is_a_prose_violation(world):
    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output("Hi Alice,\n\nI wanted to confirm Thursday.\n\nPat"))
    assert record.violations_before == ['prose: hedging phrase: "i wanted to"']


def test_a_placeholder_with_a_question_is_left_for_the_user(world):
    draft = StubDraftModel()
    asked = draft_output(PLACEHOLDER, questions=["When are you free?"])
    final, record = run(world, draft, asked)
    assert final is asked and record.violations_before == [] and draft.calls == []
    # without a question the placeholder is a violation
    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output(PLACEHOLDER))
    assert record.violations_before == ["prose: placeholder left in the body: [your availability]"]


def test_rubric_voice_drives_a_revision_only_when_trusted(world):
    off_voice = StubRubric(lambda _p: VOICE_OFF)
    draft = StubDraftModel()
    final, record = run(world, draft, draft_output(CLEAN), off_voice)
    assert draft.calls == [] and record.revised is False and record.voice_gate is False
    assert record.rubric_before["voice_match"] == 2  # still recorded

    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output(CLEAN), StubRubric(lambda _p: VOICE_OFF),
                    voice_trusted=True)  # fmt: skip
    assert record.voice_gate is True and record.revised is True
    assert record.violations_before == ["voice: far too formal for a friend"]
    assert "voice: far too formal for a friend" in draft.calls[0].user


def test_rubric_prose_issues_drive_a_revision_only_when_trusted(world):
    wordy = rubric_verdict(prose_ok=False, prose_issues=["vague filler: 'as discussed'"])
    draft = StubDraftModel()
    _, record = run(world, draft, draft_output(CLEAN), StubRubric(lambda _p: wordy))
    assert record.violations_before == [] and draft.calls == []
    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output(CLEAN), StubRubric(lambda _p: wordy),
                    voice_trusted=True)  # fmt: skip
    assert record.violations_before == ["prose: vague filler: 'as discussed'"]


def test_voice_trust_is_looked_up_once_through_the_connection(world, conn, monkeypatch):
    monkeypatch.delenv("RELAY_VOICE_TRUST", raising=False)
    rubric = StubRubric(lambda _p: VOICE_OFF)
    _, record = run(world, StubDraftModel(), draft_output(CLEAN), rubric, conn=conn)
    assert record.voice_gate is False  # no calibration yet
    monkeypatch.setenv("RELAY_VOICE_TRUST", "on")
    draft = StubDraftModel([draft_output(CLEAN)])
    _, record = run(world, draft, draft_output(CLEAN), StubRubric(lambda _p: VOICE_OFF),
                    conn=conn)  # fmt: skip
    assert record.voice_gate is True and record.revised is True
    # an explicit flag wins over the lookup
    _, record = run(world, StubDraftModel(), draft_output(CLEAN), StubRubric(lambda _p: VOICE_OFF),
                    conn=conn, voice_trusted=False)  # fmt: skip
    assert record.voice_gate is False and record.revised is False


# --- repetition_violations ---------------------------------------------------------------

SENT = (
    "Hi Alice,\n\nThanks for the intro. I am very interested in the platform engineer role "
    "and I am available next week for a call. I have five years of experience with Kubernetes "
    "and Terraform in production.\n\nBest,\nPat"
)


def test_a_near_identical_sentence_is_flagged():
    body = (
        "Hi Alice,\n\nI am very interested in the platform engineer role and I am available "
        "next week for a call!\n\nBest,\nPat"
    )
    assert repetition_violations(body, [SENT]) == [
        "the draft largely repeats the user's earlier message",  # most of the body is the same
        'repeats what the user already sent: "I am very interested in the platform engineer '
        'role and I am available next week for a call"',
    ]
    long_new = body + " Could you also send the calendar invite to my work address today? " * 3
    assert repetition_violations(long_new, [SENT]) == [
        'repeats what the user already sent: "I am very interested in the platform engineer '
        'role and I am available next week for a call"'
    ]


def test_a_paraphrase_with_high_token_overlap_is_flagged():
    body = (
        "Kubernetes and Terraform in production are what I have five years of experience "
        "with, in the platform engineer role."
    )
    (line,) = repetition_violations(body, [SENT])
    assert line.startswith('repeats what the user already sent: "Kubernetes and Terraform')


def test_greeting_and_sign_off_lines_are_not_repetition():
    body = "Hi Alice,\n\nBest,\nPat"
    assert repetition_violations(body, [SENT]) == []
    assert repetition_violations("Hi Alice, thanks.\n\nThanks,\nPat", [SENT]) == []
    # the same sentence behind a greeting on its own line is still the same sentence
    said = ["Hi Alice,\n\nHi Alice, I am free on Thursday afternoon for the call.\n\nBest,\nPat"]
    assert repetition_violations("Hi Alice,\n\nBest,\nPat", said) == []


def test_a_genuinely_new_reply_is_clean():
    body = (
        "Hi Alice,\n\nThursday at 3pm works. Could you send the calendar invite to my "
        "work address? I will bring the architecture notes.\n\nBest,\nPat"
    )
    assert repetition_violations(body, [SENT]) == []
    assert repetition_violations(body, []) == []
    assert repetition_violations("", [SENT]) == []


def test_a_near_duplicate_body_is_flagged_as_a_whole():
    said = "I wanted to follow up on the role. Are you still hiring for the platform team?"
    body = "I wanted to follow up on this role. Are you still hiring for the platform team?"
    lines = repetition_violations(body, [said])
    assert lines[0] == "the draft largely repeats the user's earlier message"
    assert len(lines) == 3  # and each of its two sentences
    short = "Still keen. Free next week. Call Thursday? Happy to talk. Let me know."
    assert repetition_violations(short, [short + " Pat"]) == [
        "the draft largely repeats the user's earlier message"
    ]  # no sentence is long enough to count alone


def test_repetition_lines_are_capped_at_five():
    said = ". ".join(f"I can offer you option number {w} for our meeting" for w in "abcdefgh")
    lines = repetition_violations(said, [said])
    assert len(lines) == 5 and lines[0].startswith("the draft largely repeats")


@pytest.fixture
def repeating_world(conn):
    w = seed_world(conn)
    add_message(conn, w.me, w.thread, "o4", "outbound", day(3.5), SENT)
    bundle = gather(conn, w.thread.id)
    return bundle, build_payload(bundle, "reply")


REPEAT_BODY = (
    "Hi Alice,\n\nI am very interested in the platform engineer role and I am available "
    "next week for a call. Thursday at 3pm works.\n\nPat"
)
NEW_BODY = "Hi Alice,\n\nThursday at 3pm works for me. See you then.\n\nPat"


def test_a_repeating_draft_triggers_one_revision_and_the_record_counts_it(repeating_world):
    draft = StubDraftModel([draft_output(NEW_BODY)])
    final, record = run(repeating_world, draft, draft_output(REPEAT_BODY))

    assert final.body == NEW_BODY and record.revised is True
    assert len(draft.calls) == 1
    assert record.repetition_before == 2 and record.repetition_after == 0
    assert record.violations_before[0].startswith("the draft largely repeats")
    assert record.violations_before[1].startswith("repeats what the user already sent")
    assert record.violations_after == []
    block = draft.calls[0].user.split("<revise>", 1)[1]
    assert "already sent" in block
    assert "I am very interested in the platform engineer role" in block
    assert "Drop each one or replace it with what is new" in block
    assert block.count(REVISE_INSTRUCTION) == 1


def test_a_revision_that_still_repeats_is_recorded_not_looped(repeating_world):
    draft = StubDraftModel([draft_output(REPEAT_BODY)])
    _, record = run(repeating_world, draft, draft_output(REPEAT_BODY))
    assert len(draft.calls) == 1
    assert record.repetition_before == record.repetition_after == 2


def test_a_new_reply_in_a_thread_with_earlier_mail_is_not_revised(repeating_world):
    draft = StubDraftModel()
    final, record = run(repeating_world, draft, draft_output(NEW_BODY))
    assert draft.calls == [] and record.revised is False
    assert record.repetition_before == record.repetition_after == 0


# --- precedent_copy_violations -----------------------------------------------------------

PRECEDENT_SENT = (
    "Hi Sam,\n\nThanks for the intro. I am very interested in the platform engineer role "
    "and I am available next week for a call. I have five years of experience with Kubernetes "
    "and Terraform in production.\n\nBest,\nPat"
)
PRECEDENT_DRAFT = "Hi Sam,\n\nHappy to set up a call whenever suits you best this month."


def _precedent(sent=PRECEDENT_SENT, draft=PRECEDENT_DRAFT) -> Precedent:
    from uuid import uuid4

    return Precedent(
        tag="prec-1", decision_id=uuid4(), decided_at=day(1), org_label="Stuut",
        opportunity_label=None, situation_text="recruiter, reply", they_wrote="Hello",
        agent_draft=draft, atif_sent=sent, change="style tone", outcome_text="no reply",
        worked=False,
    )  # fmt: skip


def test_a_sentence_copied_from_a_precedent_is_flagged():
    body = (
        "Hi Alice,\n\nI am very interested in the platform engineer role and I am available "
        "next week for a call. Thursday at 3pm works.\n\nPat"
    )
    whole, line = precedent_copy_violations(body, [_precedent()])
    assert whole == "the draft largely copies a precedent"
    assert line.startswith('copies a precedent: "I am very interested in the platform engineer')
    # what the agent drafted there counts too
    body = "Hi Alice,\n\nHappy to set up a call whenever suits you best this month!\n\nPat"
    assert len(precedent_copy_violations(body, [_precedent()])) == 2  # whole body + sentence


def test_a_fresh_draft_does_not_copy_a_precedent():
    body = (
        "Hi Alice,\n\nThursday at 3pm works. Could you send the calendar invite to my "
        "work address? I will bring the architecture notes.\n\nPat"
    )
    assert precedent_copy_violations(body, [_precedent()]) == []
    assert precedent_copy_violations(body, []) == []
    assert precedent_copy_violations(body, [_precedent(sent="", draft="")]) == []
    assert precedent_copy_violations("Hi Alice,\n\nBest,\nPat", [_precedent()]) == []


COPY_BODY = (
    "Hi Alice,\n\nI am very interested in the platform engineer role and I am available "
    "next week for a call. Thursday at 3pm works.\n\nPat"
)


def test_a_copying_draft_is_counted_but_never_revised(world):
    bundle, payload = world
    bundle.precedents = [_precedent()]
    draft = StubDraftModel()
    first = draft_output(COPY_BODY)

    final, record = run(world, draft, first)

    assert final is first and record.revised is False and draft.calls == []
    assert record.violations_before == [] and record.violations_after == []
    assert record.precedent_copy_before == record.precedent_copy_after == 2
    assert record.repetition_before == 0


def test_a_fresh_draft_with_precedents_is_not_revised(world):
    bundle, _ = world
    bundle.precedents = [_precedent()]
    draft = StubDraftModel()
    final, record = run(world, draft, draft_output(NEW_BODY))
    assert draft.calls == [] and record.revised is False
    assert record.precedent_copy_before == record.precedent_copy_after == 0
