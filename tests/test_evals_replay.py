"""Replay eval: baseline vs candidate scoring, as-of isolation, matrix, errors, CLI.

No test calls a real model: draft and judge models are stubs.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from itertools import count
from types import SimpleNamespace

import psycopg
import pytest
from typer.testing import CliRunner

from relay import repo
from relay.db import run_migrations_on
from relay.drafting import context as ctx
from relay.drafting.backfill import similarity
from relay.drafting.model import DraftModelError
from relay.drafting.prompts import SYSTEM_PROMPT, DraftOutput, build_payload
from relay.drafting.rubric import AnthropicRubricModel, RubricError, rubric_record
from relay.evals import cli
from relay.evals import replay as replay_mod
from relay.evals.replay import Candidate, CaseResult, ReplayReport, replay
from relay.models import Account, Decision, Draft
from relay.usage import LEDGER
from test_drafting_support import (
    StubJudge,
    StubRubric,
    add_message,
    add_thread,
    day,
    rubric_verdict,
)

runner = CliRunner()

NOW = day(30)
FINAL = "Booked the Orion room for Thursday at 3pm. See you there."
LATE = "LATE-SECRET-MARKER: Actually, make it Friday."
CAND = Candidate(prompt_version="draft-v2")
_keys = count()


class ScriptedDraft:
    """Draft stub: `body_for(payload)` decides the body; payloads are kept for inspection."""

    model_name = "stub-candidate"

    def __init__(self, body_for):
        self.body_for = body_for
        self.payloads: list = []

    def invoke(self, payload):
        self.payloads.append(payload)
        body = self.body_for(payload)
        if isinstance(body, Exception):
            raise body
        return DraftOutput(
            body=body,
            rationale="r",
            context_used=[],
            predicted_decision="edit",
            prediction_confidence=0.5,
        )


def fixed(body):
    return ScriptedDraft(lambda _p: body)


@pytest.fixture
def me(conn):
    return repo.upsert_account(conn, Account(email="me@example.test", display_name="Pat Doe"))


def backfill_case(
    conn, me, *, subject="Planning sync", draft_body="Hi Alice, sure.", final=FINAL,
    judge=None, label="edit", reply_day=1.0, trajectory=None, with_late=True, edit_category=None,
):  # fmt: skip
    """A backfill decision: inbound m (reply_day-1), the real reply O, a later inbound."""
    key = next(_keys)
    thread = add_thread(conn, me, f"t-{key}", subject)
    m = add_message(conn, me, thread, f"m-{key}", "inbound", day(reply_day - 1), "Can we sync?")
    reply = add_message(conn, me, thread, f"o-{key}", "outbound", day(reply_day), final)
    late = None
    if with_late:
        late = add_message(conn, me, thread, f"late-{key}", "inbound", day(reply_day + 2), LATE)
    if trajectory is None:
        as_of = reply.sent_at - timedelta(seconds=1)
        trajectory = {**ctx.gather(conn, thread.id, as_of=as_of).trajectory(), "backfill": True}
    trajectory = {**trajectory, "reply_message_id": str(reply.id)}
    draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=thread.id, trigger_message_id=m.id, kind="reply", body=draft_body,
            model="old-model", prompt_version="draft-v1", trajectory=trajectory,
            predicted_decision="edit", prediction_confidence=0.6,
        ),
    )  # fmt: skip
    decision = repo.insert_decision(
        conn,
        Decision(
            draft_id=draft.id,
            label=label,
            final_body=final,
            source="backfill",
            judge=judge,
            edit_category=edit_category or (judge or {}).get("category"),
            feedback="backfill similarity=0.99",  # a stale number the replay must not trust
        ),
    )
    return SimpleNamespace(thread=thread, m=m, reply=reply, late=late, draft=draft, d=decision)


def inbox_case(conn, me, *, subject="Inbox thread", body="Thursday works.", label="accept",
               final=None, judge=None, created=None):  # fmt: skip
    """An inbox decision: inbound at created-2 days, draft at `created`, a later inbound."""
    created = created or day(5)
    key = next(_keys)
    thread = add_thread(conn, me, f"ti-{key}", subject)
    m = add_message(conn, me, thread, f"im-{key}", "inbound", created - timedelta(days=2), "Hi?")
    late = add_message(conn, me, thread, f"il-{key}", "inbound", created + timedelta(days=1), LATE)
    draft = repo.insert_draft(
        conn,
        Draft(thread_id=thread.id, trigger_message_id=m.id, kind="reply", body=body,
              trajectory=ctx.gather(conn, thread.id, as_of=created).trajectory(),
              created_at=created),
    )  # fmt: skip
    decision = repo.insert_decision(
        conn,
        Decision(draft_id=draft.id, label=label, final_body=final if final else body,
                 judge=judge, edit_category=(judge or {}).get("category"),
                 created_at=created + timedelta(minutes=5)),
    )  # fmt: skip
    return SimpleNamespace(thread=thread, m=m, late=late, draft=draft, d=decision)


def run(conn, draft, judge=None, rubric=None, **kw):
    kw.setdefault("candidate", CAND)
    kw.setdefault("now", NOW)
    return replay(
        conn, draft_model=draft, judge_model=judge or StubJudge(), rubric_model=rubric, **kw
    )


def draft_in(payload):
    """The draft body a rubric payload carries."""
    return payload.user.split("<draft words=", 1)[1].split(">\n", 1)[1].split("\n</draft>")[0]


def by_draft(rules, default=None):
    """Rubric stub: `rules` maps a draft body to a verdict (or exception)."""
    return StubRubric(lambda p: rules.get(draft_in(p).strip(), default or rubric_verdict()))


def table_counts(conn):
    return {
        t: conn.execute(f"select count(*) from {t}").fetchone()[0]
        for t in ("decisions", "drafts", "outcomes", "triage_decisions")
    }


# --- scoring ----------------------------------------------------------------------------


def test_baseline_is_recomputed_and_perfect_candidate_scores_one(conn, me):
    c = backfill_case(conn, me, draft_body="Hi Alice, sure.")
    judge = StubJudge()
    report = run(conn, fixed(FINAL), judge)

    assert report.n == 1 and not report.errors and not report.skipped
    case = report.cases[0]
    assert case.decision_id == c.d.id and case.subject == "Planning sync"
    # The decision's feedback claims 0.99; the replay rescored the stored body itself.
    assert case.baseline_similarity == similarity("Hi Alice, sure.", FINAL) < 0.5
    assert case.candidate_similarity == 1.0
    assert case.delta == pytest.approx(1.0 - case.baseline_similarity)
    assert (report.improved, report.regressed, report.unchanged) == (1, 0, 0)
    assert report.candidate_mean == 1.0 and report.candidate_median == 1.0
    assert report.baseline_mean == case.baseline_similarity
    # A candidate that already matches the human needs no gap verdict.
    assert judge.calls == [] and case.candidate_category is None and case.missing_items == []
    assert case.candidate_body == FINAL


def test_garbage_candidate_regresses_and_is_judged(conn, me):
    case_row = inbox_case(conn, me, subject="Quarterly numbers", body="Thursday works for me.")
    judge = StubJudge(category="missing_context", items=["meeting room"])
    report = run(conn, fixed("zzzz qqqq xxxx"), judge)

    assert report.n == 1
    case = report.cases[0]
    assert case.baseline_similarity == 1.0  # an accept: draft == final
    assert case.candidate_similarity < 0.2
    assert (report.improved, report.regressed, report.unchanged) == (0, 1, 0)
    assert report.largest_regressions == [case]
    assert len(judge.calls) == 1
    assert case.candidate_category == "missing_context" and case.missing_items == ["meeting room"]
    text = report.as_text()
    assert "Quarterly numbers" in text and str(case_row.d.id)[:8] in text
    assert "regressed (delta < -0.05): 1" in text


def test_unchanged_within_threshold(conn, me):
    inbox_case(conn, me, body="Thursday works for me.")
    report = run(conn, fixed("Thursday works for me."))
    assert (report.improved, report.regressed, report.unchanged) == (0, 0, 1)
    assert report.largest_regressions == []


def test_largest_regressions_capped_and_ordered(conn, me):
    for i in range(7):
        inbox_case(conn, me, subject=f"S{i}", body=f"Thursday works {i}.", created=day(5 + i))
    # Candidate gets worse with each newer case: more characters replaced by noise.
    bodies = iter(["Thursday works 6!", "Thurs", "Thursday xx", "zzzzzzzz", "qq", "Th", "Thursday"])
    report = run(conn, ScriptedDraft(lambda _p: next(bodies)))
    worst = report.largest_regressions
    assert len(worst) == 5
    assert [c.delta for c in worst] == sorted(c.delta for c in worst)


# --- category shift ---------------------------------------------------------------------


def test_category_shift_matrix_from_stored_judge_and_stub_judge(conn, me):
    style = {"category": "style_tone", "explanation": "x", "missing_items": []}
    missing = {"category": "missing_context", "explanation": "y", "missing_items": ["price"]}
    backfill_case(conn, me, subject="A", judge=style, reply_day=2)
    backfill_case(conn, me, subject="B", judge=missing, reply_day=3)
    backfill_case(conn, me, subject="C", judge=missing, reply_day=4)
    inbox_case(conn, me, subject="D", body="Fine.", created=day(8))  # accept, no verdict
    # Candidate: perfect for case A, garbage everywhere else; the judge calls those style_tone.
    report = run(
        conn,
        ScriptedDraft(lambda p: FINAL if "thread subject: A\n" in p.user else "noise noise noise"),
        StubJudge(category="style_tone"),
    )
    assert report.n == 4
    assert report.category_shifts == {
        "missing_context": {"style_tone": 2},
        "none": {"style_tone": 1},  # the accepted case had no stored verdict
        "style_tone": {"none": 1},  # a perfect candidate has no gap to judge
    }
    assert "missing_context" in report.as_text() and "->" in report.as_text()


def test_matrix_keeps_perfect_candidates_as_none(conn, me):
    missing = {"category": "missing_context", "explanation": "y", "missing_items": ["price"]}
    backfill_case(conn, me, judge=missing)
    report = run(conn, fixed(FINAL))
    assert report.category_shifts == {"missing_context": {"none": 1}}


def test_baseline_category_falls_back_to_edit_category_column(conn, me):
    # Rows logged before migration 0003 have edit_category but no judge json.
    backfill_case(conn, me, edit_category="style_tone")
    report = run(conn, fixed("noise"), StubJudge(category="missing_context"))
    assert report.cases[0].baseline_category == "style_tone"


# --- as-of isolation ---------------------------------------------------------------------


def test_backfill_context_is_cut_at_the_reply_time(conn, me):
    c = backfill_case(conn, me)
    draft = fixed(FINAL)
    report = run(conn, draft)

    assert report.cases[0].as_of == c.reply.sent_at - timedelta(seconds=1)
    prompt = draft.payloads[0].user
    assert "Can we sync?" in prompt  # the inbound the reply answered
    assert FINAL not in prompt  # the real reply is the answer key, not context
    assert "LATE-SECRET-MARKER" not in prompt  # nor anything that came after it
    assert report.cases[0].trajectory_mismatch == []
    assert report.trajectory_mismatches == 0
    assert str(c.late.id) not in report.cases[0].replay_trajectory["messages_read"]


def test_inbox_context_is_cut_at_the_draft_time(conn, me):
    c = inbox_case(conn, me)
    draft = fixed("Thursday works.")
    report = run(conn, draft)
    assert report.cases[0].as_of == c.draft.created_at
    assert "LATE-SECRET-MARKER" not in draft.payloads[0].user
    assert report.cases[0].trajectory_mismatch == []


def test_trajectory_mismatch_is_flagged_and_counted(conn, me):
    bad = {"messages_read": ["not-the-real-id"]}  # keys it lacks are not compared
    backfill_case(conn, me, subject="Drifted", trajectory=bad, reply_day=3)
    backfill_case(conn, me, subject="Stable", reply_day=2)
    report = run(conn, fixed(FINAL), limit=10)
    by_subject = {c.subject: c for c in report.cases}
    assert by_subject["Drifted"].trajectory_mismatch == ["messages_read"]
    assert by_subject["Drifted"].stored_trajectory["messages_read"] == ["not-the-real-id"]
    assert by_subject["Stable"].trajectory_mismatch == []
    assert report.trajectory_mismatches == 1
    assert "trajectory mismatches (context differs from the stored draft's): 1" in report.as_text()


def test_backfill_without_reply_row_anchors_on_the_trigger_message(conn, me):
    key = next(_keys)
    thread = add_thread(conn, me, f"t-nr-{key}", "No reply row")
    m = add_message(conn, me, thread, f"nr-m-{key}", "inbound", day(10), "Question?")
    add_message(conn, me, thread, f"nr-o-{key}", "outbound", day(11), FINAL)
    d = repo.insert_draft(
        conn, Draft(thread_id=thread.id, trigger_message_id=m.id, kind="reply", body="x",
                    trajectory={"backfill": True}),
    )  # fmt: skip
    repo.insert_decision(
        conn, Decision(draft_id=d.id, label="edit", final_body=FINAL, source="backfill")
    )
    draft = fixed(FINAL)
    report = run(conn, draft, source="backfill")
    assert report.cases[0].as_of == m.sent_at
    assert FINAL not in draft.payloads[0].user


# --- selection ---------------------------------------------------------------------------


def test_cases_are_newest_first_by_original_event_and_limited(conn, me):
    # Insert out of order: backfill decisions are all "created" at insert time, so the replay
    # must order by the real reply time instead.
    backfill_case(conn, me, subject="mid", reply_day=6)
    backfill_case(conn, me, subject="new", reply_day=9)
    backfill_case(conn, me, subject="old", reply_day=3)
    report = run(conn, fixed(FINAL), limit=2)
    assert [c.subject for c in report.cases] == ["new", "mid"]


def test_source_label_email_and_age_filters(conn, me):
    other = repo.upsert_account(conn, Account(email="other@example.test"))
    backfill_case(conn, me, subject="bf-edit", reply_day=9)
    backfill_case(conn, me, subject="bf-accept", label="accept", reply_day=8)
    inbox_case(conn, me, subject="inbox-accept", created=day(7))
    inbox_case(conn, other, subject="other-account", created=day(6))
    backfill_case(conn, me, subject="ancient", reply_day=-400)

    def subjects(**kw):
        return {c.subject for c in run(conn, fixed(FINAL), limit=20, **kw).cases}

    assert subjects(source="backfill") == {"bf-edit", "bf-accept"}
    assert subjects(source="inbox") == {"inbox-accept", "other-account"}
    assert subjects(labels=("edit",)) == {"bf-edit"}
    assert subjects(account_email="other@example.test") == {"other-account"}
    assert "ancient" not in subjects() and "ancient" in subjects(since_days=1000)
    with pytest.raises(ValueError, match="unknown account"):
        run(conn, fixed(FINAL), account_email="nobody@example.test")


def test_label_filter_excludes_respond_and_ignore(conn, me):
    c = inbox_case(conn, me)
    repo.insert_decision(
        conn, Decision(draft_id=c.draft.id, label="respond", feedback="shorter", source="inbox")
    )
    assert run(conn, fixed("Thursday works.")).n == 1  # only the accept


# --- candidate configuration -------------------------------------------------------------


def test_candidate_system_prompt_reaches_the_model(conn, me):
    backfill_case(conn, me)
    default, custom = fixed(FINAL), fixed(FINAL)
    run(conn, default)
    run(conn, custom, candidate=Candidate("draft-v2", system_prompt="BE TERSE."))
    assert default.payloads[0].system.startswith(SYSTEM_PROMPT)
    assert custom.payloads[0].system.startswith("BE TERSE.")
    assert SYSTEM_PROMPT not in custom.payloads[0].system
    assert "You are writing as Pat Doe <me@example.test>." in custom.payloads[0].system


def test_build_payload_default_is_unchanged_by_the_override_hook(conn, me):
    c = backfill_case(conn, me)
    bundle = ctx.gather(conn, c.thread.id, as_of=c.reply.sent_at - timedelta(seconds=1))
    assert build_payload(bundle, "reply") == build_payload(
        bundle, "reply", system_prompt_override=None
    )
    assert build_payload(bundle, "reply", system_prompt_override="X").user == (
        build_payload(bundle, "reply").user
    )


def test_real_model_is_built_from_the_candidate(conn, me, monkeypatch):
    backfill_case(conn, me)
    made = []

    class FakeDraft(ScriptedDraft):
        effort = "medium"

        def __init__(self, model="default"):
            super().__init__(lambda _p: FINAL)
            self.model_name = model
            made.append(self)

    monkeypatch.setattr(replay_mod, "AnthropicDraftModel", FakeDraft)
    monkeypatch.setattr(replay_mod, "AnthropicJudgeModel", lambda: StubJudge())
    report = replay(conn, candidate=Candidate("v3", model_name="claude-x", effort="high"), now=NOW)
    assert made[0].model_name == "claude-x" and made[0].effort == "high"
    assert report.draft_model == "claude-x" and report.n == 1
    replay(conn, candidate=Candidate("v3"), now=NOW)
    assert made[1].model_name == replay_mod.DRAFT_MODEL and made[1].effort == "medium"


# --- persistence, errors, JSON -----------------------------------------------------------


def test_replay_writes_nothing(conn, me):
    backfill_case(conn, me, subject="a", reply_day=3)
    inbox_case(conn, me, subject="b")
    before = table_counts(conn)
    report = run(conn, fixed("noise noise"), StubJudge(), limit=10)
    assert report.n == 2
    assert table_counts(conn) == before


def test_model_errors_are_counted_and_skipped(conn, me):
    ok = backfill_case(conn, me, subject="ok", reply_day=4)
    bad = backfill_case(conn, me, subject="bad", reply_day=5)
    draft = ScriptedDraft(
        lambda p: DraftModelError("boom") if "thread subject: bad\n" in p.user else FINAL
    )
    report = run(conn, draft, limit=10)
    assert [c.subject for c in report.cases] == ["ok"]
    assert report.n == 1 and report.cases[0].decision_id == ok.d.id
    assert report.errors == [{"decision_id": str(bad.d.id), "error": "boom"}]
    assert f"error on decision {str(bad.d.id)[:8]}: boom" in report.as_text()


def test_judge_errors_are_counted_and_skipped(conn, me):
    backfill_case(conn, me)

    class BrokenJudge:
        model_name = "broken"

        def invoke(self, payload):
            raise DraftModelError("judge down")

    report = run(conn, fixed("noise"), BrokenJudge())
    assert report.n == 0 and len(report.errors) == 1
    assert report.errors[0]["error"] == "judge down"
    assert report.baseline_mean is None


def test_cases_without_context_or_final_text_are_skipped_not_errors(conn, me):
    # A thread whose only mail is newer than the cutoff has nothing to draft from.
    key = next(_keys)
    thread = add_thread(conn, me, f"t-empty-{key}", "Empty")
    future = add_message(conn, me, thread, f"e-{key}", "inbound", day(20), "later")
    draft = repo.insert_draft(
        conn, Draft(thread_id=thread.id, trigger_message_id=future.id, kind="reply", body="x",
                    created_at=day(10)),
    )  # fmt: skip
    repo.insert_decision(
        conn, Decision(draft_id=draft.id, label="edit", final_body="y", created_at=day(10))
    )
    nofinal = repo.insert_draft(
        conn, Draft(thread_id=thread.id, kind="reply", body="x", created_at=day(11))
    )
    repo.insert_decision(conn, Decision(draft_id=nofinal.id, label="edit", created_at=day(11)))
    report = run(conn, fixed("anything"))
    assert report.n == 0 and not report.errors
    reasons = sorted(s["reason"] for s in report.skipped)
    assert reasons == sorted([replay_mod.SKIP_NO_CONTEXT, replay_mod.SKIP_NO_FINAL])


def test_empty_log_reports_cleanly(conn, me):
    report = run(conn, fixed("x"))
    assert report.n == 0 and report.baseline_mean is None
    text = report.as_text()
    assert "cases: 0" in text and "n/a" in text and "(no cases)" in text


def test_write_json_round_trips(conn, me, tmp_path):
    c = backfill_case(conn, me, judge={"category": "style_tone", "missing_items": []})
    report = run(conn, fixed("noise"), StubJudge(category="missing_context", items=["price"]))
    out = report.write_json(tmp_path / "report.json")
    data = json.loads(out.read_text())
    assert data["candidate"]["prompt_version"] == "draft-v2"
    assert data["summary"]["n"] == 1 and data["summary"]["regressed"] == 1
    assert data["summary"]["category_shifts"] == {"style_tone": {"missing_context": 1}}
    case = data["cases"][0]
    assert case["decision_id"] == str(c.d.id) and case["missing_items"] == ["price"]
    assert case["delta"] == pytest.approx(report.cases[0].delta)
    assert case["candidate_body"] == "noise"


# --- self-check ---------------------------------------------------------------------------

FILLER_FINAL = "Hope things are going well. " + FINAL


def filler_then_final():
    """Draft stub that writes a filler first and the clean text when asked to revise."""
    return ScriptedDraft(lambda p: FINAL if "<revise>" in p.user else FILLER_FINAL)


def test_the_candidate_goes_through_check_and_revise(conn, me):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    inbox_case(conn, me, body="Thursday works for me.", created=day(5))
    draft = ScriptedDraft(
        lambda p: FINAL if "<revise>" in p.user or "Hi?" not in p.user else FILLER_FINAL
    )
    report = run(conn, draft)

    assert report.n == 2
    revised = [c for c in report.cases if c.candidate_revised]
    assert len(revised) == 1 and report.revised == 1
    assert revised[0].candidate_body == FINAL  # scored after the revision
    assert revised[0].candidate_similarity == similarity(FINAL, "Thursday works for me.")
    assert len(draft.payloads) == 3  # two cases plus one revision call
    assert "candidate drafts revised by the self-check: 1 of 2" in report.as_text()
    assert report.to_dict()["summary"]["revised"] == 1
    assert report.to_dict()["cases"][0]["candidate_revised"] in (True, False)


def test_a_clean_candidate_is_not_revised(conn, me):
    backfill_case(conn, me)
    draft = fixed(FINAL)
    report = run(conn, draft)
    assert report.revised == 0 and not report.cases[0].candidate_revised
    assert len(draft.payloads) == 1
    assert "revised by the self-check: 0 of 1" in report.as_text()


def test_the_candidate_rubric_is_the_one_on_the_revised_body(conn, me):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    rubric = by_draft({FILLER_FINAL: rubric_verdict(unsupported_claims=["a room"])})
    report = run(conn, filler_then_final(), rubric=rubric)

    (case,) = report.cases
    assert case.candidate_revised and case.candidate_body == FINAL
    assert case.candidate_rubric["unsupported_claims"] == [] and case.candidate_rubric["sendable"]
    assert len(rubric.calls) == 3  # draft, revision, then the stored baseline


def test_a_candidate_revision_does_not_change_the_baseline_or_write_anything(conn, me):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    before = table_counts(conn)
    report = run(conn, filler_then_final(), rubric=StubRubric())
    assert table_counts(conn) == before
    assert report.cases[0].baseline_similarity == similarity("Hi Alice, sure.", FINAL)


# --- rubric ------------------------------------------------------------------------------

BAD = rubric_verdict(
    questions_addressed=False, unanswered_questions=["when?"], unsupported_claims=["a room"],
    sendable=False,
)  # fmt: skip


def test_rubric_judges_baseline_and_candidate_with_the_same_context(conn, me):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    rubric = by_draft({"Hi Alice, sure.": BAD})
    report = run(conn, fixed(FINAL), rubric=rubric)

    (case,) = report.cases
    assert case.baseline_rubric["sendable"] is False and case.baseline_rubric[
        "score"
    ] == pytest.approx(4 / 6)
    assert case.baseline_rubric["correctness_score"] == 0.5
    assert case.baseline_rubric["failed"] == ["questions", "claims"]
    assert case.candidate_rubric["sendable"] is True and case.candidate_rubric["score"] == 1.0
    assert len(rubric.calls) == 2
    cand, base = rubric.calls  # the candidate is judged inside the self-check, then the baseline
    assert "Hi Alice, sure." in base.user and FINAL in cand.user
    for payload in rubric.calls:
        assert "Can we sync?" in payload.user  # the inbound that was answered
        assert LATE not in payload.user  # as-of cut applies to the rubric context too
    strip = lambda p: p.user.split("<draft")[0] + p.user.split("</draft>")[1]  # noqa: E731
    assert strip(base) == strip(cand)  # same trigger, band and bundle

    assert report.baseline_sendable_rate == 0.0 and report.candidate_sendable_rate == 1.0
    assert report.baseline_rubric_mean == pytest.approx(4 / 6)
    assert report.baseline_correctness_mean == 0.5 and report.candidate_rubric_mean == 1.0
    shifts = report.rubric_shifts
    assert shifts["questions"] == {
        "baseline_failed": 1, "candidate_failed": 0, "fixed": 1, "broke": 0,
    }  # fmt: skip
    assert shifts["length"]["baseline_failed"] == 0
    assert shifts["unsendable"]["fixed"] == 1

    text = report.as_text()
    assert "sendable rate" in text and "mean score" in text
    assert "0.00" in text and "1.00" in text and "questions" in text
    # difflib similarity is still reported next to it
    assert "similarity to the human's text" in text and report.candidate_mean == 1.0


def test_rubric_shows_a_regression_the_similarity_misses(conn, me):
    inbox_case(conn, me, body="Thursday works for me.")
    rubric = by_draft(
        {
            "Thursday works for me!": rubric_verdict(
                unsupported_commitments=["Thursday"], sendable=False
            )
        }
    )
    report = run(conn, fixed("Thursday works for me!"), rubric=rubric)
    assert (report.improved, report.regressed, report.unchanged) == (0, 0, 1)  # wording ~same
    assert report.baseline_sendable_rate == 1.0 and report.candidate_sendable_rate == 0.0
    assert report.rubric_shifts["commitments"]["broke"] == 1


def test_rubric_off_by_default(conn, me):
    backfill_case(conn, me)
    report = run(conn, fixed("noise"))
    (case,) = report.cases
    assert case.baseline_rubric is None and case.candidate_rubric is None
    assert report.baseline_sendable_rate is None and report.candidate_rubric_mean is None
    assert report.rubric_shifts == {}
    assert "sendable rate" not in report.as_text()


def test_rubric_error_on_one_case_does_not_kill_the_run(conn, me):
    backfill_case(conn, me, subject="first", reply_day=4)
    backfill_case(conn, me, subject="second", reply_day=5)
    bodies = iter(["cand one", "cand two"])
    draft = ScriptedDraft(lambda _p: next(bodies))
    rubric = by_draft({"cand one": RubricError("rubric down")})  # newest case drafted first
    report = run(conn, draft, rubric=rubric)

    assert report.n == 2 and report.errors == []
    assert len(report.rubric_errors) == 1
    assert report.rubric_errors[0]["side"] == "candidate"
    assert report.rubric_errors[0]["error"] == "rubric down"
    broken = next(c for c in report.cases if c.candidate_rubric is None)
    ok = next(c for c in report.cases if c.candidate_rubric is not None)
    assert broken.baseline_rubric is not None and ok.baseline_rubric is not None
    assert report.candidate_sendable_rate == 1.0  # over the one judged candidate
    assert len(report.rubric_shifts["questions"]) == 4 and (
        report.rubric_shifts["questions"]["baseline_failed"] == 0
    )  # shifts count only cases judged on both sides
    assert "rubric error (candidate) on decision" in report.as_text()
    assert report.to_dict()["summary"]["rubric_errors"] == 1


def test_rubric_numbers_reach_the_json_report(conn, me, tmp_path):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    report = run(conn, fixed(FINAL), rubric=by_draft({"Hi Alice, sure.": BAD}))
    data = json.loads(report.write_json(tmp_path / "r.json").read_text())
    summary = data["summary"]
    assert summary["baseline_sendable_rate"] == 0.0 and summary["candidate_sendable_rate"] == 1.0
    assert (
        summary["baseline_rubric_mean"] == pytest.approx(4 / 6)
        and summary["candidate_rubric_mean"] == 1.0
    )
    assert summary["rubric_shifts"]["claims"]["fixed"] == 1
    case = data["cases"][0]
    assert case["baseline_rubric"]["unsupported_claims"] == ["a room"]
    assert case["candidate_rubric"]["model"] == "stub-rubric"


# --- CLI ---------------------------------------------------------------------------------


@pytest.fixture
def cli_env(fresh_db, monkeypatch):
    """The CLI against the test database with `replay` replaced; returns the call log."""
    conn, url = fresh_db
    run_migrations_on(conn)  # the command records its result in eval_runs
    calls: list[dict] = []
    case = CaseResult(
        decision_id=_uuid(1), draft_id=_uuid(2), thread_id=_uuid(3), subject="Budget review",
        label="edit", source="backfill", baseline_similarity=0.8, candidate_similarity=0.4,
        baseline_category="style_tone", candidate_category="missing_context",
        missing_items=["price"], candidate_body="b", trajectory_mismatch=[],
        stored_trajectory={}, replay_trajectory={}, as_of=day(1),
    )  # fmt: skip

    def fake_replay(conn, **kw):
        calls.append(kw)
        report = ReplayReport(candidate=kw["candidate"], draft_model="m", judge_model="j")
        report.cases.append(case)
        return report

    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    monkeypatch.setattr(replay_mod, "replay", fake_replay)
    return calls


def _uuid(n):
    from uuid import UUID

    return UUID(int=n)


def test_cli_replay_passes_options_and_prints_report(cli_env, tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Write like a pirate.\n")
    out = tmp_path / "r.json"
    result = runner.invoke(
        cli.app,
        ["replay", "--prompt-version", "draft-v2", "--system-prompt-file", str(prompt),
         "--model", "claude-x", "--effort", "low", "--email", "me@example.test",
         "--limit", "7", "--source", "backfill", "--out", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    (call,) = cli_env
    assert call["candidate"] == Candidate(
        "draft-v2", system_prompt="Write like a pirate.\n", model_name="claude-x", effort="low"
    )
    assert (call["account_email"], call["limit"], call["source"]) == (
        "me@example.test",
        7,
        "backfill",
    )
    assert "draft-v2" in result.output and "Budget review" in result.output
    assert json.loads(out.read_text())["summary"]["regressed"] == 1


def test_cli_replay_defaults(cli_env):
    result = runner.invoke(cli.app, ["replay", "--prompt-version", "p"])
    assert result.exit_code == 0, result.output
    (call,) = cli_env
    assert call["candidate"] == Candidate("p")
    assert (call["account_email"], call["limit"], call["source"]) == (None, 50, None)


@pytest.mark.parametrize(
    "args",
    [
        ["--effort", "extreme"],
        ["--source", "gmail"],
        ["--limit", "0"],
    ],
)
def test_cli_replay_rejects_bad_options(cli_env, args):
    result = runner.invoke(cli.app, ["replay", "--prompt-version", "p", *args])
    assert result.exit_code == 2 and cli_env == []


def test_cli_replay_style_profile_default_latest_and_file(cli_env, fresh_db, tmp_path):
    from relay.drafting.style import DEFAULT_STYLE_PROFILE, insert_style_profile

    conn, _ = fresh_db
    base = ["replay", "--prompt-version", "p", "--style-profile"]
    result = runner.invoke(cli.app, [*base, "default"])
    assert result.exit_code == 0, result.output
    assert cli_env[-1]["candidate"].style_profile_override == DEFAULT_STYLE_PROFILE

    # `latest` needs a mailbox with a stored profile
    none = runner.invoke(cli.app, [*base, "latest", "--email", "me@example.test"])
    assert none.exit_code == 1 and "no stored style profile" in none.output
    no_email = runner.invoke(cli.app, [*base, "latest"])
    assert no_email.exit_code == 2
    assert len(cli_env) == 1  # neither reached the replay

    insert_style_profile(conn, "me@example.test", "## Openers\nStored voice.")
    result = runner.invoke(cli.app, [*base, "latest", "--email", "me@example.test"])
    assert result.exit_code == 0, result.output
    assert cli_env[-1]["candidate"].style_profile_override == "## Openers\nStored voice."
    config = conn.execute(
        "select config from eval_runs order by created_at desc limit 1"
    ).fetchone()
    assert config[0]["style_profile"] == "latest" and config[0]["style_profile_version"] == 1

    f = tmp_path / "profile.md"
    f.write_text("## Openers\nFrom a file.\n")
    result = runner.invoke(cli.app, [*base, str(f)])
    assert result.exit_code == 0, result.output
    assert cli_env[-1]["candidate"].style_profile_override == "## Openers\nFrom a file.\n"
    config = conn.execute(
        "select config from eval_runs order by created_at desc limit 1"
    ).fetchone()
    assert config[0]["style_profile"] == str(f)

    missing = runner.invoke(cli.app, [*base, str(tmp_path / "nope.md")])
    assert missing.exit_code == 2

    runner.invoke(cli.app, ["replay", "--prompt-version", "p"])
    assert cli_env[-1]["candidate"].style_profile_override is None
    config = conn.execute(
        "select config from eval_runs order by created_at desc limit 1"
    ).fetchone()
    assert "style_profile" not in config[0]


def test_cli_replay_rejects_empty_or_missing_prompt_file(cli_env, tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n")
    for path in (empty, tmp_path / "missing.txt"):
        result = runner.invoke(
            cli.app, ["replay", "--prompt-version", "p", "--system-prompt-file", str(path)]
        )
        assert result.exit_code == 2
    assert cli_env == []


def test_cli_replay_help_warns_about_cost():
    result = runner.invoke(cli.app, ["replay", "--help"])
    flat = " ".join(result.output.split())
    assert result.exit_code == 0
    assert "once per case" in flat and "judge" in flat and "credits" in flat


def rubric_report(candidate):
    good = rubric_record(rubric_verdict(), "stub-rubric")
    bad = rubric_record(BAD, "stub-rubric")
    case = CaseResult(
        decision_id=_uuid(1), draft_id=_uuid(2), thread_id=_uuid(3), subject="Budget review",
        label="edit", source="backfill", baseline_similarity=0.5, candidate_similarity=0.5,
        baseline_category=None, candidate_category=None, missing_items=[], candidate_body="b",
        trajectory_mismatch=[], stored_trajectory={}, replay_trajectory={}, as_of=day(1),
        baseline_rubric=bad, candidate_rubric=good,
    )  # fmt: skip
    report = ReplayReport(candidate=candidate, draft_model="m", judge_model="j")
    report.cases.append(case)
    return report


def test_cli_replay_records_rubric_numbers_in_eval_runs(fresh_db, cli_env, monkeypatch):
    conn, _ = fresh_db
    calls = []

    def fake(c, **kw):
        calls.append(kw)
        return rubric_report(kw["candidate"])

    monkeypatch.setattr(replay_mod, "replay", fake)
    result = runner.invoke(cli.app, ["replay", "--prompt-version", "draft-v9"])
    assert result.exit_code == 0, result.output
    assert isinstance(calls[0]["rubric_model"], AnthropicRubricModel)
    assert "sendable rate" in result.output
    (metrics,) = conn.execute("select metrics from eval_runs where name = 'draft-v9'").fetchone()
    assert metrics["baseline_sendable_rate"] == 0.0 and metrics["candidate_sendable_rate"] == 1.0
    assert (
        metrics["baseline_rubric_mean"] == pytest.approx(4 / 6)
        and metrics["candidate_rubric_mean"] == 1.0
    )
    assert metrics["n"] == 1  # the old metrics are still recorded


def test_cli_replay_no_rubric_passes_no_model(cli_env):
    result = runner.invoke(cli.app, ["replay", "--prompt-version", "p", "--no-rubric"])
    assert result.exit_code == 0, result.output
    assert cli_env[0]["rubric_model"] is None


# --- repetition ---------------------------------------------------------------------------

SAID = "I am very interested in the platform engineer role and I am available next week."
REPEATING = f"Hi Alice,\n\n{SAID} Thursday works."


def test_replay_measures_repetition_of_the_users_earlier_mail_on_both_sides(conn, me, tmp_path):
    for _ in range(2):
        case = backfill_case(conn, me, draft_body=REPEATING)
        add_message(conn, me, case.thread, f"said-{next(_keys)}", "outbound", day(0.5), SAID)
    backfill_case(conn, me, draft_body="Thursday works for me.")  # nothing earlier to repeat
    clean = backfill_case(conn, me, draft_body="Thursday works for me.")  # clean draft, but
    add_message(conn, me, clean.thread, f"said-{next(_keys)}", "outbound", day(0.5), SAID)

    report = run(conn, fixed(FINAL))  # the candidate never repeats
    assert sorted(bool(c.baseline_repetition) for c in report.cases) == [False, False, True, True]
    assert all(c.candidate_repetition == 0 for c in report.cases)
    assert report.baseline_repetition_rate == 0.5
    assert report.candidate_repetition_rate == 0.0
    assert (report.repetition_fixed, report.repetition_broke) == (2, 0)

    # a candidate that repeats the earlier mail (the revision stub repeats it again)
    broke = run(conn, fixed(REPEATING))
    assert broke.candidate_repetition_rate == 0.75
    assert (broke.repetition_fixed, broke.repetition_broke) == (0, 1)  # the clean draft broke
    assert broke.revised == 3

    text = report.as_text()
    assert "repetition (deterministic, against the user's own earlier mail in the thread)" in text
    assert "fixed by the candidate: 2, broken by it: 0" in text
    data = json.loads(report.write_json(tmp_path / "r.json").read_text())
    assert data["summary"]["baseline_repetition_rate"] == 0.5
    assert data["summary"]["candidate_repetition_rate"] == 0.0
    assert data["summary"]["repetition_fixed"] == 2 and data["summary"]["repetition_broke"] == 0
    assert {c["baseline_repetition"] > 0 for c in data["cases"]} == {True, False}
    assert report.repetition_metrics() == {
        "baseline_repetition_rate": 0.5,
        "repetition_rate": 0.0,
    }


def test_replay_does_not_count_the_real_reply_as_already_said(conn, me):
    # the user's real reply is the answer, so a draft equal to it must not look like a repeat
    backfill_case(conn, me, draft_body=FINAL)
    report = run(conn, fixed(FINAL))
    assert report.baseline_repetition_rate == 0.0 and report.candidate_repetition_rate == 0.0


def test_repetition_rates_are_none_without_cases(conn, me):
    report = run(conn, fixed(FINAL))
    assert report.baseline_repetition_rate is None and report.candidate_repetition_rate is None
    assert report.repetition_fixed == 0 and report.repetition_broke == 0


def test_the_cli_records_the_repetition_metrics(cli_env):
    result = runner.invoke(cli.app, ["replay", "--prompt-version", "draft-v9"])
    assert result.exit_code == 0, result.output
    assert "repetition (deterministic" in result.output


# --- voice and prose ---------------------------------------------------------------------

OFF_VOICE = rubric_verdict(
    voice_match=2, voice_mismatch="far too formal", prose_ok=False, prose_issues=["filler"]
)


def test_report_carries_voice_means_prose_rates_and_the_correctness_mean(conn, me, tmp_path):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    rubric = by_draft({"Hi Alice, sure.": OFF_VOICE}, default=rubric_verdict(voice_match=4))
    report = run(conn, fixed(FINAL), rubric=rubric)

    assert report.baseline_voice_mean == 2 and report.candidate_voice_mean == 4
    assert report.baseline_prose_ok_rate == 0.0 and report.candidate_prose_ok_rate == 1.0
    assert report.baseline_rubric_mean == pytest.approx(4 / 6)  # voice and prose failed
    assert report.baseline_correctness_mean == 1.0 and report.candidate_correctness_mean == 1.0
    shifts = report.rubric_shifts
    assert shifts["voice"] == {"baseline_failed": 1, "candidate_failed": 0, "fixed": 1, "broke": 0}
    assert shifts["prose"]["fixed"] == 1 and shifts["questions"]["fixed"] == 0

    metrics = report.rubric_metrics()
    assert metrics["baseline_voice_mean"] == 2 and metrics["candidate_voice_mean"] == 4
    assert metrics["candidate_prose_ok_rate"] == 1.0 and metrics["baseline_correctness_mean"] == 1.0
    text = report.as_text()
    assert "voice (1-5 against your own mail" in text
    assert "mean voice_match" in text and "prose ok rate" in text
    assert "voice " in text.split("failures by dimension", 1)[1]
    data = json.loads(report.write_json(tmp_path / "r.json").read_text())
    assert data["summary"]["candidate_voice_mean"] == 4
    assert data["cases"][0]["baseline_rubric"]["voice_match"] == 2


def test_voice_means_are_none_without_a_rubric_or_for_old_records(conn, me):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    report = run(conn, fixed(FINAL))
    assert report.candidate_voice_mean is None and report.baseline_prose_ok_rate is None
    assert "mean voice_match" not in report.as_text()
    old = {"score": 0.75, "sendable": True, "failed": ["length"]}  # a rubric-v1 record
    report.cases[0].candidate_rubric = old
    assert report.candidate_voice_mean is None and report.candidate_prose_ok_rate is None
    assert report.candidate_correctness_mean == 0.75


def test_replay_voice_failures_drive_a_revision_only_when_voice_is_trusted(conn, me, monkeypatch):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")

    def draft_for(payload):
        return FINAL if "<revise>" in payload.user else "Thursday works."

    rubric = by_draft({"Thursday works.": OFF_VOICE})
    report = run(conn, ScriptedDraft(draft_for), rubric=rubric)
    assert report.revised == 0  # no calibration, no trust
    assert report.candidate_voice_mean == 2  # but replay always reports it

    monkeypatch.setenv("RELAY_VOICE_TRUST", "on")
    report = run(conn, ScriptedDraft(draft_for), rubric=by_draft({"Thursday works.": OFF_VOICE}))
    assert report.revised == 1 and report.cases[0].candidate_body == FINAL


# --- cost ---------------------------------------------------------------------------------


class MeteredDraft(ScriptedDraft):
    """Draft stub that books token usage like the real model does."""

    def __init__(self, body, name="claude-opus-5-5"):
        super().__init__(lambda _p: body)
        self.model_name = name

    def invoke(self, payload):
        LEDGER.record(self.model_name, SimpleNamespace(input_tokens=1000, output_tokens=200))
        return super().invoke(payload)


class MeteredJudge(StubJudge):
    def invoke(self, payload):
        LEDGER.record("claude-haiku-5-5", SimpleNamespace(input_tokens=500, output_tokens=50))
        return super().invoke(payload)


def test_report_carries_cost_split_per_case(conn, me):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    inbox_case(conn, me, body="Totally unrelated words here.", created=day(5))
    report = run(conn, MeteredDraft(FINAL), judge=MeteredJudge())

    usage = report.usage
    assert report.n == 2
    opus = (1000 * 4 + 200 * 20) / 1e6  # per draft call
    haiku = (500 * 0.10 + 50 * 0.50) / 1e6  # per judge call
    draft_calls = usage["models"]["claude-opus-5-5"]["calls"]
    judge_calls = usage["models"]["claude-haiku-5-5"]["calls"]
    assert draft_calls >= 2 and judge_calls >= 1
    assert usage["cost_drafter"] == pytest.approx(opus * draft_calls)
    assert usage["cost_judges"] == pytest.approx(haiku * judge_calls)
    assert usage["cost_total"] == pytest.approx(usage["cost_drafter"] + usage["cost_judges"])
    assert usage["cost_per_case"] == pytest.approx(usage["cost_total"] / 2)
    assert usage["drafter_calls_per_case"] == pytest.approx(draft_calls / 2)
    assert usage["drafter_tokens_in"] == 1000 * draft_calls
    assert usage["drafter_tokens_out"] == 200 * draft_calls
    assert usage["unknown_models"] == []

    assert report.to_dict()["cost"] == usage
    json.dumps(report.to_dict(), default=str)
    text = report.as_text()
    assert "cost (token usage priced per model)" in text
    assert f"claude-opus-5-5: {draft_calls} calls, {1000 * draft_calls} in" in text
    assert "judges (everything else)" in text and "per case: $" in text
    assert "unknown pricing" not in text
    assert report.cost_metrics()["cost_total"] == usage["cost_total"]


def test_cost_starts_from_zero_and_flags_unknown_models(conn, me):
    LEDGER.record("claude-sonnet-5-5", SimpleNamespace(input_tokens=9_000_000))  # earlier run
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    report = run(conn, MeteredDraft(FINAL, name="house-model"))
    usage = report.usage
    assert "claude-sonnet-5-5" not in usage["models"]  # the run starts a fresh ledger
    assert usage["cost_drafter"] is None and usage["unknown_models"] == ["house-model"]
    assert usage["drafter_tokens_in"] == 1000 * usage["models"]["house-model"]["calls"]
    assert "unknown pricing for house-model" in report.as_text()


def test_stub_models_that_record_nothing_give_a_zero_cost(conn, me):
    backfill_case(conn, me, draft_body="Hi Alice, sure.")
    report = run(conn, fixed(FINAL))
    assert report.usage["cost_total"] == 0 and report.usage["cost_per_case"] == 0
    assert "cost (token usage" not in report.as_text()


def test_empty_replay_has_no_cost_per_case(conn, me):
    report = run(conn, fixed(FINAL))
    assert report.usage["cost_per_case"] is None
    assert report.usage["drafter_calls_per_case"] is None


def test_cli_replay_records_cost_metrics_in_eval_runs(fresh_db, cli_env, monkeypatch):
    conn, _ = fresh_db

    def fake(c, **kw):
        report = rubric_report(kw["candidate"])
        report.usage = replay_mod.usage_summary(
            {
                "models": {
                    "claude-opus-5-5": {
                        "calls": 2, "input_tokens": 3000, "output_tokens": 400,
                        "cache_write_tokens": 0, "cache_read_tokens": 0, "cost": 0.02,
                    },
                    "claude-haiku-5-5": {
                        "calls": 2, "input_tokens": 900, "output_tokens": 90,
                        "cache_write_tokens": 0, "cache_read_tokens": 0, "cost": 0.001,
                    },
                },
                "total_cost": 0.021,
                "calls": 4,
                "unknown_models": [],
                "has_unknown": False,
            },
            "claude-opus-5-5",
            report.n,
        )  # fmt: skip
        return report

    monkeypatch.setattr(replay_mod, "replay", fake)
    result = runner.invoke(
        cli.app, ["replay", "--prompt-version", "draft-v10", "--effort", "high", "--model", "x"]
    )
    assert result.exit_code == 0, result.output
    assert "judges (everything else)" in result.output
    (metrics,) = conn.execute("select metrics from eval_runs where name = 'draft-v10'").fetchone()
    assert metrics["cost_total"] == pytest.approx(0.021)
    assert metrics["cost_per_case"] == pytest.approx(0.021)  # one case
    assert metrics["cost_drafter"] == pytest.approx(0.02)
    assert metrics["cost_judges"] == pytest.approx(0.001)
    assert metrics["drafter_tokens_in"] == 3000 and metrics["drafter_tokens_out"] == 400


@pytest.mark.parametrize("effort", ["high", "xhigh", "max"])
def test_cli_replay_accepts_the_higher_efforts(cli_env, effort):
    result = runner.invoke(cli.app, ["replay", "--prompt-version", "p", "--effort", effort])
    assert result.exit_code == 0, result.output
    assert cli_env[0]["candidate"].effort == effort


# --- precedents (draft-v11) ---------------------------------------------------------------


def _precedent(worked_out, tag="prec-1"):
    from uuid import uuid4

    from relay.drafting.precedents import Precedent

    return Precedent(
        tag=tag, decision_id=uuid4(), decided_at=day(0.5), org_label="Stuut",
        opportunity_label=None, situation_text="recruiter, reply", they_wrote="PREC-THEY-WROTE",
        agent_draft="a", atif_sent="s", change="style tone", outcome_text="they replied",
        worked=worked_out,
    )  # fmt: skip


class CitingDraft(ScriptedDraft):
    def __init__(self, cited):
        super().__init__(lambda _p: FINAL)
        self.cited = cited

    def invoke(self, payload):
        out = super().invoke(payload)
        return out.model_copy(update={"context_used": self.cited})


@pytest.fixture
def fake_precedents(monkeypatch):
    calls = []

    def fake(conn, thread_id, **kw):
        calls.append({"thread_id": thread_id, **kw})
        return [_precedent(True), _precedent(False, "prec-2")]

    monkeypatch.setattr(ctx, "precedents_for", fake)
    return calls


def test_replay_gives_the_drafter_precedents_cut_at_the_case_time(conn, me, fake_precedents):
    case = backfill_case(conn, me)
    fake_precedents.clear()  # building the stored case looked precedents up too
    draft = CitingDraft(["msg-1"])

    report = run(conn, draft, limit=5)

    (call,) = fake_precedents
    assert call["as_of"] == case.reply.sent_at - timedelta(seconds=1)  # the gather's cut-off
    assert "PREC-THEY-WROTE" in draft.payloads[0].user and 'tag="prec-2"' in draft.payloads[0].user
    (result,) = report.cases
    assert result.replay_trajectory["precedents"] != []
    assert result.trajectory_mismatch == []  # the stored draft predates the key
    assert "precedents" not in result.stored_trajectory


def test_precedents_off_leaves_the_block_empty_and_does_no_lookup(conn, me, fake_precedents):
    backfill_case(conn, me)
    fake_precedents.clear()
    draft = CitingDraft([])

    report = run(conn, draft, candidate=Candidate("draft-v11", precedents=False))

    assert fake_precedents == []
    user = draft.payloads[0].user
    assert "(none)\n</precedents>" in user and "PREC-THEY-WROTE" not in user
    assert report.cases[0].replay_trajectory["precedents"] == []
    assert "precedents off" in report.as_text()


def test_the_report_counts_drafts_citing_a_precedent_and_one_that_worked(conn, me, fake_precedents):
    for reply_day in (1, 2, 3, 4):
        backfill_case(conn, me, reply_day=reply_day)

    class PerCase(ScriptedDraft):
        queue = [["prec-1"], ["prec-2"], ["msg-1"], []]  # worked, did not work, other, none

        def __init__(self):
            super().__init__(lambda _p: FINAL)

        def invoke(self, payload):
            out = super().invoke(payload)
            return out.model_copy(update={"context_used": self.queue[len(self.payloads) - 1]})

    report = run(conn, PerCase(), limit=10)

    assert report.n == 4
    assert report.mean_precedents_shown == 2.0  # the fake lookup returns two
    assert report.precedent_copy_rate == 0.0
    assert report.precedent_citation_rate == 0.5
    assert report.worked_precedent_citation_rate == 0.25
    summary = report.to_dict()["summary"]
    assert summary["precedent_citation_rate"] == 0.5
    assert summary["mean_precedents_shown"] == 2.0 and summary["precedent_copy_rate"] == 0.0
    assert summary["worked_precedent_citation_rate"] == 0.25
    assert "drafts citing a precedent" in report.as_text()


def test_precedent_rates_are_none_without_cases(conn, me):
    report = run(conn, fixed(FINAL))
    assert report.precedent_citation_rate is None
    assert report.worked_precedent_citation_rate is None
    assert report.mean_precedents_shown is None and report.precedent_copy_rate is None


def test_a_draft_copying_a_shown_precedent_is_counted_not_revised(conn, me, monkeypatch):
    backfill_case(conn, me)
    copied = _precedent(True)
    copied = replace(copied, atif_sent="I can start the week of the fifteenth if that works.")
    monkeypatch.setattr(ctx, "precedents_for", lambda *a, **k: [copied])
    draft = fixed("Hi Alice,\n\nI can start the week of the fifteenth if that works.\n\nPat")

    report = run(conn, draft)

    assert len(draft.payloads) == 1  # no revision call
    (case,) = report.cases
    assert case.precedents_shown == 1 and case.candidate_precedent_copy > 0
    assert report.precedent_copy_rate == 1.0


def test_cli_replay_precedent_off_reaches_the_candidate_and_the_config(cli_env, fresh_db):
    conn, _ = fresh_db
    result = runner.invoke(
        cli.app, ["replay", "--prompt-version", "draft-v11", "--precedent", "off"]
    )
    assert result.exit_code == 0, result.output
    (call,) = cli_env
    assert call["candidate"].precedents is False
    (config,) = conn.execute("select config from eval_runs").fetchone()
    assert config["precedent"] == "off"
    (metrics,) = conn.execute("select metrics from eval_runs").fetchone()
    assert "precedent_citation_rate" in metrics


def test_cli_replay_precedent_defaults_to_on_and_rejects_other_values(cli_env, fresh_db):
    conn, _ = fresh_db
    result = runner.invoke(cli.app, ["replay", "--prompt-version", "draft-v11"])
    assert result.exit_code == 0, result.output
    assert cli_env[0]["candidate"].precedents is True
    (config,) = conn.execute("select config from eval_runs").fetchone()
    assert config["precedent"] == "on"

    bad = runner.invoke(cli.app, ["replay", "--prompt-version", "p", "--precedent", "maybe"])
    assert bad.exit_code == 2 and len(cli_env) == 1
