"""Drafting backfill: quoting, reply pairing, as_of isolation, labels, idempotency, CLI.

No test calls a real model: draft and judge models are stubs.
"""

from __future__ import annotations

from types import SimpleNamespace

import psycopg
import pytest
from typer.testing import CliRunner

from relay import repo
from relay.drafting import cli
from relay.drafting.backfill import backfill_drafts, find_pairs, similarity
from relay.drafting.judge import JUDGE_PROMPT_VERSION
from relay.drafting.model import DraftModelError
from relay.drafting.prompts import DraftOutput
from relay.drafting.quoting import strip_quoted
from relay.models import Account, Decision, Draft
from test_drafting_support import (
    FailingRubric,
    StubDraftModel,
    StubJudge,
    StubRubric,
    add_message,
    add_thread,
    day,
    draft_output,
    rubric_verdict,
)

runner = CliRunner()

NOW = day(30)
REAL_REPLY = "Booked the Orion room for Thursday at 3pm. See you there."
QUOTED_TAIL = (
    "\n\nOn Tue, Sep 11, 2026 at 10:15 AM Alice Smith <alice@example.test>\nwrote:\n"
    "> Can we sync on the plan?\n> Thanks, Alice"
)


# --- quoting ----------------------------------------------------------------------------


def test_strip_on_wrote_single_line():
    body = (
        "Sounds good, Thursday it is.\n\nBest,\nPat\n\n"
        "On Tue, Sep 2, 2026 at 10:15 AM Alice Smith <alice@example.test> wrote:\n"
        "> Can we move the sync to Thursday?\n>\n> Alice"
    )
    assert strip_quoted(body) == "Sounds good, Thursday it is.\n\nBest,\nPat"


def test_strip_on_wrote_wrapped_over_two_lines():
    body = (
        "Yes, send it over.\n\n"
        "On Wed, 3 Sep 2026 at 08:41, Alice Smith <alice.smith@example.test>\nwrote:\n"
        "> Do you want the deck?\n"
    )
    assert strip_quoted(body) == "Yes, send it over."


def test_strip_outlook_original_message_block():
    body = (
        "Approved.\r\n\r\n-----Original Message-----\r\nFrom: Alice\r\nSent: Monday\r\n"
        "To: Pat\r\nSubject: Budget\r\n\r\nPlease approve."
    )
    assert strip_quoted(body) == "Approved."


def test_strip_quote_lines_keeps_interleaved_answer():
    body = "> Are you free Thursday?\nYes, 3pm works.\n> And Friday?\nNot Friday."
    assert strip_quoted(body) == "Yes, 3pm works.\nNot Friday."


def test_strip_gmail_reaction_footer():
    body = "Pat reacted via Gmail\n\n<https://support.google.com/mail?p=reactions>"
    assert strip_quoted(body) == ""


def test_strip_signature_separator():
    body = "Thanks, will do.\n\n-- \nPat Doe\nFounder, Example Co\nhttps://example.test"
    assert strip_quoted(body) == "Thanks, will do."


def test_strip_leaves_plain_text_alone_and_handles_empty():
    assert strip_quoted("Just this.\n\nAnd that.") == "Just this.\n\nAnd that."
    assert strip_quoted("") == ""
    assert strip_quoted("On Monday I will be out. Call me.") == "On Monday I will be out. Call me."


def test_strip_quote_only_body_is_empty():
    assert strip_quoted("On Mon, Sep 1, 2026, Alice <a@example.test> wrote:\n> hi") == ""


# --- similarity -------------------------------------------------------------------------


def test_similarity_ignores_case_and_whitespace():
    assert similarity("Hello   World\n\nBye", "hello world bye") == 1.0
    assert similarity("totally different", "nothing alike here at all") < 0.5


# --- pairing and the full backfill ------------------------------------------------------


@pytest.fixture
def world(conn):
    """Account `me` with: thread A (M answered by O with a quoted tail, then a later inbound),
    thread B (reply is "Thanks!"), thread C (already backfilled), thread D (reply too late)."""
    me = repo.upsert_account(conn, Account(email="me@example.test", display_name="Pat Doe"))

    ta = add_thread(conn, me, "t-a", "Planning sync")
    a_m = add_message(conn, me, ta, "a-m", "inbound", day(10), "Can we sync on the plan?")
    a_o = add_message(conn, me, ta, "a-o", "outbound", day(11), REAL_REPLY + QUOTED_TAIL)
    a_late = add_message(conn, me, ta, "a-late", "inbound", day(12), "Actually, make it Friday.")

    tb = add_thread(conn, me, "t-b", "Quick one")
    b_m = add_message(conn, me, tb, "b-m", "inbound", day(8), "Got the invoice?")
    add_message(conn, me, tb, "b-o", "outbound", day(8.5), "Thanks!\n\n> Got the invoice?")

    tc = add_thread(conn, me, "t-c", "Already done")
    c_m = add_message(conn, me, tc, "c-m", "inbound", day(6), "Where are the notes from today?")
    add_message(conn, me, tc, "c-o", "outbound", day(7), "I will send the notes tomorrow morning.")
    old = repo.insert_draft(
        conn,
        Draft(thread_id=tc.id, trigger_message_id=c_m.id, kind="reply", body="old", model="x"),
    )
    repo.insert_decision(
        conn, Decision(draft_id=old.id, label="accept", final_body="old", source="backfill")
    )

    td = add_thread(conn, me, "t-d", "Too late")
    add_message(conn, me, td, "d-m", "inbound", day(1), "Any update on the contract?")
    add_message(conn, me, td, "d-o", "outbound", day(20), "Sorry for the delay, signed.")

    return SimpleNamespace(
        me=me, ta=ta, a_m=a_m, a_o=a_o, a_late=a_late, tb=tb, b_m=b_m, tc=tc, c_m=c_m, td=td
    )


def count(conn, table):
    return conn.execute(f"select count(*) from {table}").fetchone()[0]


def run(conn, draft=None, judge=None, rubric=None, **kw):
    return backfill_drafts(
        conn,
        "me@example.test",
        draft_model=draft or StubDraftModel(),
        judge_model=judge or StubJudge(),
        rubric_model=rubric,
        now=NOW,
        **kw,
    )


def test_find_pairs_uses_the_latest_inbound_before_the_reply(conn, world):
    pairs = find_pairs(conn, "me@example.test", now=NOW)
    # D's reply came 19 days after its inbound: outside the 14 day window, so no pair.
    assert [p.message_id for p in pairs] == [world.a_m.id, world.b_m.id, world.c_m.id]
    a = pairs[0]
    assert a.reply_id == world.a_o.id and a.backfilled is False
    assert pairs[2].backfilled is True


def test_find_pairs_ignores_drafts_reactions_and_superseded_inbounds(conn):
    me = repo.upsert_account(conn, Account(email="me@example.test"))
    t = add_thread(conn, me, "t-x", "Chain")
    add_message(conn, me, t, "x1", "inbound", day(1), "First question")
    x2 = add_message(conn, me, t, "x2", "inbound", day(2), "Second question")
    add_message(conn, me, t, "xd", "outbound", day(2.1), "half written", labels=["DRAFT"])
    add_message(conn, me, t, "xr", "outbound", day(2.2), "\U0001f44d")
    x_o = add_message(conn, me, t, "xo", "outbound", day(3), "Answering both questions here.")

    pairs = find_pairs(conn, "me@example.test", now=NOW)
    assert [(p.message_id, p.reply_id) for p in pairs] == [(x2.id, x_o.id)]


def test_find_pairs_since_days_and_unknown_account(conn, world):
    assert [p.message_id for p in find_pairs(conn, "me@example.test", since_days=20, now=NOW)] == [
        world.a_m.id
    ]  # cutoff is day 10: only A's reply (day 11) is newer
    with pytest.raises(ValueError, match="unknown account"):
        find_pairs(conn, "nobody@example.test", now=NOW)


def test_backfill_records_draft_and_decision_with_as_of_isolation(conn, world):
    draft, judge = StubDraftModel(), StubJudge()
    report = run(conn, draft, judge)

    row = conn.execute(
        "select id, trigger_message_id, kind, model, prompt_version, trajectory, "
        "predicted_decision from drafts where thread_id = %s",
        (world.ta.id,),
    ).fetchone()
    assert row[1] == world.a_m.id and row[2] == "reply"
    assert row[3] == "stub-draft-model" and row[4]
    assert row[6] == "edit"
    read = row[5]["messages_read"]
    assert read == [str(world.a_m.id)]  # neither the reply nor the later inbound is visible
    assert str(world.a_o.id) not in read and str(world.a_late.id) not in read
    assert "Friday" not in draft.calls[0].user  # the later inbound never reached the model

    d = conn.execute(
        "select label, final_body, edit_category, diff, feedback, source from decisions "
        "where draft_id = %s",
        (row[0],),
    ).fetchone()
    assert d[5] == "backfill"
    assert d[1] == REAL_REPLY  # quoted tail stripped
    assert d[0] == "edit" and d[2] == "missing_context"
    assert d[3] and d[3][0].startswith("---")
    assert d[4].startswith("backfill similarity=")
    assert len(judge.calls) == 1
    (stored,) = conn.execute(
        "select judge from decisions where draft_id = %s", (row[0],)
    ).fetchone()
    assert stored == {
        "category": "missing_context",
        "explanation": "The user added the meeting room.",
        "missing_items": ["meeting room"],
        "model": "stub-judge",
        "prompt_version": JUDGE_PROMPT_VERSION,
    }

    assert report.candidates == 3 and report.processed == 1
    assert report.errors == 0 and report.edits == 1 and report.accepts == 0
    assert report.edit_categories == {"missing_context": 1}
    assert report.skipped_reasons == {"reply too short": 1, "already backfilled": 1}


def test_identical_draft_is_labelled_accept(conn, world):
    same = DraftOutput(
        body=REAL_REPLY.upper().replace("THURSDAY", "Thursday"),  # case differences only
        rationale="r",
        context_used=["msg-1"],
        predicted_decision="accept",
        prediction_confidence=0.95,
    )
    judge = StubJudge()
    report = run(conn, StubDraftModel([same]), judge)

    d = conn.execute(
        "select d.label, d.edit_category, d.diff, d.final_body from decisions d "
        "join drafts dr on dr.id = d.draft_id where dr.thread_id = %s",
        (world.ta.id,),
    ).fetchone()
    assert d[0] == "accept" and d[1] is None and d[2] is None and d[3] == REAL_REPLY
    assert judge.calls == []  # an accept never reaches the judge
    assert conn.execute(
        "select d.judge from decisions d join drafts dr on dr.id = d.draft_id "
        "where dr.thread_id = %s",
        (world.ta.id,),
    ).fetchone() == (None,)
    assert report.accepts == 1 and report.edits == 0
    assert report.prediction_accuracy == 1.0


def test_different_draft_is_labelled_edit_with_judge_category(conn, world):
    report = run(conn, judge=StubJudge("style_tone", []))
    d = conn.execute(
        "select d.label, d.edit_category from decisions d "
        "join drafts dr on dr.id = d.draft_id where dr.thread_id = %s",
        (world.ta.id,),
    ).fetchone()
    assert d == ("edit", "style_tone")
    assert report.edit_categories == {"style_tone": 1}
    assert report.prediction_accuracy == 1.0  # the stub predicts "edit", judged style_tone


def test_dry_run_inserts_nothing_but_reports(conn, world):
    drafts_before, decisions_before = count(conn, "drafts"), count(conn, "decisions")
    draft = StubDraftModel()
    report = run(conn, draft, dry_run=True)

    assert (count(conn, "drafts"), count(conn, "decisions")) == (drafts_before, decisions_before)
    assert len(draft.calls) == 1
    assert report.dry_run and report.processed == 1 and report.edits == 1
    assert "dry run" in report.as_text()


def test_second_run_is_idempotent(conn, world):
    first = run(conn)
    drafts_after_first = count(conn, "drafts")
    draft = StubDraftModel()
    second = run(conn, draft)

    assert first.processed == 1 and second.processed == 0
    assert draft.calls == []
    assert count(conn, "drafts") == drafts_after_first
    assert second.skipped_reasons == {"already backfilled": 2, "reply too short": 1}


def test_model_error_is_counted_and_nothing_is_written(conn, world):
    class Failing:
        model_name = "failing"

        def invoke(self, payload):
            raise DraftModelError("no structured output")

    drafts_before = count(conn, "drafts")
    report = run(conn, Failing())
    assert report.errors == 1 and report.processed == 0
    assert count(conn, "drafts") == drafts_before


def test_judge_error_is_counted_and_nothing_is_written(conn, world):
    class FailingJudge:
        model_name = "failing-judge"

        def invoke(self, payload):
            raise DraftModelError("judge refused")

    drafts_before = count(conn, "drafts")
    report = run(conn, judge=FailingJudge())
    assert report.errors == 1 and report.processed == 0
    assert count(conn, "drafts") == drafts_before


def test_limit_caps_model_calls_and_a_rerun_continues_with_older_mail(conn, world):
    ta2 = add_thread(conn, world.me, "t-a2", "Second thread")
    add_message(conn, world.me, ta2, "a2-m", "inbound", day(4), "Can you review the draft?")
    add_message(conn, world.me, ta2, "a2-o", "outbound", day(5), "Reviewed, see the doc.")

    draft = StubDraftModel()
    first = run(conn, draft, limit=1)
    assert first.processed == 1 and len(draft.calls) == 1
    second = run(conn, draft, limit=1)
    assert second.processed == 1  # picks up the older thread; the newer one is skipped
    assert count(conn, "decisions") == 3  # thread C's pre-existing row plus two new ones


def test_report_numbers_and_text(conn, world):
    ta2 = add_thread(conn, world.me, "t-a2", "Second thread")
    add_message(conn, world.me, ta2, "a2-m", "inbound", day(4), "Can you review the draft?")
    add_message(conn, world.me, ta2, "a2-o", "outbound", day(5), "Reviewed, see the doc.")

    outputs = [  # newest pair first: A (identical draft), then the second thread (unrelated)
        DraftOutput(
            body=REAL_REPLY, rationale="r", context_used=[], predicted_decision="accept",
            prediction_confidence=1.2,
        ),
        DraftOutput(
            body="Hello there, a very different answer.", rationale="r", context_used=[],
            predicted_decision="rewrite", prediction_confidence=0.4,
        ),
    ]  # fmt: skip
    report = run(conn, StubDraftModel(outputs), StubJudge("style_tone", []))

    assert report.candidates == 4 and report.processed == 2
    assert report.accepts == 1 and report.edits == 1
    assert report.edit_categories == {"style_tone": 1}
    assert len(report.similarities) == 2 and max(report.similarities) == 1.0
    assert report.mean_similarity == pytest.approx(sum(report.similarities) / 2)
    assert report.median_similarity == pytest.approx(report.mean_similarity)
    # accept predicted + accept labelled is right; rewrite predicted but judged style_tone is wrong
    assert report.prediction_accuracy == 0.5
    confidence = conn.execute(
        "select prediction_confidence from drafts where thread_id = %s", (world.ta.id,)
    ).fetchone()[0]
    assert float(confidence) == 1.0  # clamped, as in the live graph

    text = report.as_text()
    for needle in ("candidates: 4", "processed:  2", "reply too short: 1", "style_tone: 1",
                   "prediction accuracy: 0.50"):  # fmt: skip
        assert needle in text


# --- rubric -----------------------------------------------------------------------------


def second_thread(conn, world):
    ta2 = add_thread(conn, world.me, "t-a2", "Second thread")
    add_message(conn, world.me, ta2, "a2-m", "inbound", day(4), "Can you review the draft?")
    add_message(conn, world.me, ta2, "a2-o", "outbound", day(5), "Reviewed, see the doc.")
    return ta2


def test_rubric_is_off_by_default_and_leaves_the_trajectory_alone(conn, world):
    report = run(conn)
    (traj,) = conn.execute(
        "select trajectory from drafts where thread_id = %s", (world.ta.id,)
    ).fetchone()
    assert "rubric" not in traj
    assert report.sendable_rate is None and report.mean_rubric_score is None
    assert "rubric (" not in report.as_text()


def test_rubric_verdict_is_stored_in_the_draft_trajectory(conn, world):
    rubric = StubRubric(lambda _p: rubric_verdict(unsupported_commitments=["Thursday 3pm"]))
    report = run(conn, rubric=rubric)

    (traj,) = conn.execute(
        "select trajectory from drafts where thread_id = %s", (world.ta.id,)
    ).fetchone()
    stored = traj["rubric"]
    assert stored["unsupported_commitments"] == ["Thursday 3pm"]
    assert stored["failed"] == ["commitments"] and stored["score"] == pytest.approx(5 / 6)
    assert stored["correctness_score"] == 0.75 and stored["voice_match"] == 5
    assert stored["sendable"] is True and stored["model"] == "stub-rubric"
    assert stored["prompt_version"] == "rubric-v3" and stored["band"] is None
    assert traj["backfill"] is True and traj["messages_read"]  # the rest is untouched
    # the flagged commitment triggers one revision; the stored rubric is rubric_after
    assert len(rubric.calls) == 2 and report.revised == 1
    assert traj["self_check"]["revised"] is True
    assert traj["self_check"]["rubric_before"]["unsupported_commitments"] == ["Thursday 3pm"]
    assert traj["self_check"]["rubric_after"] == stored
    assert traj["self_check"]["violations_after"] == ["unsupported commitment: Thursday 3pm"]
    for payload in rubric.calls:
        assert "Can we sync on the plan?" in payload.user  # judged against the inbound
        assert REAL_REPLY not in payload.user  # never sees the human's reply
    assert report.processed == 1 and report.errors == 0


def test_rubric_rates_and_dimension_counts_in_the_report(conn, world):
    second_thread(conn, world)
    verdicts = [
        rubric_verdict(),
        rubric_verdict(
            questions_addressed=False, length_ok=False, sendable=False,
            unsupported_claims=["a price"],
        ),
    ]  # fmt: skip
    verdicts.append(verdicts[1])  # the second draft fails, is revised, and fails again
    queue = iter(verdicts)
    rubric = StubRubric(lambda _p: next(queue))
    report = run(conn, rubric=rubric)

    assert report.processed == 2 and report.revised == 1
    assert report.sendable_rate == 0.5
    assert report.mean_rubric_score == pytest.approx((1.0 + 0.5) / 2)
    assert report.rubric_failures == {
        "questions": 1, "claims": 1, "commitments": 0, "length": 1, "voice": 0, "prose": 0,
    }  # fmt: skip
    text = report.as_text()
    assert "sendable 0.50, mean score 0.75" in text
    assert "questions 1, claims 1, commitments 0, length 1" in text
    assert "similarity mean" in text  # the difflib numbers are still there


def test_rubric_error_counts_but_keeps_the_decision_row(conn, world):
    report = run(conn, rubric=FailingRubric())
    assert report.errors == 1 and report.processed == 1
    assert count(conn, "decisions") == 2  # thread C's old row plus this one
    (traj,) = conn.execute(
        "select trajectory from drafts where thread_id = %s", (world.ta.id,)
    ).fetchone()
    assert "rubric" not in traj
    assert report.sendable_rate is None


def test_rubric_runs_on_dry_run_but_writes_nothing(conn, world):
    drafts = count(conn, "drafts")
    rubric = StubRubric()
    report = run(conn, rubric=rubric, dry_run=True)
    assert count(conn, "drafts") == drafts and len(rubric.calls) == 1
    assert report.sendable_rate == 1.0 and report.revised == 0


# --- self-check ---------------------------------------------------------------------------

FILLER_BODY = "Hope things are going well. " + REAL_REPLY


def test_revised_drafts_are_counted_stored_and_compared_after_revision(conn, world):
    second_thread(conn, world)
    # newest pair first: A drafts a filler then its revision; the second thread is clean
    outputs = [
        draft_output(FILLER_BODY),
        draft_output(REAL_REPLY),
        draft_output("Reviewed, see the doc."),
    ]
    draft = StubDraftModel(outputs)
    report = run(conn, draft)

    assert report.processed == 2 and report.revised == 1 and len(draft.calls) == 3
    assert "revised:    1" in report.as_text()
    body, traj = conn.execute(
        "select body, trajectory from drafts where thread_id = %s", (world.ta.id,)
    ).fetchone()
    assert body == REAL_REPLY  # the stored draft is the revised one
    assert traj["self_check"]["revised"] is True
    assert traj["self_check"]["violations_before"] == [
        'filler phrase the style profile forbids: "hope things are going well"'
    ]
    assert traj["self_check"]["violations_after"] == []
    assert "rubric" not in traj  # no rubric model: deterministic checks only
    assert report.similarities[0] == 1.0  # compared after revision, not the filler draft
    _, clean = conn.execute(
        "select body, trajectory from drafts where thread_id = (select id from threads "
        "where provider_thread_id = 't-a2')"
    ).fetchone()
    assert clean["self_check"]["revised"] is False


def test_a_rubric_failure_that_survives_revision_is_still_the_stored_verdict(conn, world):
    rubric = StubRubric(lambda _p: rubric_verdict(unsupported_claims=["a price"], sendable=False))
    report = run(conn, rubric=rubric)
    assert report.revised == 1 and report.rubric_failures["claims"] == 1
    (traj,) = conn.execute(
        "select trajectory from drafts where thread_id = %s", (world.ta.id,)
    ).fetchone()
    assert traj["rubric"] == traj["self_check"]["rubric_after"]
    assert traj["self_check"]["violations_after"] == ["unsupported claim: a price"]


def test_revision_failure_keeps_the_pair(conn, world):
    class FlakyRevision(StubDraftModel):
        def invoke(self, payload):
            if "<revise>" in payload.user:
                raise DraftModelError("api down")
            return super().invoke(payload)

    report = run(conn, FlakyRevision([draft_output(FILLER_BODY)]))
    assert report.processed == 1 and report.errors == 0 and report.revised == 0
    (traj,) = conn.execute(
        "select trajectory from drafts where thread_id = %s", (world.ta.id,)
    ).fetchone()
    assert traj["self_check"]["revision_error"] == "api down"


# --- CLI --------------------------------------------------------------------------------


def test_backfill_help_warns_about_cost():
    result = runner.invoke(cli.app, ["backfill", "--help"])
    assert result.exit_code == 0
    flat = " ".join(result.output.split())
    assert "Sonnet once per pair" in flat and "costs API credits" in flat
    assert "--dry-run" in flat and "--since-days" in flat and "--limit" in flat


def test_backfill_command_runs_with_stub_models(conn, fresh_db, world, monkeypatch):
    _, url = fresh_db
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    real = cli.backfill_drafts
    monkeypatch.setattr(
        cli,
        "backfill_drafts",
        lambda c, email, **kw: real(
            c,
            email,
            draft_model=StubDraftModel(),
            judge_model=StubJudge(),
            now=NOW,
            **{**kw, "rubric_model": StubRubric()},
        ),  # fmt: skip,
    )
    result = runner.invoke(
        cli.app, ["backfill", "--email", "me@example.test", "--limit", "5", "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert "Drafting backfill (dry run" in result.output and "processed:  1" in result.output
    assert "rubric (1 drafts judged" in result.output

    missing = runner.invoke(cli.app, ["backfill", "--email", "nobody@example.test"])
    assert missing.exit_code == 1


def test_backfill_command_builds_the_rubric_model_unless_no_rubric(fresh_db, monkeypatch):
    from relay.drafting.backfill import BackfillReport
    from relay.drafting.rubric import AnthropicRubricModel

    _, url = fresh_db
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    seen: list = []

    def fake(c, email, **kw):
        seen.append(kw["rubric_model"])
        return BackfillReport()

    monkeypatch.setattr(cli, "backfill_drafts", fake)
    assert runner.invoke(cli.app, ["backfill", "--email", "me@example.test"]).exit_code == 0
    assert (
        runner.invoke(cli.app, ["backfill", "--email", "me@example.test", "--no-rubric"]).exit_code
        == 0
    )
    assert isinstance(seen[0], AnthropicRubricModel) and seen[1] is None
