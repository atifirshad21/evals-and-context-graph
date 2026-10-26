"""The drafter asks instead of guessing, and its prediction is anchored on base rates.

Covers: the `questions` output field, base-rate computation, the interrupt / CLI surface,
trajectory logging, the forced `rewrite` prediction, and the `asked` stats in the backfill
and replay reports. No test calls a real model: every model is a stub.
"""

from __future__ import annotations

from datetime import timedelta

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from typer.testing import CliRunner

from relay import repo
from relay.drafting import cli
from relay.drafting.backfill import BackfillReport, backfill_drafts
from relay.drafting.calibration import (
    MIN_DECISIONS,
    BaseRates,
    compute_base_rates,
    neutral_prior,
)
from relay.drafting.context import gather
from relay.drafting.gaps import GAP_TAXONOMY
from relay.drafting.graph import (
    QUESTIONS_HEADER,
    build_graph,
    build_interrupt,
    split_questions,
)
from relay.drafting.prompts import (
    SYSTEM_PROMPT,
    DraftOutput,
    build_payload,
    normalize_output,
)
from relay.evals.replay import Candidate, replay
from relay.models import Account, Decision, Draft
from test_drafting_support import (
    StubDraftModel,
    StubGmail,
    StubGmailDelete,
    StubJudge,
    add_message,
    add_thread,
    day,
    seed_world,
)
from test_evals_replay import backfill_case

runner = CliRunner()

QUESTIONS = ["Which days next week are you free for a call?", "Do you want the Orion room?"]


def asking(**kw) -> DraftOutput:
    fields = {
        "body": "Hi Alice,\n\nI am free [your availability].\n\nMe",
        "rationale": "Agent's note. Left [your availability] for the user.",
        "context_used": ["msg-3"],
        "predicted_decision": "edit",
        "prediction_confidence": 0.8,
        "questions": QUESTIONS,
    }
    return DraftOutput(**{**fields, **kw})


def plain(**kw) -> DraftOutput:
    fields = {"body": "Hi Alice,\n\nThursday works.\n\nMe", "questions": []}
    return asking(**{**fields, **kw})


# --- output model, prompt, normalisation ----------------------------------------------


def test_questions_default_to_empty():
    out = DraftOutput(
        body="b", rationale="r", context_used=[], predicted_decision="edit",
        prediction_confidence=0.5,
    )  # fmt: skip
    assert out.questions == []
    assert DraftOutput.model_validate(out.model_dump()).questions == []


def test_system_prompt_teaches_asking_and_names_the_gap_kinds():
    for needle in ("`questions`", "[your availability]", "<base_rates>", '"rewrite"'):
        assert needle in SYSTEM_PROMPT, needle
    for cat in GAP_TAXONOMY:
        if cat.kind in ("user_only", "retrievable"):
            assert f"{cat.id}: {cat.description}" in SYSTEM_PROMPT
    assert "{" not in SYSTEM_PROMPT  # every template field was filled


def test_normalize_output_forces_rewrite_and_cleans_questions():
    out = normalize_output(
        asking(
            predicted_decision="accept",
            prediction_confidence=1.7,
            questions=["  Are you free Friday? ", "", "   "],
        )
    )
    assert out.questions == ["Are you free Friday?"]
    assert out.predicted_decision == "rewrite"
    assert out.prediction_confidence == 1.0
    # no questions: the model's own prediction stands
    assert normalize_output(plain(predicted_decision="accept")).predicted_decision == "accept"
    assert normalize_output(asking(questions=["", " "])).predicted_decision == "edit"


def test_payload_carries_base_rates_and_the_answered_questions(conn):
    w = seed_world(conn)
    bundle = gather(conn, w.thread.id)
    assert "<base_rates>" not in build_payload(bundle, "reply").user

    rates = BaseRates(accept=0.0, style_tone=0.2, missing_context=0.8, n=40)
    p = build_payload(bundle, "reply", base_rates=rates)
    assert (
        "<base_rates>\nHistorically for this user: accept 0%, edit for style 20%, "
        "rewrite for missing context 80% (from 40 decisions in the last 90 days).\n</base_rates>"
    ) in p.user

    p = build_payload(
        bundle, "reply", "Thursday and Friday", previous_body="old", previous_questions=QUESTIONS
    )
    assert "<questions_you_asked>" in p.user and QUESTIONS[0] in p.user
    assert "Thursday and Friday" in p.user
    assert "<questions_you_asked>" not in build_payload(bundle, "reply", "x").user


# --- base rates -----------------------------------------------------------------------


@pytest.fixture
def acct(conn):
    me = repo.upsert_account(conn, Account(email="rates@example.test"))
    return me, add_thread(conn, me, "t-rates", "Rates")


def decide(conn, thread, label, category=None, created=None, source="inbox"):
    d = repo.insert_draft(conn, Draft(thread_id=thread.id, kind="reply", body="b"))
    repo.insert_decision(
        conn,
        Decision(
            draft_id=d.id,
            label=label,
            final_body="f",
            edit_category=category,
            created_at=created,
            source=source,
        ),
    )


NOW = day(100)


def test_base_rates_from_seeded_decisions(conn, acct):
    me, thread = acct
    recent = NOW - timedelta(days=5)
    for label, category, n in [
        ("accept", None, 3),
        ("edit", "style_tone", 3),
        ("edit", "missing_context", 6),
        ("respond", None, 4),  # not an outcome of the text
        ("ignore", None, 2),
        ("edit", None, 2),  # no verdict: left out
    ]:
        for _ in range(n):
            decide(conn, thread, label, category, recent)
    for _ in range(20):  # outside the 90 day window
        decide(conn, thread, "accept", None, NOW - timedelta(days=120))
    other = repo.upsert_account(conn, Account(email="other@example.test"))
    for _ in range(15):  # another account's decisions
        decide(conn, add_thread(conn, other, "t-o", "O"), "accept", None, recent)

    rates = compute_base_rates(conn, me.id, now=NOW)
    assert rates.n == 12 and not rates.is_prior
    assert (rates.accept, rates.style_tone, rates.missing_context) == pytest.approx(
        (0.25, 0.25, 0.5)
    )
    assert rates.as_dict()["n"] == 12 and rates.as_dict()["window_days"] == 90
    assert rates.source_counts == {"inbox": 12, "backfill": 0}
    assert rates.as_dict()["source_counts"] == {"inbox": 12, "backfill": 0}
    assert rates.line() == (
        "Historically for this user: accept 25%, edit for style 25%, "
        "rewrite for missing context 50% (from 12 decisions in the last 90 days)."
    )


def test_base_rates_fall_back_to_a_neutral_prior_when_history_is_thin(conn, acct):
    me, thread = acct
    assert compute_base_rates(conn, me.id, now=NOW) == neutral_prior(0)
    for _ in range(MIN_DECISIONS - 1):
        decide(conn, thread, "edit", "missing_context", NOW - timedelta(days=1))
    rates = compute_base_rates(conn, me.id, now=NOW)
    # nine all-missing-context decisions are too few to trust, so the prior is used
    assert rates.is_prior and rates.n == MIN_DECISIONS - 1
    assert rates.source_counts == {"inbox": MIN_DECISIONS - 1, "backfill": 0}
    assert rates.accept == rates.style_tone == rates.missing_context == pytest.approx(1 / 3)
    assert "neutral prior: accept 33%, edit for style 33%, rewrite for missing context 33%" in (
        rates.line()
    )
    decide(conn, thread, "accept", None, NOW - timedelta(days=1))  # the 10th decision
    assert not compute_base_rates(conn, me.id, now=NOW).is_prior


def test_backfill_only_history_gives_the_neutral_prior(conn, acct):
    me, thread = acct
    for _ in range(50):  # backfill can only ever produce edits
        decide(conn, thread, "edit", "missing_context", NOW - timedelta(days=1), "backfill")
    rates = compute_base_rates(conn, me.id, now=NOW)
    assert rates.is_prior and rates.n == 0
    assert rates.accept == rates.style_tone == rates.missing_context == pytest.approx(1 / 3)
    assert rates.source_counts == {"inbox": 0, "backfill": 50}
    assert "accept 33%" in rates.line()


def test_mixed_history_counts_only_inbox_decisions(conn, acct):
    me, thread = acct
    recent = NOW - timedelta(days=2)
    for _ in range(50):
        decide(conn, thread, "edit", "missing_context", recent, "backfill")
    for label, category, n in [
        ("accept", None, 4),
        ("edit", "style_tone", 4),
        ("edit", "missing_context", 4),
    ]:
        for _ in range(n):
            decide(conn, thread, label, category, recent)
    rates = compute_base_rates(conn, me.id, now=NOW)
    assert not rates.is_prior and rates.n == 12
    assert (rates.accept, rates.style_tone, rates.missing_context) == pytest.approx(
        (1 / 3, 1 / 3, 1 / 3)
    )
    assert rates.source_counts == {"inbox": 12, "backfill": 50}
    # too few inbox decisions: backfill must not fill the gap
    other = repo.upsert_account(conn, Account(email="few@example.test"))
    t2 = add_thread(conn, other, "t-few", "Few")
    for _ in range(MIN_DECISIONS - 1):
        decide(conn, t2, "accept", None, recent)
    for _ in range(30):
        decide(conn, t2, "edit", "style_tone", recent, "backfill")
    few = compute_base_rates(conn, other.id, now=NOW)
    assert few.is_prior and few.n == MIN_DECISIONS - 1
    assert few.source_counts == {"inbox": MIN_DECISIONS - 1, "backfill": 30}


# --- the graph --------------------------------------------------------------------------


def make(conn, *outputs, ask_first=None):
    draft = StubDraftModel(list(outputs))
    graph = build_graph(conn, draft, StubJudge(), StubGmail(), checkpointer=InMemorySaver(),
                          delete_gmail_draft=StubGmailDelete(), ask_first=ask_first)  # fmt: skip
    return graph, draft


def start(graph, thread_id, name="q-1"):
    config = {"configurable": {"thread_id": name}}
    return config, graph.invoke({"thread_id": thread_id, "kind": "reply"}, config)


def drafts_trajectories(conn, thread_id):
    return [
        r[0]
        for r in conn.execute(
            "select trajectory from drafts where thread_id = %s order by created_at, id",
            (thread_id,),
        ).fetchall()
    ]


def test_interrupt_lists_the_questions_first_and_keeps_respond_open(conn):
    w = seed_world(conn)
    graph, _ = make(conn, asking(), ask_first=False)  # the pre-ask-first layout
    _, result = start(graph, w.thread.id)
    p = result["__interrupt__"][0].value

    desc = p["description"]
    assert desc.startswith(QUESTIONS_HEADER + "\n- " + QUESTIONS[0] + "\n- " + QUESTIONS[1])
    assert desc.index(QUESTIONS_HEADER) < desc.index("Agent's note")
    assert "Choose respond" in desc
    assert p["config"]["allow_respond"] is True
    listed, rest = split_questions(desc)
    assert listed == QUESTIONS and "Agent's note" in rest


def test_interrupt_without_questions_is_unchanged(conn):
    w = seed_world(conn)
    graph, _ = make(conn, plain())
    _, result = start(graph, w.thread.id)
    desc = result["__interrupt__"][0].value["description"]
    assert QUESTIONS_HEADER not in desc and "Choose respond" not in desc
    assert split_questions(desc) == ([], desc)


def test_last_round_does_not_point_at_a_respond_that_is_gone(conn):
    w = seed_world(conn)
    state = {
        "bundle": gather(conn, w.thread.id).to_state(),
        "draft": asking().model_dump(),
        "kind": "reply",
        "round": 3,
    }
    p = build_interrupt(state)
    assert p["config"]["allow_respond"] is False
    assert p["description"].startswith(QUESTIONS_HEADER)
    assert "Choose respond" not in p["description"]


def test_trajectory_stores_questions_and_the_base_rates_used(conn):
    w = seed_world(conn)
    graph, draft = make(conn, asking())
    start(graph, w.thread.id)

    (traj,) = drafts_trajectories(conn, w.thread.id)
    assert traj["questions"] == QUESTIONS
    rates = traj["base_rates"]
    assert rates["is_prior"] is True and rates["window_days"] == 90
    assert "neutral prior" in draft.calls[0].user  # the model was shown the same line


def test_trajectory_base_rates_reflect_the_decision_log(conn):
    w = seed_world(conn)
    other = add_thread(conn, w.me, "t-hist", "History")
    for i in range(12):
        decide(conn, other, "accept" if i < 3 else "edit", None if i < 3 else "missing_context")
    graph, draft = make(conn, plain())
    start(graph, w.thread.id)
    (traj,) = drafts_trajectories(conn, w.thread.id)
    assert traj["base_rates"]["n"] == 12 and traj["base_rates"]["is_prior"] is False
    assert traj["base_rates"]["accept"] == pytest.approx(0.25)
    assert traj["base_rates"]["source_counts"] == {"inbox": 12, "backfill": 0}
    assert traj["questions"] == []
    assert "Historically for this user: accept 25%" in draft.calls[0].user


def test_prediction_is_forced_to_rewrite_when_the_model_asks(conn):
    w = seed_world(conn)
    graph, _ = make(conn, asking(predicted_decision="accept", prediction_confidence=0.95))
    _, result = start(graph, w.thread.id)
    assert result["draft"]["predicted_decision"] == "rewrite"
    ((predicted,),) = conn.execute(
        "select predicted_decision from drafts where thread_id = %s", (w.thread.id,)
    ).fetchall()
    assert predicted == "rewrite"
    # no questions: whatever the model predicted is kept
    graph2, _ = make(conn, plain(predicted_decision="accept"))
    _, result2 = start(graph2, w.thread.id, name="q-2")
    assert result2["draft"]["predicted_decision"] == "accept"


def test_respond_is_the_answer_and_feeds_the_redraft(conn):
    w = seed_world(conn)
    graph, draft = make(conn, asking(), plain())
    config, result = start(graph, w.thread.id)
    result = graph.invoke(
        Command(resume=[{"type": "response", "args": "Free Tuesday and Wednesday"}]), config
    )

    second = draft.calls[1].user
    assert "Free Tuesday and Wednesday" in second
    assert "<questions_you_asked>" in second and QUESTIONS[0] in second
    assert "<previous_draft>" in second and "[your availability]" in second
    # the redraft has nothing left to ask
    assert QUESTIONS_HEADER not in result["__interrupt__"][0].value["description"]
    first, second_traj = drafts_trajectories(conn, w.thread.id)
    assert first["questions"] == QUESTIONS
    assert second_traj["questions"] == [] and second_traj["round"] == 2


# --- the terminal --------------------------------------------------------------------


@pytest.fixture
def wired(conn, fresh_db, monkeypatch):
    _, url = fresh_db
    w = seed_world(conn)
    draft = StubDraftModel([asking(), plain()])
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    monkeypatch.setattr(
        cli,
        "_make_graph",
        lambda c: build_graph(
            c,
            draft,
            StubJudge(),
            StubGmail(),
            checkpointer=InMemorySaver(),
            delete_gmail_draft=StubGmailDelete(),
        ),  # fmt: skip,
    )
    monkeypatch.delenv("VISUAL", raising=False)
    monkeypatch.delenv("EDITOR", raising=False)
    return w, draft


def test_cli_prints_the_questions_above_the_draft_and_the_answer_redrafts(conn, wired):
    w, draft = wired
    result = runner.invoke(
        cli.app,
        ["run", "--thread-id", str(w.thread.id), "--no-gmail"],
        input="r\nFree Tuesday\na\n",
    )
    assert result.exit_code == 0, result.output
    out = result.output
    assert out.index(QUESTIONS_HEADER) < out.index("To:      alice@example.test")
    assert out.count(QUESTIONS_HEADER) == 1  # the second draft asks nothing
    assert f"  - {QUESTIONS[0]}" in out and f"  - {QUESTIONS[1]}" in out
    assert "Your answers" in out  # the respond prompt is worded as an answer
    assert "Free Tuesday" in draft.calls[1].user
    labels = conn.execute(
        "select label from decisions where draft_id <> %s order by created_at, id",
        (w.past_draft.id,),
    ).fetchall()
    assert labels == [("respond",), ("accept",)]


def test_cli_without_questions_prints_no_questions_block(conn, wired, monkeypatch):
    w, _ = wired
    monkeypatch.setattr(
        cli,
        "_make_graph",
        lambda c: build_graph(
            c,
            StubDraftModel(),
            StubJudge(),
            StubGmail(),
            checkpointer=InMemorySaver(),
            delete_gmail_draft=StubGmailDelete(),
        ),
    )
    result = runner.invoke(
        cli.app, ["run", "--thread-id", str(w.thread.id), "--no-gmail"], input="a\n"
    )
    assert result.exit_code == 0, result.output
    assert QUESTIONS_HEADER not in result.output
    assert "Your answers" not in result.output


# --- backfill and replay: asking is scored like any other draft -------------------------


def test_backfill_reports_asked_and_unasked_similarity(conn):
    me = repo.upsert_account(conn, Account(email="me@example.test", display_name="Pat Doe"))
    for i in range(3):
        t = add_thread(conn, me, f"t-{i}", f"Thread {i}")
        add_message(conn, me, t, f"m-{i}", "inbound", day(10 + i), "Can we sync on the plan?")
        add_message(conn, me, t, f"o-{i}", "outbound", day(10.5 + i), "Booked the Orion room.")
    exact = plain(body="Booked the Orion room.", predicted_decision="accept")
    # outputs are served per call; pairs come newest first (threads 2, 1, 0)
    draft = StubDraftModel([asking(), exact, asking(predicted_decision="accept")])
    report = backfill_drafts(
        conn, "me@example.test", draft_model=draft, judge_model=StubJudge(), now=day(30)
    )

    assert report.processed == 3 and report.asked == 2
    assert len(report.asked_similarities) == 2 and report.unasked_similarities == [1.0]
    assert report.mean_similarity_not_asked == 1.0
    assert report.mean_similarity_asked == pytest.approx(sum(report.asked_similarities) / 2)
    assert report.mean_similarity_asked < 0.9  # asking costs similarity, no special treatment
    assert report.accepts == 1 and report.edits == 2
    # predictions of drafts that asked were forced to rewrite before they were tallied
    assert report.predictions["rewrite"][0] == 2
    text = report.as_text()
    assert "asked questions: 2 of 3" in text and "not asked 1.00" in text
    # questions and the base rates reach the log
    trajectories = [
        r[0] for r in conn.execute("select trajectory from drafts order by created_at").fetchall()
    ]
    assert sorted(len(t["questions"]) for t in trajectories) == [0, 2, 2]
    assert all(t["base_rates"]["is_prior"] for t in trajectories)
    predicted = conn.execute("select predicted_decision from drafts").fetchall()
    assert sorted(p[0] for p in predicted) == ["accept", "rewrite", "rewrite"]


def test_empty_backfill_report_has_no_asked_stats():
    report = BackfillReport()
    assert report.asked == 0
    assert report.mean_similarity_asked is None and report.mean_similarity_not_asked is None
    assert "asked questions: 0 of 0" in report.as_text()


class ByThread:
    """Draft stub that answers by subject line in the payload."""

    model_name = "stub-candidate"

    def __init__(self, outputs: dict[str, DraftOutput]):
        self.outputs = outputs

    def invoke(self, payload):
        return next(
            out
            for subject, out in self.outputs.items()
            if f"thread subject: {subject}" in payload.user
        )


def test_replay_reports_asked_for_candidate_and_baseline(conn):
    me = repo.upsert_account(conn, Account(email="me@example.test", display_name="Pat Doe"))
    final = "Booked the Orion room for Thursday at 3pm. See you there."
    backfill_case(conn, me, subject="Old draft", reply_day=1.0)  # no questions stored
    backfill_case(
        conn, me, subject="Asked before", reply_day=2.0,
        trajectory={"questions": ["When are you free?"]},
    )  # fmt: skip
    drafter = ByThread(
        {"Old draft": asking(body="Hi [your availability]."), "Asked before": plain(body=final)}
    )
    report = replay(
        conn,
        candidate=Candidate("draft-v2"),
        draft_model=drafter,
        judge_model=StubJudge(),
        now=day(30),
    )

    assert report.n == 2
    assert report.asked == 1 and report.baseline_asked == 1
    by_subject = {c.subject: c for c in report.cases}
    assert by_subject["Old draft"].candidate_questions == QUESTIONS
    assert by_subject["Old draft"].baseline_questions == []
    assert by_subject["Asked before"].baseline_questions == ["When are you free?"]
    assert by_subject["Asked before"].candidate_questions == []
    # the asking draft is the poor match; the one that copies the final text scores 1.0
    assert report.candidate_mean_asked < 0.5
    assert report.candidate_mean_not_asked == 1.0
    assert report.baseline_mean_asked == pytest.approx(
        by_subject["Asked before"].baseline_similarity
    )
    assert report.baseline_mean_not_asked == pytest.approx(
        by_subject["Old draft"].baseline_similarity
    )
    summary = report.to_dict()["summary"]
    assert summary["asked"] == 1 and summary["baseline_asked"] == 1
    text = report.as_text()
    assert "asked: 1 of 2      1 of 2" in text and "mean, asked" in text
