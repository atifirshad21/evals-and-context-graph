"""Ask-first drafting: while the draft has questions, the Gmail draft is held back.

No test calls a real model or Gmail: every model and the Gmail functions are stubs.
"""

from __future__ import annotations

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from typer.testing import CliRunner

from relay import repo
from relay.drafting import gmail_sync
from relay.drafting.graph import (
    GMAIL_HELD,
    GMAIL_SAVED,
    HELD_BODY_LABEL,
    HELD_HEADER,
    MAX_ROUNDS,
    QUESTIONS_HEADER,
    build_graph,
    split_questions,
)
from relay.evals import cli as evals_cli
from relay.models import Decision, Draft
from test_drafting_support import (
    StubDraftModel,
    StubGmail,
    StubGmailDelete,
    StubIntent,
    StubJudge,
    draft_output,
    seed_world,
)

QUESTIONS = ["Which days next week are you free?", "Do you want the Orion room?"]
ASKING_BODY = "Hi Alice,\n\nI am free [your availability].\n\nMe"
CLEAN_BODY = "Hi Alice,\n\nTuesday works.\n\nMe"


def asking(body=ASKING_BODY):
    return draft_output(body, questions=list(QUESTIONS))


def clean(body=CLEAN_BODY):
    return draft_output(body)


def make(conn, *outputs, ask_first=None):
    draft = StubDraftModel(list(outputs))
    gmail, delete = StubGmail(numbered=True), StubGmailDelete()
    graph = build_graph(
        conn, draft, StubJudge(), gmail, checkpointer=InMemorySaver(),
        intent_model=StubIntent("answer"), delete_gmail_draft=delete, ask_first=ask_first,
    )  # fmt: skip
    return graph, draft, gmail, delete


def start(graph, thread_id, **extra):
    config = {"configurable": {"thread_id": "run-1"}}
    return config, graph.invoke({"thread_id": thread_id, "kind": "reply", **extra}, config)


def card(result):
    assert len(result["__interrupt__"]) == 1
    return result["__interrupt__"][0].value


def answer(graph, config, text="Free Tuesday, no room needed"):
    return graph.invoke(Command(resume=[{"type": "response", "args": text}]), config)


def log(conn):
    return conn.execute(
        "select action, gmail_draft_id from gmail_drafts order by created_at, id"
    ).fetchall()


def trajectories(conn, thread_id):
    return [
        r[0]
        for r in conn.execute(
            "select trajectory from drafts where thread_id = %s order by created_at, id",
            (thread_id,),
        )
    ]


# --- holding ---------------------------------------------------------------------------


def test_questions_hold_the_gmail_draft_and_lead_the_card(conn):
    w = seed_world(conn)
    graph, _, gmail, _ = make(conn, asking())
    _, result = start(graph, w.thread.id)
    p = card(result)

    assert gmail.calls == []
    assert log(conn) == [("held", None)]
    desc = p["description"]
    assert desc.startswith(HELD_HEADER + f"\n1. {QUESTIONS[0]}\n2. {QUESTIONS[1]}")
    assert desc.index(HELD_HEADER) < desc.index(HELD_BODY_LABEL) < desc.index("Agent's note")
    assert "Draft so far (not in Gmail)" in desc and ASKING_BODY.strip() in desc
    assert GMAIL_HELD in desc and GMAIL_SAVED not in desc
    assert p["config"]["allow_respond"] is True
    (traj,) = trajectories(conn, w.thread.id)
    assert traj["ask_first"] is True and "ask_first_exhausted" not in traj


def test_a_held_followup_card_keeps_the_questions_first_and_the_blocks_after(conn):
    w = seed_world(conn)
    graph, *_ = make(conn, asking())
    _, result = start(graph, w.thread.id, kind="followup")
    desc = card(result)["description"]

    assert desc.startswith(HELD_HEADER + f"\n1. {QUESTIONS[0]}\n2. {QUESTIONS[1]}")
    questions, rest = split_questions(desc)
    assert questions == QUESTIONS
    assert (
        desc.index(HELD_HEADER)
        < desc.index(HELD_BODY_LABEL)
        < desc.index("Followup draft to ")
        < desc.index("**Your unanswered email**")
        < desc.index("Nudges already sent: 0")
        < desc.index("Agent's note")
    )
    assert rest.startswith("Choose respond and answer them")


def test_a_draft_without_questions_is_created_at_once(conn):
    w = seed_world(conn)
    graph, _, gmail, _ = make(conn, clean())
    _, result = start(graph, w.thread.id)
    assert len(gmail.calls) == 1 and log(conn) == [("created", "gmail-draft-1")]
    assert GMAIL_SAVED in card(result)["description"]
    assert trajectories(conn, w.thread.id)[0]["ask_first"] is True


def test_split_questions_reads_a_held_description(conn):
    w = seed_world(conn)
    graph, _, _, _ = make(conn, asking())
    _, result = start(graph, w.thread.id)
    p = card(result)
    questions, rest = split_questions(p["description"], p["action_request"]["args"]["body"])
    assert questions == QUESTIONS
    assert HELD_BODY_LABEL not in rest and "Agent's note" in rest
    _, with_body = split_questions(p["description"])
    assert HELD_BODY_LABEL in with_body


def test_skip_gmail_keeps_the_plain_layout(conn):
    w = seed_world(conn)
    graph, _, gmail, _ = make(conn, asking())
    _, result = start(graph, w.thread.id, skip_gmail=True)
    desc = card(result)["description"]
    assert desc.startswith(QUESTIONS_HEADER) and gmail.calls == [] and log(conn) == []


# --- answers ---------------------------------------------------------------------------


def test_an_answer_then_a_clean_redraft_creates_the_gmail_draft_once(conn):
    w = seed_world(conn)
    graph, draft, gmail, delete = make(conn, asking(), clean())
    config, result = start(graph, w.thread.id)
    assert gmail.calls == []

    result = answer(graph, config)
    p = card(result)

    assert len(draft.calls) == 2 and len(gmail.calls) == 1
    assert gmail.calls[0]["body"] == CLEAN_BODY
    assert log(conn) == [("held", None), ("created", "gmail-draft-1")]
    assert delete.calls == []
    assert GMAIL_SAVED in p["description"] and HELD_HEADER not in p["description"]
    first, second = trajectories(conn, w.thread.id)
    assert first["ask_first"] is True and second["ask_first"] is True


def test_still_asking_with_a_round_left_holds_again(conn):
    w = seed_world(conn)
    graph, _, gmail, _ = make(conn, asking(), asking("Hi Alice,\n\nBetter [day].\n\nMe"))
    config, _ = start(graph, w.thread.id)
    p = card(answer(graph, config))
    assert gmail.calls == []
    assert [a for a, _ in log(conn)] == ["held", "held"]
    assert p["description"].startswith(HELD_HEADER)


def test_a_gmail_draft_from_an_earlier_round_is_removed_when_the_redraft_asks(conn):
    w = seed_world(conn)
    graph, _, gmail, delete = make(conn, clean(), asking())
    config, _ = start(graph, w.thread.id)
    assert len(gmail.calls) == 1
    p = card(answer(graph, config, "Actually I need to check my calendar"))
    assert delete.calls == [{"email": "me@example.test", "draft_id": "gmail-draft-1"}]
    assert [a for a, _ in log(conn)] == ["created", "deleted", "held"]
    assert len(gmail.calls) == 1 and p["description"].startswith(HELD_HEADER)
    assert gmail_sync.current_gmail_draft_id(conn, _latest(conn)) is None


def decision_labels(conn):
    """Labels of the decisions on this run's drafts (seed_world has an older one of its own)."""
    return [
        r[0]
        for r in conn.execute(
            "select d.label from decisions d join drafts r on r.id = d.draft_id "
            "where r.trajectory ? 'ask_first' order by d.created_at, d.id"
        )
    ]


def _latest(conn):
    return conn.execute(
        "select id from drafts order by created_at desc, id desc limit 1"
    ).fetchone()[0]


def test_questions_still_open_on_the_last_round_create_the_draft_anyway(conn):
    w = seed_world(conn)
    graph, draft, gmail, _ = make(conn, asking())
    config, _ = start(graph, w.thread.id)
    answer(graph, config, "first answer")
    p = card(answer(graph, config, "second answer"))

    assert len(draft.calls) == MAX_ROUNDS
    assert [a for a, _ in log(conn)] == ["held", "held", "created"]
    assert len(gmail.calls) == 1 and gmail.calls[0]["body"] == ASKING_BODY
    one, two, three = trajectories(conn, w.thread.id)
    assert "ask_first_exhausted" not in one and "ask_first_exhausted" not in two
    assert three["ask_first_exhausted"] is True and three["ask_first"] is True
    assert p["config"]["allow_respond"] is False
    assert p["description"].startswith(QUESTIONS_HEADER) and GMAIL_HELD not in p["description"]


# --- decisions on a held draft -----------------------------------------------------------


def test_accept_of_a_held_draft_creates_it(conn):
    w = seed_world(conn)
    graph, _, gmail, delete = make(conn, asking())
    config, result = start(graph, w.thread.id)
    result = graph.invoke(
        Command(resume=[{"type": "accept", "args": card(result)["action_request"]}]), config
    )
    assert "__interrupt__" not in result
    assert len(gmail.calls) == 1 and gmail.calls[0]["body"] == ASKING_BODY
    assert log(conn) == [("held", None), ("created", "gmail-draft-1")]
    assert delete.calls == []
    assert gmail_sync.current_gmail_draft_id(conn, _latest(conn)) == "gmail-draft-1"


def test_edit_of_a_held_draft_creates_it_with_the_edited_body(conn):
    w = seed_world(conn)
    graph, _, gmail, _ = make(conn, asking())
    config, result = start(graph, w.thread.id)
    action = card(result)["action_request"]
    edited = {**action, "args": {**action["args"], "body": "Hi Alice,\n\nFriday 3pm.\n\nMe"}}
    graph.invoke(Command(resume=[{"type": "edit", "args": edited}]), config)
    assert len(gmail.calls) == 1 and gmail.calls[0]["body"] == "Hi Alice,\n\nFriday 3pm.\n\nMe"
    assert [a for a, _ in log(conn)] == ["held", "created"]
    assert decision_labels(conn) == ["edit"]


def test_ignore_of_a_held_draft_touches_nothing_in_gmail(conn):
    w = seed_world(conn)
    graph, _, gmail, delete = make(conn, asking())
    config, _ = start(graph, w.thread.id)
    graph.invoke(Command(resume=[{"type": "ignore", "args": None}]), config)
    assert gmail.calls == [] and delete.calls == []
    assert log(conn) == [("held", None)]  # no 'deleted' row
    assert decision_labels(conn) == ["ignore"]


# --- the switch --------------------------------------------------------------------------


def test_switch_off_by_argument_is_todays_behaviour(conn):
    w = seed_world(conn)
    graph, _, gmail, _ = make(conn, asking(), ask_first=False)
    _, result = start(graph, w.thread.id)
    desc = card(result)["description"]
    assert len(gmail.calls) == 1 and log(conn) == [("created", "gmail-draft-1")]
    assert desc.startswith(QUESTIONS_HEADER) and HELD_HEADER not in desc
    assert GMAIL_SAVED in desc
    (traj,) = trajectories(conn, w.thread.id)
    assert traj["ask_first"] is False and "ask_first_exhausted" not in traj


@pytest.mark.parametrize("value", ["off", "OFF", "0", "false"])
def test_switch_off_by_environment(conn, monkeypatch, value):
    monkeypatch.setenv("RELAY_ASK_FIRST", value)
    w = seed_world(conn)
    graph, _, gmail, _ = make(conn, asking())
    start(graph, w.thread.id)
    assert len(gmail.calls) == 1 and log(conn) == [("created", "gmail-draft-1")]
    assert trajectories(conn, w.thread.id)[0]["ask_first"] is False


def test_the_argument_beats_the_environment(conn, monkeypatch):
    monkeypatch.setenv("RELAY_ASK_FIRST", "off")
    w = seed_world(conn)
    graph, _, gmail, _ = make(conn, asking(), ask_first=True)
    start(graph, w.thread.id)
    assert gmail.calls == [] and log(conn) == [("held", None)]


def test_on_is_the_default(conn, monkeypatch):
    monkeypatch.delenv("RELAY_ASK_FIRST", raising=False)
    w = seed_world(conn)
    graph, _, gmail, _ = make(conn, asking())
    start(graph, w.thread.id)
    assert gmail.calls == [] and trajectories(conn, w.thread.id)[0]["ask_first"] is True


# --- reconcile ---------------------------------------------------------------------------


def test_a_held_draft_has_no_gmail_draft_and_reconcile_leaves_it_alone(conn):
    w = seed_world(conn)
    draft = repo.insert_draft(
        conn, Draft(thread_id=w.thread.id, trigger_message_id=w.m3.id, kind="reply", body="b")
    )
    gmail_sync.log_gmail_draft(conn, draft.id, "me@example.test", None, "held")
    assert gmail_sync.current_gmail_draft(conn, draft.id) is None
    assert gmail_sync.is_held(conn, draft.id) is True
    gmail, delete = StubGmail(), StubGmailDelete()
    report = gmail_sync.reconcile(
        conn,
        {
            str(w.thread.id): {
                "langgraph_thread_id": "lg",
                "kind": "reply",
                "message_id": str(w.m3.id),
            }
        },
        create_gmail_draft=gmail,
        delete_gmail_draft=delete,
    )
    assert gmail.calls == [] and delete.calls == [] and report.errors == []


def test_the_log_rejects_a_held_row_with_an_id_and_a_created_row_without(conn):
    w = seed_world(conn)
    draft = repo.insert_draft(
        conn, Draft(thread_id=w.thread.id, trigger_message_id=w.m3.id, kind="reply", body="b")
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        gmail_sync.log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "held")
    with pytest.raises(psycopg.errors.CheckViolation):
        gmail_sync.log_gmail_draft(conn, draft.id, "me@example.test", None, "created")


# --- relay evals summary -----------------------------------------------------------------


@pytest.fixture
def cli_db(conn, fresh_db, monkeypatch):
    _, url = fresh_db
    monkeypatch.setattr(evals_cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    return conn


def add_decision(conn, w, trajectory, label, source="inbox"):
    draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=w.thread.id,
            trigger_message_id=w.m3.id,
            kind="reply",
            body="b",
            trajectory=trajectory,
        ),
    )
    repo.insert_decision(conn, Decision(draft_id=draft.id, label=label, source=source))


def test_evals_summary_splits_live_decisions_by_drafting_mode(cli_db):
    conn = cli_db
    w = seed_world(conn)
    for label in ("accept", "accept", "edit", "respond", "ignore"):
        add_decision(conn, w, {"ask_first": True}, label)
    for label in ("accept", "edit", "edit"):
        add_decision(conn, w, {"ask_first": False}, label)
    add_decision(conn, w, {}, "accept")  # before the key existed
    add_decision(conn, w, {"ask_first": True}, "accept", source="backfill")  # not live

    result = CliRunner().invoke(evals_cli.app, ["summary"])

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Live decisions by drafting mode" in out
    rows = {}
    for line in out.splitlines():
        if line.strip().startswith(("ask-first", "not ask-first", "legacy")):
            mode, *cells = line.strip().rsplit(None, 5)
            rows[mode] = cells
    # accept, edit, respond, ignore, accept rate (accept / (accept + edit))
    assert rows == {
        "ask-first": ["2", "1", "1", "1", "66.7%"],
        "not ask-first": ["1", "2", "0", "0", "33.3%"],
        # the added accept, plus the edit seed_world already holds
        "legacy": ["1", "1", "0", "0", "50.0%"],
    }


def test_evals_summary_with_no_decisions_shows_empty_rows(cli_db):
    result = CliRunner().invoke(evals_cli.app, ["summary"])
    assert result.exit_code == 0 and "n/a" in result.output
