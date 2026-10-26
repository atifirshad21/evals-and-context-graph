"""The drafting graph against a real (throwaway) Postgres with stub models.

No test calls a real model or Gmail: models and `create_reply_draft` are stubs.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from relay.drafting import context as ctx
from relay.drafting.gmail_sync import current_gmail_draft_id
from relay.drafting.graph import (
    GMAIL_FAILED,
    GMAIL_OFF,
    GMAIL_SAVED,
    MAX_ROUNDS,
    build_graph,
    parse_response,
)
from relay.drafting.judge import JUDGE_PROMPT_VERSION
from relay.drafting.prompts import DRAFT_PROMPT_VERSION, DraftOutput
from test_drafting_support import (
    FailingRubric,
    StubDraftModel,
    StubGmail,
    StubGmailDelete,
    StubIntent,
    StubJudge,
    StubRubric,
    add_message,
    add_thread,
    day,
    draft_output,
    rubric_verdict,
    seed_world,
)


def make(conn, *, draft=None, judge=None, gmail=None, intent=None, delete=None, rubric=None):
    """Graph with stubs. Gmail ids are numbered (gmail-draft-1, -2, ...); `delete` is the
    stub for deleting Gmail drafts (pass your own to inspect it)."""
    draft = draft or StubDraftModel()
    judge = judge or StubJudge()
    gmail = gmail or StubGmail(numbered=True)
    graph = build_graph(
        conn, draft, judge, gmail, checkpointer=InMemorySaver(),
        intent_model=intent or StubIntent("answer"),
        delete_gmail_draft=delete or StubGmailDelete(), rubric_model=rubric,
    )  # fmt: skip
    return graph, draft, judge, gmail


def gmail_log(conn):
    """The gmail_drafts log as (action, gmail_draft_id, draft body) in write order."""
    return rows(
        conn,
        "select g.action, g.gmail_draft_id, d.body from gmail_drafts g "
        "join drafts d on d.id = g.draft_id order by g.created_at, g.id",
    )


def start(graph, thread_id, kind="reply", name="run-1", **extra):
    config = {"configurable": {"thread_id": name}}
    result = graph.invoke({"thread_id": thread_id, "kind": kind, **extra}, config)
    return config, result


def interrupt_payload(result):
    assert len(result["__interrupt__"]) == 1
    return result["__interrupt__"][0].value


def rows(conn, sql):
    return conn.execute(sql).fetchall()


def accept_response(payload):
    return [{"type": "accept", "args": payload["action_request"]}]


# --- the Agent Inbox payload ---------------------------------------------------------


def test_interrupt_payload_follows_the_agent_inbox_schema(conn):
    w = seed_world(conn)
    graph, *_ = make(conn)
    _, result = start(graph, w.thread.id)
    p = interrupt_payload(result)

    assert set(p) == {"action_request", "config", "description"}
    assert p["action_request"]["action"] == "send_email_draft"
    assert p["action_request"]["args"] == {
        "to": "alice@example.test",
        "subject": "Re: Planning sync",
        "body": "Hi Alice,\n\nThursday works for me. (draft 1)\n\nMe",
    }
    assert p["config"] == {
        "allow_ignore": True,
        "allow_respond": True,
        "allow_edit": True,
        "allow_accept": True,
    }
    desc = p["description"]
    assert isinstance(desc, str)
    assert '- "Thursday works for me." ← Alice\'s email, Sep 4' in desc  # claim and source
    assert "msg-3" not in desc  # no raw context tag reaches the card
    assert "Agent's guess: you'll edit this (70% sure)." in desc  # the prediction
    assert "3 email(s) in this thread" in desc and 'meeting "Q3 planning"' in desc
    assert "Reply draft to Alice Smith" in desc
    assert GMAIL_SAVED in desc and desc.count(GMAIL_SAVED) == 1
    assert GMAIL_SAVED == (
        "A draft of this reply is already saved in your Gmail thread. Send it from Gmail, "
        "or edit here to update it. Ignore removes it from Gmail."
    )


# --- accept ---------------------------------------------------------------------------


def test_accept_path(conn):
    w = seed_world(conn)
    graph, draft, judge, gmail = make(conn)
    config, result = start(graph, w.thread.id)
    payload = interrupt_payload(result)

    # the draft row is already logged, with its prediction and trajectory
    (d,) = conn.execute(
        "select kind, body, rationale, model, prompt_version, predicted_decision, "
        "prediction_confidence, trigger_message_id, trajectory, thread_id from drafts "
        "where thread_id = %s",
        (w.thread.id,),
    ).fetchall()
    assert d[:4] == (
        "reply",
        payload["action_request"]["args"]["body"],
        "Used msg-3 (Alice proposes Thursday) and style-1 for the sign-off.",
        "stub-draft-model",
    )
    assert d[4] == DRAFT_PROMPT_VERSION
    assert (d[5], float(d[6])) == ("edit", 0.7)
    assert d[7] == w.m3.id
    assert d[8]["messages_read"] == [str(w.m1.id), str(w.m2.id), str(w.m3.id)]
    assert d[8]["meetings"] == [str(w.meeting.id)]
    assert d[8]["decisions"] == [str(w.past_decision.id)]
    assert d[8]["context_used"] == ["msg-3", "style-1"] and d[8]["round"] == 1
    # nothing decided yet, but the Gmail draft is already in the thread, logged as created
    assert rows(conn, f"select count(*) from decisions where draft_id <> '{w.past_draft.id}'") == [
        (0,)
    ]
    assert len(gmail.calls) == 1
    assert gmail_log(conn) == [("created", "gmail-draft-1", d[1])]
    assert result["gmail_draft_id"] == "gmail-draft-1"

    result = graph.invoke(Command(resume=accept_response(payload)), config)

    assert "__interrupt__" not in result
    ((label, final_body, category, diff, source, draft_id),) = rows(
        conn,
        "select label, final_body, edit_category, diff, source, draft_id from decisions "
        f"where draft_id <> '{w.past_draft.id}'",
    )
    assert (label, final_body, category, diff, source) == (
        "accept",
        payload["action_request"]["args"]["body"],
        None,
        None,
        "inbox",
    )
    assert draft_id == result["draft_id"]
    assert result["decision"]["label"] == "accept"
    assert result["gmail_draft_id"] == "gmail-draft-1"
    assert gmail_log(conn) == [("created", "gmail-draft-1", d[1])]  # accept left it alone
    assert gmail.calls == [
        {
            "email": "me@example.test",
            "provider_thread_id": "t-main",
            "to": ["alice@example.test"],
            "subject": "Re: Planning sync",
            "body": payload["action_request"]["args"]["body"],
            "in_reply_to_provider_message_id": "m3",
        }
    ]
    assert judge.calls == []
    assert rows(conn, f"select judge from decisions where draft_id = '{draft_id}'") == [(None,)]


def test_accept_with_the_bare_object_and_skip_gmail(conn):
    w = seed_world(conn)
    delete = StubGmailDelete()
    graph, _, _, gmail = make(conn, delete=delete)
    config, result = start(graph, w.thread.id, skip_gmail=True)
    assert GMAIL_OFF in interrupt_payload(result)["description"]
    assert gmail.calls == [] and rows(conn, "select count(*) from gmail_drafts") == [(0,)]
    result = graph.invoke(Command(resume={"type": "accept", "args": None}), config)
    assert result["decision"]["label"] == "accept"
    assert result["gmail_draft_id"] is None
    assert gmail.calls == []
    assert rows(conn, "select count(*) from gmail_drafts") == [(0,)]


def test_skip_gmail_never_touches_gmail_on_edit_ignore_or_redraft(conn):
    w = seed_world(conn)
    delete = StubGmailDelete()
    graph, _, _, gmail = make(conn, delete=delete)
    config, _ = start(graph, w.thread.id, skip_gmail=True)
    graph.invoke(Command(resume=[{"type": "response", "args": "Shorter"}]), config)
    edit = {"type": "edit", "args": {"action": "x", "args": {"body": "Edited."}}}
    graph.invoke(Command(resume=[edit]), config)
    config2, _ = start(graph, w.thread.id, name="run-2", skip_gmail=True)
    graph.invoke(Command(resume=[{"type": "ignore", "args": None}]), config2)
    assert gmail.calls == [] and delete.calls == []
    assert rows(conn, "select count(*) from gmail_drafts") == [(0,)]


def test_a_gmail_failure_when_drafting_does_not_block_the_card_and_accept_saves_it(conn):
    w = seed_world(conn)
    graph, _, _, gmail = make(conn, gmail=StubGmail(fail_times=1, numbered=True))
    config, result = start(graph, w.thread.id)
    payload = interrupt_payload(result)  # the card is shown anyway
    assert GMAIL_FAILED in payload["description"] and GMAIL_SAVED not in payload["description"]
    assert result["gmail_draft_id"] is None and rows(conn, "select count(*) from gmail_drafts") == [
        (0,)
    ]

    result = graph.invoke(Command(resume=accept_response(payload)), config)
    assert result["gmail_draft_id"] == "gmail-draft-1" and len(gmail.calls) == 2
    assert [r[:2] for r in gmail_log(conn)] == [("created", "gmail-draft-1")]
    assert rows(conn, f"select count(*) from decisions where draft_id <> '{w.past_draft.id}'") == [
        (1,)
    ]


def test_a_gmail_failure_after_the_edit_can_be_retried_without_a_second_decision(conn):
    w = seed_world(conn)

    class FailsOnSecondCall(StubGmail):
        def __call__(self, **kwargs):
            if len(self.calls) == 1:
                self.calls.append(kwargs)
                raise RuntimeError("gmail is down")
            return super().__call__(**kwargs)

    gmail = FailsOnSecondCall(numbered=True)
    delete = StubGmailDelete()
    graph, _, _, _ = make(conn, gmail=gmail, delete=delete)
    config, _ = start(graph, w.thread.id)
    edit = {"type": "edit", "args": {"action": "x", "args": {"body": "Edited body."}}}
    with pytest.raises(RuntimeError, match="gmail is down"):
        graph.invoke(Command(resume=[edit]), config)

    result = graph.invoke(None, config)  # retry from the checkpoint
    assert result["gmail_draft_id"] is not None
    assert [r[0] for r in gmail_log(conn)] == ["created", "replaced"]
    assert gmail.calls[-1]["body"] == "Edited body."
    assert rows(conn, f"select count(*) from decisions where draft_id <> '{w.past_draft.id}'") == [
        (1,)
    ]


# --- edit -----------------------------------------------------------------------------


def test_edit_path_classifies_and_drafts_the_edited_body(conn):
    w = seed_world(conn)
    delete = StubGmailDelete()
    graph, draft, judge, gmail = make(conn, delete=delete)
    config, result = start(graph, w.thread.id)
    payload = interrupt_payload(result)
    original = payload["action_request"]["args"]["body"]
    edited = "Hi Alice,\n\nThursday at 3 works. Meet in the Orion room.\n\nPat"

    edit = {
        "type": "edit",
        "args": {
            "action": "send_email_draft",
            "args": {**payload["action_request"]["args"], "body": edited},
        },
    }
    result = graph.invoke(Command(resume=[edit]), config)

    ((label, final_body, category, diff),) = rows(
        conn,
        "select label, final_body, edit_category, diff from decisions "
        f"where draft_id <> '{w.past_draft.id}'",
    )
    assert (label, final_body, category) == ("edit", edited, "missing_context")
    assert isinstance(diff, list) and diff  # stored as a JSON array of diff lines
    assert "-Thursday works for me. (draft 1)" in diff
    assert "+Thursday at 3 works. Meet in the Orion room." in diff
    assert result["decision"]["edit_category"] == "missing_context"

    # the full verdict is stored on the decision, not just the category
    (judged,) = rows(conn, f"select judge from decisions where draft_id <> '{w.past_draft.id}'")[0]
    assert judged == {
        "category": "missing_context",
        "explanation": "The user added the meeting room.",
        "missing_items": ["meeting room"],
        "model": "stub-judge",
        "prompt_version": JUDGE_PROMPT_VERSION,
    }

    # the judge saw both texts and the context the draft had
    (jp,) = judge.calls
    assert original in jp.user and edited in jp.user and "msg-3" in jp.user
    # the Gmail draft was swapped: the old one deleted, a new one with the edited body created
    first, call = gmail.calls
    assert first["body"] == original
    assert call["body"] == edited and call["to"] == ["alice@example.test"]
    assert delete.calls == [{"email": "me@example.test", "draft_id": "gmail-draft-1"}]
    assert result["gmail_draft_id"] == "gmail-draft-2"
    assert gmail_log(conn) == [
        ("created", "gmail-draft-1", original),
        ("replaced", "gmail-draft-2", original),
    ]
    assert current_gmail_draft_id(conn, result["draft_id"]) == "gmail-draft-2"


def test_edit_can_change_recipients_and_subject(conn):
    w = seed_world(conn)
    graph, _, _, gmail = make(conn, judge=StubJudge("style_tone", items=[]))
    config, result = start(graph, w.thread.id)
    args = interrupt_payload(result)["action_request"]["args"]
    edit = {
        "type": "edit",
        "args": {
            "action": "send_email_draft",
            "args": {
                "to": "Alice <ALICE@example.test>, bob@example.test",
                "subject": "Re: Sync on Thursday",
                "body": "Thursday works.",
            },
        },
    }
    result = graph.invoke(Command(resume=[edit]), config)
    assert result["decision"]["edit_category"] == "style_tone"
    call = gmail.calls[-1]
    assert call["to"] == ["alice@example.test", "bob@example.test"]
    assert call["subject"] == "Re: Sync on Thursday"
    assert args["subject"] == "Re: Planning sync"


def test_edit_that_changes_nothing_in_the_body_skips_the_judge(conn):
    w = seed_world(conn)
    graph, _, judge, gmail = make(conn)
    config, result = start(graph, w.thread.id)
    payload = interrupt_payload(result)
    edit = {
        "type": "edit",
        "args": {"action": "send_email_draft", "args": {**payload["action_request"]["args"],
                                                         "subject": "New subject"}},
    }  # fmt: skip
    graph.invoke(Command(resume=[edit]), config)
    ((label, category, diff),) = rows(
        conn,
        f"select label, edit_category, diff from decisions where draft_id <> '{w.past_draft.id}'",
    )
    assert (label, category, diff) == ("edit", None, [])
    assert judge.calls == [] and gmail.calls[-1]["subject"] == "New subject"


# --- respond --------------------------------------------------------------------------


def test_respond_redrafts_with_the_feedback_and_caps_at_three_rounds(conn):
    w = seed_world(conn)
    delete = StubGmailDelete()
    graph, draft, judge, gmail = make(conn, delete=delete)
    config, result = start(graph, w.thread.id)
    p1 = interrupt_payload(result)
    assert p1["config"]["allow_respond"] is True and "round 1 of 3" in p1["description"]

    result = graph.invoke(
        Command(resume=[{"type": "response", "args": "Offer Friday instead, and be shorter"}]),
        config,
    )
    p2 = interrupt_payload(result)

    # a second draft row exists; the model got the feedback and the first draft
    bodies = [r[0] for r in rows(
        conn, f"select body from drafts where thread_id = '{w.thread.id}' order by created_at, id"
    )]  # fmt: skip
    assert bodies == [
        "Hi Alice,\n\nThursday works for me. (draft 1)\n\nMe",
        "Hi Alice,\n\nThursday works for me. (draft 2)\n\nMe",
    ]
    assert len(draft.calls) == 2
    assert "Offer Friday instead, and be shorter" not in draft.calls[0].user
    assert "Offer Friday instead, and be shorter" in draft.calls[1].user
    assert "(draft 1)" in draft.calls[1].user  # previous draft is shown to the model
    assert "Offer Friday instead" in p2["description"] and "round 2 of 3" in p2["description"]

    # the respond decision is logged against draft 1, with the feedback as the reason
    ((label, feedback, final_body),) = rows(
        conn,
        "select label, feedback, final_body from decisions d join drafts r on r.id = d.draft_id "
        f"where r.thread_id = '{w.thread.id}' and r.body like '%(draft 1)%'",
    )
    assert (label, feedback, final_body) == (
        "respond",
        "Offer Friday instead, and be shorter",
        None,
    )
    traj = rows(conn, f"select trajectory from drafts where thread_id = '{w.thread.id}' "
                      "order by created_at, id")  # fmt: skip
    assert [t[0]["round"] for t in traj] == [1, 2]
    assert traj[1][0]["feedback"] == "Offer Friday instead, and be shorter"

    # round 2 -> round 3
    result = graph.invoke(Command(resume=[{"type": "response", "args": "Warmer"}]), config)
    p3 = interrupt_payload(result)
    assert "round 3 of 3" in p3["description"]
    assert p3["config"]["allow_respond"] is False  # no round left to answer with

    # a respond on the last round is logged, but there is no fourth draft
    result = graph.invoke(Command(resume=[{"type": "response", "args": "Again"}]), config)
    assert "__interrupt__" not in result
    assert len(draft.calls) == MAX_ROUNDS == 3
    assert rows(conn, f"select count(*) from drafts where thread_id = '{w.thread.id}'") == [(3,)]
    assert rows(
        conn,
        "select count(*) from decisions where label = 'respond'",
    ) == [(3,)]
    # one Gmail draft per round, each replacing the last; the final respond removes the third
    assert len(gmail.calls) == 3
    assert [r[0] for r in gmail_log(conn)] == [
        "created", "deleted", "replaced", "deleted", "replaced", "deleted",
    ]  # fmt: skip
    assert delete.calls == [
        {"email": "me@example.test", "draft_id": f"gmail-draft-{n}"} for n in (1, 2, 3)
    ]


def test_respond_then_accept_leaves_the_replacement_draft_in_gmail(conn):
    w = seed_world(conn)
    delete = StubGmailDelete()
    graph, _, _, gmail = make(conn, delete=delete)
    config, _ = start(graph, w.thread.id)
    result = graph.invoke(Command(resume=[{"type": "response", "args": "Shorter"}]), config)
    # the re-draft replaced the Gmail draft before the second card was shown
    assert len(gmail.calls) == 2 and "(draft 2)" in gmail.calls[1]["body"]
    assert delete.calls == [{"email": "me@example.test", "draft_id": "gmail-draft-1"}]
    p2 = interrupt_payload(result)
    assert result["gmail_draft_id"] == "gmail-draft-2"

    result = graph.invoke(Command(resume=accept_response(p2)), config)
    assert result["gmail_draft_id"] == "gmail-draft-2"
    assert len(gmail.calls) == 2  # accept created nothing new
    labels = [r[0] for r in rows(conn, "select label from decisions order by created_at, id")]
    assert labels[-2:] == ["respond", "accept"]

    # 'deleted' is logged against the OLD draft row, 'replaced' against the NEW one
    log = gmail_log(conn)
    assert [(a, g) for a, g, _ in log] == [
        ("created", "gmail-draft-1"),
        ("deleted", "gmail-draft-1"),
        ("replaced", "gmail-draft-2"),
    ]
    assert "(draft 1)" in log[1][2] and "(draft 2)" in log[2][2]
    assert current_gmail_draft_id(conn, result["draft_id"]) == "gmail-draft-2"
    old = rows(conn, "select id from drafts where body like '%(draft 1)%'")[0][0]
    assert current_gmail_draft_id(conn, old) is None


# --- ignore ---------------------------------------------------------------------------


def test_ignore_logs_a_decision_and_deletes_the_gmail_draft(conn):
    w = seed_world(conn)
    delete = StubGmailDelete()
    graph, _, judge, gmail = make(conn, delete=delete)
    config, _ = start(graph, w.thread.id)
    result = graph.invoke(Command(resume=[{"type": "ignore", "args": None}]), config)
    assert "__interrupt__" not in result
    ((label, final_body, category, feedback),) = rows(
        conn,
        "select label, final_body, edit_category, feedback from decisions "
        f"where draft_id <> '{w.past_draft.id}'",
    )
    assert (label, final_body, category, feedback) == ("ignore", None, None, None)
    assert len(gmail.calls) == 1 and judge.calls == []  # saved when drafted, never re-created
    assert delete.calls == [{"email": "me@example.test", "draft_id": "gmail-draft-1"}]
    assert [a for a, _, _ in gmail_log(conn)] == ["created", "deleted"]
    assert result.get("gmail_draft_id") is None
    assert current_gmail_draft_id(conn, result["draft_id"]) is None


def test_ignore_when_the_gmail_draft_is_already_gone_still_logs_deleted(conn):
    w = seed_world(conn)
    delete = StubGmailDelete(missing={"gmail-draft-1"})  # e.g. the user already deleted it
    graph, *_ = make(conn, delete=delete)
    config, _ = start(graph, w.thread.id)
    result = graph.invoke(Command(resume=[{"type": "ignore", "args": None}]), config)
    assert "__interrupt__" not in result and len(delete.calls) == 1
    assert [a for a, _, _ in gmail_log(conn)] == ["created", "deleted"]


def _user_decisions(conn, w):
    return rows(
        conn,
        "select label, feedback, final_body from decisions "
        f"where draft_id <> '{w.past_draft.id}' order by created_at, id",
    )


def test_interrupt_description_ends_with_the_ignore_hint(conn):
    w = seed_world(conn)
    graph, *_ = make(conn)
    _, result = start(graph, w.thread.id)
    desc = interrupt_payload(result)["description"]
    assert desc.splitlines()[-1] == (
        "Respond with answers to re-draft, or tell the agent why to drop this "
        "(e.g. already handled) and it will close the card."
    )


def test_respond_ignore_with_a_reason_is_an_ignore_decision_without_a_redraft(conn):
    w = seed_world(conn)
    delete = StubGmailDelete()
    graph, draft, judge, gmail = make(conn, delete=delete)
    config, _ = start(graph, w.thread.id)

    result = graph.invoke(
        Command(resume=[{"type": "response", "args": "  Ignore: family matter "}]), config
    )

    assert "__interrupt__" not in result
    assert _user_decisions(conn, w) == [("ignore", "Ignore: family matter", None)]
    assert result["decision"]["label"] == "ignore"
    assert len(draft.calls) == 1
    assert rows(conn, f"select count(*) from drafts where thread_id = '{w.thread.id}'") == [(1,)]
    assert len(gmail.calls) == 1 and judge.calls == []
    assert [d["draft_id"] for d in delete.calls] == ["gmail-draft-1"]
    assert [a for a, _, _ in gmail_log(conn)] == ["created", "deleted"]


@pytest.mark.parametrize(
    "text",
    [
        "from now on never draft for school emails",
        "In future, keep replies to one line",
        "Never reply to cold outreach",
        "always cc my assistant",
        "skip",
        "no draft needed here",
        "Don\u2019t answer recruiters",
        "do not reply",
        "not needed",
        "stop drafting these",
    ],
)
def test_respond_with_a_rule_or_reason_prefix_never_redrafts(conn, text):
    w = seed_world(conn)
    intent = StubIntent("answer")
    graph, draft, *_ = make(conn, intent=intent)
    config, _ = start(graph, w.thread.id)
    result = graph.invoke(Command(resume=[{"type": "response", "args": text}]), config)
    assert "__interrupt__" not in result and len(draft.calls) == 1
    assert _user_decisions(conn, w) == [("ignore", text, None)]
    assert intent.calls == []  # the prefix fast path needs no model
    ((stored, model, version),) = _labels(conn, w)
    assert stored in ("ignore_reason", "instruction") and (model, version) == (None, "prefix")


def _labels(conn, w):
    return rows(
        conn,
        "select fl.intent, fl.model, fl.prompt_version from feedback_labels fl "
        "join decisions d on d.id = fl.decision_id "
        f"where d.draft_id <> '{w.past_draft.id}' order by fl.created_at, fl.id",
    )


@pytest.mark.parametrize(
    "text",
    [
        "already replied to her",
        "I already booked with him, it's just I used my other email to book the call",
        "Asif is my brother he has forwarded this, and I have asked him to respond",
    ],
)
def test_a_plain_language_reason_closes_the_card_without_a_redraft(conn, text):
    w = seed_world(conn)
    intent = StubIntent("ignore_reason")
    delete = StubGmailDelete()
    graph, draft, judge, gmail = make(conn, intent=intent, delete=delete)
    config, _ = start(graph, w.thread.id)

    result = graph.invoke(Command(resume=[{"type": "response", "args": text}]), config)

    assert "__interrupt__" not in result
    assert result["decision"]["label"] == "ignore"
    assert [d["draft_id"] for d in delete.calls] == ["gmail-draft-1"]
    assert len(draft.calls) == 1 and len(intent.calls) == 1
    assert _user_decisions(conn, w) == [("ignore", text, None)]
    assert _labels(conn, w) == [("ignore_reason", "stub-intent", "intent-v1")]
    assert len(gmail.calls) == 1 and judge.calls == []
    assert rows(conn, f"select count(*) from drafts where thread_id = '{w.thread.id}'") == [(1,)]


def test_a_model_judged_instruction_also_closes_the_card(conn):
    w = seed_world(conn)
    graph, draft, *_ = make(conn, intent=StubIntent("instruction"))
    config, _ = start(graph, w.thread.id)
    note = "I never want to hear back from recruiters on this address"
    result = graph.invoke(Command(resume=[{"type": "response", "args": note}]), config)
    assert "__interrupt__" not in result and len(draft.calls) == 1
    assert _user_decisions(conn, w) == [("ignore", note, None)]
    assert [r[0] for r in _labels(conn, w)] == ["instruction"]


def test_an_answer_is_labelled_and_a_model_error_redrafts_without_a_label(conn):
    w = seed_world(conn)
    graph, draft, *_ = make(conn, intent=StubIntent("answer"))
    config, _ = start(graph, w.thread.id, name="ok")
    graph.invoke(Command(resume=[{"type": "response", "args": "Friday at 2pm"}]), config)
    assert _labels(conn, w) == [("answer", "stub-intent", "intent-v1")]
    assert len(draft.calls) == 2

    broken = StubIntent(error=RuntimeError("API down"))
    graph2, draft2, *_ = make(conn, intent=broken)
    config2, _ = start(graph2, w.thread.id, name="down")
    result = graph2.invoke(
        Command(resume=[{"type": "response", "args": "already replied to her"}]), config2
    )
    assert len(broken.calls) == 1
    assert len(draft2.calls) == 2 and "__interrupt__" in result  # safe fallback: re-draft
    assert len(_labels(conn, w)) == 1  # the failed classification stored nothing
    assert _user_decisions(conn, w)[-1] == ("respond", "already replied to her", None)


def test_a_plain_ignore_has_no_text_and_no_label(conn):
    w = seed_world(conn)
    graph, *_ = make(conn)
    config, _ = start(graph, w.thread.id)
    graph.invoke(Command(resume=[{"type": "ignore", "args": None}]), config)
    assert _labels(conn, w) == []


def test_an_ordinary_answer_still_redrafts_as_respond(conn):
    w = seed_world(conn)
    graph, draft, *_ = make(conn)
    config, _ = start(graph, w.thread.id)
    result = graph.invoke(
        Command(resume=[{"type": "response", "args": "Skipping lunch is fine, offer Friday"}]),
        config,
    )
    assert len(interrupt_payload(result)["description"]) > 0  # a second card
    assert len(draft.calls) == 2
    assert _user_decisions(conn, w) == [("respond", "Skipping lunch is fine, offer Friday", None)]


def test_a_stored_rule_reaches_the_next_draft_prompt(conn):
    w = seed_world(conn)
    graph, draft, *_ = make(conn)
    config, _ = start(graph, w.thread.id, name="run-1")
    graph.invoke(
        Command(resume=[{"type": "response", "args": "from now on never draft for Alice"}]), config
    )
    start(graph, w.thread.id, name="run-2")
    assert "What the user has told the agent" not in draft.calls[0].user
    assert "from now on never draft for Alice" in draft.calls[1].user


# --- follow-ups -----------------------------------------------------------------------


def test_followup_drafts_against_the_users_last_message(conn):
    w = seed_world(conn)
    graph, draft, _, gmail = make(conn)
    config, result = start(graph, w.thread.id, kind="followup")
    payload = interrupt_payload(result)
    assert "Followup draft" in payload["description"]
    assert "kind: followup" in draft.calls[0].user
    ((kind, trigger),) = rows(
        conn, f"select kind, trigger_message_id from drafts where thread_id = '{w.thread.id}'"
    )
    assert (kind, trigger) == ("followup", w.m2.id)
    graph.invoke(Command(resume=accept_response(payload)), config)
    assert gmail.calls[0]["in_reply_to_provider_message_id"] == "m2"


def _silent_followup_thread(conn, w):
    """Alice asked (12 days ago), the user answered and nudged once (9 and 4 days ago)."""
    now = datetime.now(UTC)
    t = add_thread(conn, w.me, "t-card-fu", "Proposal")
    add_message(conn, w.me, t, "cf1", "inbound", now - timedelta(days=12), "Send it over?")
    add_message(conn, w.me, t, "cf2", "outbound", now - timedelta(days=9), "Here is the proposal.")
    add_message(
        conn, w.me, t, "cf3", "outbound", now - timedelta(days=4),
        "Any thoughts on the proposal?\n\nOn Mon, Alice wrote:\n> Send it over?",
    )  # fmt: skip
    return t


def test_followup_card_shows_the_unanswered_message_and_the_nudge_count(conn):
    w = seed_world(conn)
    t = _silent_followup_thread(conn, w)
    graph, *_ = make(conn)
    _, result = start(graph, t.id, kind="followup")
    desc = interrupt_payload(result)["description"]

    header = "**Followup draft to Alice Smith, round 1 of 3**"
    assert header in desc
    after = desc.split(header, 1)[1]
    assert after.startswith("\n\n**Your unanswered email** · ")
    assert ' · no reply for 4 days · "Proposal"\n\nAny thoughts on the proposal?\n\n' in after
    assert "Send it over?" not in after.split("Nudges already sent")[0]  # quotes stripped
    assert "Nudges already sent: 1" in after
    assert after.index("Nudges already sent") < after.index("Where each line of the draft")


def test_followup_card_cuts_the_unanswered_message_at_400_characters(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-long-fu", "Long")
    now = datetime.now(UTC)
    add_message(conn, w.me, t, "lf1", "inbound", now - timedelta(days=10), "Hello?")
    add_message(conn, w.me, t, "lf2", "outbound", now - timedelta(days=8), "word " * 200)
    graph, *_ = make(conn)
    _, result = start(graph, t.id, kind="followup")
    desc = interrupt_payload(result)["description"]
    quoted = desc.split('no reply for 8 days · "Long"\n\n', 1)[1].split("\n\nNudges", 1)[0]
    assert quoted.startswith("word word") and quoted.endswith("...")
    assert len(quoted) <= 400 + len("...")


def test_reply_card_shows_who_and_what_it_replies_to(conn):
    w = seed_world(conn)
    graph, *_ = make(conn)
    _, result = start(graph, w.thread.id)
    desc = interrupt_payload(result)["description"]

    after = desc.split("**Reply draft to Alice Smith, round 1 of 3**", 1)[1]
    assert after.startswith(
        '\n\n**Alice\'s email** · Sep 4 · "Planning sync"\n\n'
        "How about Thursday at 3pm for the sync?\n\n"
    )
    assert "Nudges already sent" not in desc


# --- robustness -----------------------------------------------------------------------


def test_confidence_is_clamped_and_logged(conn):
    w = seed_world(conn)
    out = DraftOutput(
        body="ok", rationale="r", context_used=[], predicted_decision="accept",
        prediction_confidence=1.7,
    )  # fmt: skip
    graph, *_ = make(conn, draft=StubDraftModel([out]))
    start(graph, w.thread.id)
    assert rows(conn, f"select prediction_confidence from drafts where thread_id = '{w.thread.id}'"
                ) == [(1,)]  # fmt: skip


def test_thread_without_readable_messages_is_an_error(conn):
    from test_drafting_support import add_thread

    w = seed_world(conn)
    empty = add_thread(conn, w.me, "t-empty", "Nothing here")
    graph, draft, *_ = make(conn)
    with pytest.raises(ValueError, match="no readable messages"):
        start(graph, empty.id)
    assert draft.calls == []


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        [{"type": "maybe"}],
        {"type": "response", "args": "  "},
        {"type": "edit", "args": {"action": "x", "args": {"body": " "}}},
    ],
)
def test_parse_response_rejects_malformed_input(raw):
    with pytest.raises(ValueError):
        parse_response(raw)


def test_parse_response_shapes():
    assert parse_response([{"type": "accept", "args": {"action": "a", "args": {}}}]) == {
        "type": "accept"
    }
    assert parse_response({"type": "ignore", "args": None}) == {"type": "ignore"}
    assert parse_response([{"type": "response", "args": " more detail "}]) == {
        "type": "response",
        "text": "more detail",
    }
    assert parse_response({"type": "edit", "args": "just the body"}) == {
        "type": "edit",
        "body": "just the body",
        "to": None,
        "subject": None,
    }


# --- self-check -----------------------------------------------------------------------

FILLER_BODY = "Hi Alice,\n\nHope things are going well. Thursday works for me.\n\nPat"
REVISED_BODY = "Hi Alice,\n\nThursday works for me.\n\nPat"


def stored_draft(conn, thread_id):
    return conn.execute(
        "select body, trajectory from drafts where thread_id = %s order by created_at",
        (thread_id,),
    ).fetchall()


def test_trajectory_has_the_self_check_and_the_rubric_of_the_final_body(conn):
    w = seed_world(conn)
    draft = StubDraftModel([draft_output(FILLER_BODY), draft_output(REVISED_BODY)])
    rubric = StubRubric()
    graph, *_ = make(conn, draft=draft, rubric=rubric)
    config, result = start(graph, w.thread.id)

    ((body, traj),) = stored_draft(conn, w.thread.id)
    assert body == REVISED_BODY  # the row holds the revised body, not the first attempt
    assert len(draft.calls) == 2 and "<revise>" in draft.calls[1].user
    check = traj["self_check"]
    assert check["revised"] is True and check["prompt_version"] == DRAFT_PROMPT_VERSION
    assert check["violations_before"] and check["violations_after"] == []
    assert traj["rubric"] == check["rubric_after"] and traj["rubric"]["sendable"] is True
    assert traj["rubric"]["model"] == "stub-rubric"
    assert traj["messages_read"]  # the rest of the trajectory is untouched
    # the card, and the Gmail draft after accept, carry the revised body too
    payload = interrupt_payload(result)
    assert payload["action_request"]["args"]["body"] == REVISED_BODY


def test_a_clean_draft_is_not_revised_and_still_gets_a_rubric(conn):
    w = seed_world(conn)
    graph, draft, *_ = make(conn, rubric=StubRubric())
    start(graph, w.thread.id)
    ((_, traj),) = stored_draft(conn, w.thread.id)
    assert len(draft.calls) == 1
    assert traj["self_check"]["revised"] is False and traj["self_check"]["violations_before"] == []
    assert traj["rubric"] == traj["self_check"]["rubric_before"]


def test_without_a_rubric_model_the_self_check_is_deterministic_only(conn):
    w = seed_world(conn)
    draft = StubDraftModel([draft_output(FILLER_BODY), draft_output(REVISED_BODY)])
    graph, *_ = make(conn, draft=draft)  # rubric_model defaults to None: no model call
    start(graph, w.thread.id)
    ((body, traj),) = stored_draft(conn, w.thread.id)
    assert body == REVISED_BODY and traj["self_check"]["revised"] is True
    assert "rubric" not in traj and traj["self_check"]["rubric_after"] is None


def test_a_rubric_error_does_not_stop_the_draft(conn):
    w = seed_world(conn)
    graph, *_ = make(conn, rubric=FailingRubric())
    start(graph, w.thread.id)
    ((_, traj),) = stored_draft(conn, w.thread.id)
    assert traj["self_check"]["rubric_error"] == "rubric down" and "rubric" not in traj


def test_a_rubric_flagged_claim_is_revised_in_the_graph(conn):
    w = seed_world(conn)
    verdicts = iter([rubric_verdict(unsupported_claims=["the Orion room"]), rubric_verdict()])
    graph, draft, *_ = make(conn, rubric=StubRubric(lambda _p: next(verdicts)))
    start(graph, w.thread.id)
    ((_, traj),) = stored_draft(conn, w.thread.id)
    assert len(draft.calls) == 2
    assert traj["self_check"]["violations_before"] == ["unsupported claim: the Orion room"]
    assert traj["rubric"]["unsupported_claims"] == []


def test_each_respond_round_is_checked_on_its_own(conn):
    w = seed_world(conn)
    draft = StubDraftModel(
        [draft_output(FILLER_BODY), draft_output(REVISED_BODY), draft_output(REVISED_BODY)]
    )
    graph, *_ = make(conn, draft=draft, intent=StubIntent("answer"))
    config, result = start(graph, w.thread.id)
    graph.invoke(Command(resume=[{"type": "response", "args": "Offer Friday instead"}]), config)
    rows_ = stored_draft(conn, w.thread.id)
    assert [t["self_check"]["revised"] for _, t in rows_] == [True, False]
    assert [b for b, _ in rows_] == [REVISED_BODY, REVISED_BODY]


# --- a dead connection between nodes (the server's one connection, a laptop that slept) ---


class _DeadConn:
    """Stands in for a connection the database closed while the machine slept."""

    closed = True
    broken = True

    def __init__(self):
        self.close_calls = 0

    def close(self):
        self.close_calls += 1


def test_the_graph_replaces_a_dead_connection_and_still_records_the_draft(conn):
    w = seed_world(conn)
    (before,) = rows(conn, "select count(*) from drafts")
    dead = _DeadConn()
    opened = []

    def reconnect():
        opened.append(conn)
        return conn

    graph = build_graph(
        dead, StubDraftModel(), StubJudge(), StubGmail(numbered=True),
        checkpointer=InMemorySaver(), intent_model=StubIntent("answer"),
        delete_gmail_draft=StubGmailDelete(), reconnect=reconnect,
    )  # fmt: skip
    _, result = start(graph, w.thread.id)
    assert "__interrupt__" in result  # the card was reached
    assert rows(conn, "select count(*) from drafts") == [(before[0] + 1,)]
    assert len(opened) == 1 and dead.close_calls == 1  # replaced once, then reused


def test_a_live_connection_is_kept(conn):
    w = seed_world(conn)
    opened = []
    graph = build_graph(
        conn, StubDraftModel(), StubJudge(), StubGmail(numbered=True),
        checkpointer=InMemorySaver(), intent_model=StubIntent("answer"),
        delete_gmail_draft=StubGmailDelete(), reconnect=lambda: opened.append(1) or conn,
    )  # fmt: skip
    _, result = start(graph, w.thread.id)
    assert "__interrupt__" in result
    assert opened == []  # it answered `select 1`, so nothing was reopened


# --- the card's right panel: plain labels, never raw context tags -------------------------


def test_source_label_spells_out_every_kind_of_context_tag(conn):
    from relay.drafting.facts import Fact
    from relay.drafting.graph import source_label

    w = seed_world(conn)
    bundle = ctx.gather(conn, w.thread.id, as_of=day(3.5))
    bundle.user_facts = [
        Fact(account_email="me@example.test", kind="logistics", key="notice_period",
             value="1 week", stable=True, source_kind="edit", valid_from=day(2))
    ]  # fmt: skip
    bundle.person_page = "Alice runs planning."
    label = lambda tag: source_label(tag, bundle)  # noqa: E731
    assert label("msg-3") == "Alice's email, Sep 4"
    assert label("msg-2") == "your email, Sep 2"
    assert label("said-1") == "your email, Sep 2"
    assert label("fact-1") == "saved fact: notice period = 1 week (saved Sep 3)"
    assert label("meeting-1").startswith('meeting "Q3 planning", ')
    assert label("thread-1").startswith('other thread "Contract renewal", ')
    assert label("decision-1").startswith("your earlier ")
    assert label("person-1") == "memory page about Alice Smith"
    assert label("style-2") == "one of your past emails (style sample)"
    assert label("msg-99") == "msg-99" and label("nonsense") == "nonsense"  # left as is


def test_a_draft_with_no_claims_shows_the_agents_note_with_tags_spelled_out(conn):
    w = seed_world(conn)
    out = draft_output(rationale="Answered msg-3 and kept it short like style-1.")
    out.checks.already_said_avoided = ["said-1: does not ask when Alice is free again"]
    graph, *_ = make(conn, draft=StubDraftModel([out]))
    _, result = start(graph, w.thread.id)
    desc = interrupt_payload(result)["description"]
    assert "Where each line of the draft" not in desc
    assert (
        "**Agent's note**\nAnswered Alice's email, Sep 4 and kept it short like one of your "
        "past emails (style sample)." in desc
    )
    assert (
        "**Left out, you already said it**\n"
        "- Does not ask when Alice is free again (your email, Sep 2)" in desc
    )
    assert "said-1" not in desc and "msg-3" not in desc


def test_the_judges_flags_appear_under_check_before_sending(conn):
    w = seed_world(conn)
    verdict = rubric_verdict(
        voice_match=2, voice_signs=['"I am following up" is stiff'], prose_ok=False,
        prose_issues=["generic noun"], unsupported_commitments=["Friday at 9am"],
    )  # fmt: skip
    graph, *_ = make(conn, rubric=StubRubric(lambda _p: verdict))
    _, result = start(graph, w.thread.id)
    desc = interrupt_payload(result)["description"]
    block = desc.split("**Check before sending**\n", 1)[1].split("\n\n", 1)[0]
    assert block.splitlines() == [
        '- Voice 2/5: "I am following up" is stiff',
        "- Commits you to something unconfirmed: Friday at 9am",
        "- Wording: generic noun",
    ]
    assert desc.index("Check before sending") < desc.index("Agent's guess")


def test_a_clean_verdict_adds_no_check_section_and_long_subjects_are_cut(conn):
    w = seed_world(conn)
    conn.execute(
        "update threads set subject = %s where id = %s", ("Renewal " + "x" * 200, w.related.id)
    )
    graph, *_ = make(conn, rubric=StubRubric())
    _, result = start(graph, w.thread.id)
    desc = interrupt_payload(result)["description"]
    assert "Check before sending" not in desc
    also = next(line for line in desc.splitlines() if line.startswith("Also read:"))
    assert "x" * 61 not in also and "…" in also
