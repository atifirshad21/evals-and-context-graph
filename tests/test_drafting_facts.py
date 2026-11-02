"""User facts: the append-only memory, extraction from edits and responses, the prompt block,
the replay switch and the CLI. No test calls a real model: the extractor and drafter are stubs.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from typer.testing import CliRunner

from relay import repo, watch
from relay.drafting import cli
from relay.drafting import facts as facts_mod
from relay.drafting.context import gather
from relay.drafting.facts import (
    DEFAULT_EXPIRY_DAYS,
    FACT_KINDS,
    ExtractedFact,
    ExtractedFacts,
    Fact,
    asked_about_known_fact,
    current_facts,
    extract_from_decision,
    insert_facts,
    placeholders,
    try_extract,
)
from relay.drafting.gaps import GAP_TAXONOMY
from relay.drafting.graph import build_graph
from relay.drafting.prompts import DRAFT_PROMPT_VERSION, SYSTEM_PROMPT, build_payload
from relay.drafting.selfcheck import unresolved_claims
from relay.evals import cli as evals_cli
from relay.evals import replay as replay_mod
from relay.evals.replay import Candidate, ReplayReport, replay
from relay.models import Account, Decision, Draft
from test_drafting_support import (
    StubDraftModel,
    StubGmail,
    StubGmailDelete,
    StubIntent,
    StubJudge,
    add_message,
    day,
    draft_output,
    seed_world,
)
from test_evals_replay import inbox_case
from test_watch_resolve import DRAFT_BODY, DeleteHttp, put_state, seed_draft
from test_watch_run_once import isolated  # noqa: F401  (autouse fixture)

ME = "me@example.test"
BODY = "Hi Alice,\n\nMy notice period is [your notice period].\n\nPat"
QUESTION = "What is your notice period?"
runner = CliRunner()


@pytest.fixture
def me(conn):
    return repo.upsert_account(conn, Account(email=ME, display_name="Pat Doe"))


class StubFacts:
    model_name = "stub-facts"

    def __init__(self, facts=None, error: Exception | None = None):
        self.facts = facts if facts is not None else [fact()]
        self.error = error
        self.calls: list = []

    def invoke(self, payload):
        self.calls.append(payload)
        if self.error:
            raise self.error
        return ExtractedFacts(facts=self.facts)


def fact(key="notice_period", value="two weeks", kind="user_status", stable=True, days=None,
         said="Two weeks."):  # fmt: skip
    return ExtractedFact(
        key=key, value=value, kind=kind, stable=stable, expires_days=days, source_text=said
    )


def put(conn, key, value, created_at, *, stable=True, valid_to=None, email=ME, kind="user_status"):
    """A row with a chosen created_at (the API always stamps the current time)."""
    conn.execute(
        "insert into user_facts (account_email, kind, key, value, stable, valid_from, valid_to,"
        " source_kind, created_at) values (%s, %s, %s, %s, %s, %s, %s, 'manual', %s)",
        (email, kind, key, value, stable, created_at, valid_to, created_at),
    )


def case(conn, w, *, body=BODY, questions=(QUESTION,), label="edit", final=None, feedback=None,
         source="inbox"):  # fmt: skip
    """A draft with placeholders and questions, and a human decision on it."""
    draft = repo.insert_draft(
        conn,
        Draft(thread_id=w.thread.id, trigger_message_id=w.m3.id, kind="reply", body=body,
              trajectory={"questions": list(questions)}, created_at=day(3.2)),
    )  # fmt: skip
    if label == "edit" and final is None:
        final = body.replace("[your notice period]", "two weeks")
    return repo.insert_decision(
        conn,
        Decision(draft_id=draft.id, label=label, final_body=final, feedback=feedback,
                 source=source, created_at=day(3.3)),
    )  # fmt: skip


# --- migration -------------------------------------------------------------------------------


def test_user_facts_is_append_only(conn):
    insert_facts(
        conn,
        [Fact(account_email=ME, kind="user_status", key="k", value="v", stable=True,
              source_kind="manual")],
    )  # fmt: skip
    for statement in (
        "update user_facts set value = 'x'",
        "delete from user_facts",
        "truncate user_facts",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(statement)
    assert conn.execute("select count(*) from user_facts").fetchone() == (1,)


def test_kind_and_source_kind_are_checked(conn):
    for kind, source in (("nonsense", "manual"), ("user_status", "nonsense")):
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "insert into user_facts (account_email, kind, key, value, stable, source_kind)"
                " values (%s, %s, 'k', 'v', true, %s)",
                (ME, kind, source),
            )


def test_fact_kinds_are_the_user_only_gap_kinds():
    assert set(FACT_KINDS) == {c.id for c in GAP_TAXONOMY if c.kind == "user_only"}


# --- current_facts -----------------------------------------------------------------------------


def test_latest_row_per_key_wins(conn):
    put(conn, "notice_period", "one month", day(1))
    put(conn, "notice_period", "two weeks", day(2))
    put(conn, "location", "Berlin", day(1))
    got = {f.key: f.value for f in current_facts(conn, ME)}
    assert got == {"notice_period": "two weeks", "location": "Berlin"}
    assert [f.key for f in current_facts(conn, ME)] == ["location", "notice_period"]


def test_a_retraction_hides_the_key_and_a_newer_row_brings_it_back(conn):
    put(conn, "notice_period", "two weeks", day(1))
    put(conn, "notice_period", "", day(2))
    assert current_facts(conn, ME) == []
    put(conn, "notice_period", "one week", day(3))
    assert [f.value for f in current_facts(conn, ME)] == ["one week"]


def test_expired_hides_and_stable_never_expires(conn):
    put(conn, "availability_next_week", "Tue and Wed", day(1), stable=False, valid_to=day(5),
        kind="availability")  # fmt: skip
    put(conn, "notice_period", "two weeks", day(1), stable=True, valid_to=day(5))
    assert {f.key for f in current_facts(conn, ME, as_of=day(4))} == {
        "availability_next_week", "notice_period",
    }  # fmt: skip
    assert {f.key for f in current_facts(conn, ME, as_of=day(6))} == {"notice_period"}
    assert {f.key for f in current_facts(conn, ME)} == {"notice_period"}  # now is long after day 5


def test_an_expired_latest_row_does_not_fall_back_to_an_older_one(conn):
    put(conn, "availability_next_week", "Mon", day(1), stable=False, valid_to=day(40),
        kind="availability")  # fmt: skip
    put(conn, "availability_next_week", "Tue", day(2), stable=False, valid_to=day(3),
        kind="availability")  # fmt: skip
    assert current_facts(conn, ME, as_of=day(10)) == []


def test_as_of_hides_later_rows_and_facts_span_mailboxes(conn):
    put(conn, "notice_period", "one month", day(1))
    put(conn, "notice_period", "two weeks", day(5))
    put(conn, "location", "Berlin", day(1), email="me2@example.test")
    assert [f.value for f in current_facts(conn, ME, as_of=day(3))] == [
        "Berlin",
        "one month",
    ]
    assert current_facts(conn, ME, as_of=day(0)) == []
    # Facts are about the user, not a mailbox: the other account sees them too.
    assert [f.key for f in current_facts(conn, "ME2@example.test")] == [
        "location",
        "notice_period",
    ]


# --- placeholders ----------------------------------------------------------------------------


def test_placeholders():
    body = "Hi [your notice period] and [your start date], see [msg-3] and [fact-1] [a] [x](y)."
    assert placeholders(body) == ["[your notice period]", "[your start date]"]
    assert placeholders("see [msg-3, fact-1] and [Thread-2]") == []
    assert placeholders("") == [] and placeholders("[" + "x" * 81 + "]") == []


# --- extraction ------------------------------------------------------------------------------


def stored(conn):
    return conn.execute(
        "select key, value, source_kind, source_decision_id, model, prompt_version, source_text"
        " from user_facts order by created_at"
    ).fetchall()


def test_edit_with_placeholders_inserts_facts_with_the_decision_as_source(conn):
    w = seed_world(conn)
    d = case(conn, w)
    model = StubFacts()
    out = extract_from_decision(conn, d.id, model=model)
    assert [(f.key, f.value, f.account_email, f.stable) for f in out] == [
        ("notice_period", "two weeks", ME, True)
    ]
    assert stored(conn) == [
        ("notice_period", "two weeks", "edit_fill", d.id, "stub-facts", "facts-v1", "Two weeks.")
    ]
    (call,) = model.calls
    assert "[your notice period]" in call.user and QUESTION in call.user
    assert "<user_wrote>\nHi Alice,\n\nMy notice period is two weeks." in call.user
    assert [f.value for f in current_facts(conn, ME)] == ["two weeks"]


def test_the_edit_quoted_history_is_not_sent(conn):
    w = seed_world(conn)
    d = case(conn, w, final="Two weeks.\n\nOn Thu, Alice wrote:\n> QUOTED-HISTORY")
    model = StubFacts()
    extract_from_decision(conn, d.id, model=model)
    assert "QUOTED-HISTORY" not in model.calls[0].user


def test_duplicates_and_reruns_are_skipped(conn):
    w = seed_world(conn)
    d = case(conn, w)
    model = StubFacts()
    assert len(extract_from_decision(conn, d.id, model=model)) == 1
    assert extract_from_decision(conn, d.id, model=model) == []  # same value is current
    put(conn, "notice_period", "one week", datetime.now(UTC) + timedelta(seconds=1))
    assert extract_from_decision(conn, d.id, model=model) == []  # this decision already stored it
    assert conn.execute("select count(*) from user_facts").fetchone() == (2,)


def test_a_changed_value_is_appended_and_supersedes(conn):
    w = seed_world(conn)
    d1 = case(conn, w)
    extract_from_decision(conn, d1.id, model=StubFacts())
    d2 = case(conn, w)
    extract_from_decision(conn, d2.id, model=StubFacts([fact(value="one week")]))
    assert [f.value for f in current_facts(conn, ME)] == ["one week"]
    assert conn.execute("select count(*) from user_facts").fetchone() == (2,)


def test_dry_run_inserts_nothing(conn):
    w = seed_world(conn)
    d = case(conn, w)
    out = extract_from_decision(conn, d.id, model=StubFacts(), dry_run=True)
    assert [f.key for f in out] == ["notice_period"] and out[0].id is None
    assert stored(conn) == []


def test_respond_with_questions_stores_a_respond_answer(conn):
    w = seed_world(conn)
    d = case(conn, w, label="respond", feedback="My notice period is two weeks.")
    model = StubFacts()
    (f,) = extract_from_decision(conn, d.id, model=model)
    assert f.source_kind == "respond_answer" and f.source_decision_id == d.id
    assert "<user_wrote>\nMy notice period is two weeks.\n</user_wrote>" in model.calls[0].user


def test_source_kind_can_be_overridden_for_the_backfill(conn):
    w = seed_world(conn)
    d = case(conn, w)
    (f,) = extract_from_decision(conn, d.id, model=StubFacts(), source_kind="backfill")
    assert f.source_kind == "backfill"


@pytest.mark.parametrize(
    "kw",
    [
        {"label": "accept", "final": BODY},
        {"label": "ignore", "feedback": "already handled"},
        {"label": "respond", "feedback": "two weeks", "questions": ()},  # nothing was asked
        {"label": "respond", "feedback": None},
        {"label": "edit", "final": BODY},  # unchanged text
        {"body": "Hi Alice,\n\nThursday works.\n\nPat", "questions": (), "final": "Thursday."},
    ],
)
def test_decisions_that_carry_no_answer_make_no_model_call(conn, kw):
    w = seed_world(conn)
    d = case(conn, w, **kw)
    model = StubFacts()
    assert extract_from_decision(conn, d.id, model=model) == []
    assert model.calls == [] and stored(conn) == []


def test_edit_of_a_draft_with_only_questions_is_read(conn):
    w = seed_world(conn)
    d = case(conn, w, body="Hi Alice,\n\nLet me check.\n\nPat", final="Two weeks.")
    model = StubFacts()
    assert len(extract_from_decision(conn, d.id, model=model)) == 1


def test_a_model_error_returns_nothing_and_does_not_raise(conn):
    w = seed_world(conn)
    d = case(conn, w)
    assert extract_from_decision(conn, d.id, model=StubFacts(error=RuntimeError("down"))) == []
    assert stored(conn) == []


def test_unknown_decision_returns_nothing(conn):
    assert extract_from_decision(conn, "00000000-0000-0000-0000-000000000000") == []


def test_model_output_is_validated(conn):
    w = seed_world(conn)
    d = case(conn, w)
    model = StubFacts(
        [
            fact(key=" Notice Period! ", value="  two weeks "),
            fact(key="notice_period", value="duplicate key in one answer"),
            fact(key="empty", value="   "),
            fact(key="long", value="x" * 201),
            fact(key="!!!", value="no key left"),
            fact(key="start", value="Monday", kind="availability", stable=False),
            fact(key="when", value="Friday", kind="user_decision", stable=False, days=3),
            fact(key="role", value="PM", kind="user_status", stable=True, days=5),
        ]
    )
    out = {f.key: f for f in extract_from_decision(conn, d.id, model=model)}
    assert set(out) == {"notice_period", "start", "when", "role"}
    assert out["notice_period"].value == "two weeks"
    base = d.created_at
    assert out["start"].valid_to == base + timedelta(days=DEFAULT_EXPIRY_DAYS["availability"])
    assert out["when"].valid_to == base + timedelta(days=3)
    assert out["role"].valid_to is None  # a stable fact never expires, whatever the model said
    assert out["notice_period"].valid_to is None


def test_extraction_prompt_lists_the_keys_and_kinds():
    prompt = facts_mod.system_prompt()
    for key in facts_mod.KEY_NAMES:
        assert key in prompt
    for kind in FACT_KINDS:
        assert kind in prompt
    assert facts_mod.PROMPT_VERSION == "facts-v1"


def test_the_real_model_is_a_haiku_structured_model():
    from relay.drafting.model import JUDGE_MODEL, AnthropicFactsModel

    m = AnthropicFactsModel()
    assert (m.model_name, m.effort, m.output_type) == (JUDGE_MODEL, "low", ExtractedFacts)
    assert facts_mod.AnthropicFactsModel is AnthropicFactsModel  # re-exported lazily


def test_try_extract_is_best_effort(conn, monkeypatch):
    w = seed_world(conn)
    d = case(conn, w)
    model = StubFacts()
    assert try_extract(conn, d.id, None) == [] and model.calls == []  # no model, no call
    monkeypatch.setattr(facts_mod, "extract_from_decision", lambda *a, **k: 1 / 0)
    assert try_extract(conn, d.id, model) == []  # raises inside, swallowed


# --- the hook in the graph and in watch ------------------------------------------------------


def make_graph(conn, facts_model, draft=None):
    return build_graph(
        conn, draft or StubDraftModel([draft_output(BODY, questions=[QUESTION])]), StubJudge(),
        StubGmail(numbered=True), checkpointer=InMemorySaver(), intent_model=StubIntent("answer"),
        delete_gmail_draft=StubGmailDelete(), facts_model=facts_model,
    )  # fmt: skip


def run_graph(conn, w, resume, facts_model, name="run-1"):
    graph = make_graph(conn, facts_model)
    config = {"configurable": {"thread_id": name}}
    graph.invoke({"thread_id": w.thread.id, "kind": "reply"}, config)
    return graph.invoke(Command(resume=resume), config)


def edit_response(body):
    return [{"type": "edit", "args": {"action": "x", "args": {"body": body}}}]


def test_graph_edit_extracts_facts(conn):
    w = seed_world(conn)
    model = StubFacts()
    run_graph(conn, w, edit_response("Hi Alice,\n\nMy notice period is two weeks.\n\nPat"), model)
    assert len(model.calls) == 1
    (row,) = stored(conn)
    decision_id = conn.execute(
        "select id from decisions where label = 'edit' and draft_id <> %s", (w.past_draft.id,)
    ).fetchone()[0]
    assert row[0] == "notice_period" and row[2] == "edit_fill" and row[3] == decision_id


def test_graph_respond_extracts_facts(conn):
    w = seed_world(conn)
    model = StubFacts()
    run_graph(conn, w, [{"type": "response", "args": "Two weeks notice."}], model)
    assert len(model.calls) == 1 and stored(conn)[0][2] == "respond_answer"


def test_graph_never_extracts_on_accept_or_ignore(conn):
    w = seed_world(conn)
    model = StubFacts()
    run_graph(conn, w, [{"type": "accept", "args": None}], model, name="a")
    run_graph(conn, w, [{"type": "ignore", "args": None}], model, name="b")
    assert model.calls == [] and stored(conn) == []


def test_graph_without_a_facts_model_makes_no_call(conn):
    w = seed_world(conn)
    run_graph(conn, w, edit_response("Hi Alice,\n\nTwo weeks.\n\nPat"), None)
    assert stored(conn) == []


def test_graph_decision_survives_a_failing_extractor(conn):
    w = seed_world(conn)
    result = run_graph(
        conn, w, edit_response("Hi Alice,\n\nTwo weeks.\n\nPat"), StubFacts(error=ValueError("x"))
    )
    assert result["decision"]["label"] == "edit" and stored(conn) == []


def test_next_draft_sees_the_fact_and_trajectory_records_it(conn):
    w = seed_world(conn)
    run_graph(conn, w, edit_response("Hi Alice,\n\nMy notice period is two weeks.\n\nPat"),
              StubFacts())  # fmt: skip
    draft = StubDraftModel()
    graph = make_graph(conn, None, draft)
    graph.invoke({"thread_id": w.thread.id, "kind": "reply"}, {"configurable": {"thread_id": "n"}})
    assert '<fact tag="fact-1" key="notice_period"' in draft.calls[0].user
    (traj,) = conn.execute(
        "select trajectory from drafts where id = (select id from drafts order by created_at desc"
        " limit 1)"
    ).fetchone()
    assert len(traj["user_facts"]) == 1


def watch_edit(conn, model):
    w = seed_world(conn)
    body = "Hi Alice,\n\nMy notice period is [your notice period].\n\nPat"
    repo.insert_draft(
        conn,
        Draft(thread_id=w.thread.id, trigger_message_id=w.m3.id, kind="reply", body=body,
              created_at=day(3.2), trajectory={"questions": [QUESTION]}),
    )  # fmt: skip
    put_state(w)
    reply = "Hi Alice,\n\nMy notice period is two weeks, happy to start in October.\n\nPat"
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), reply)
    return watch.run_once(
        conn, accounts=[ME], http=DeleteHttp(), now=day(4), judge_model=StubJudge(),
        delete_gmail_draft=StubGmailDelete(), facts_model=model,
    )  # fmt: skip


def test_watch_answered_edit_extracts_facts(conn):
    model = StubFacts()
    report = watch_edit(conn, model)
    assert report.resolved_edit == 1 and report.errors == []
    assert len(model.calls) == 1
    assert stored(conn)[0][:3] == ("notice_period", "two weeks", "edit_fill")


def test_watch_without_a_facts_model_extracts_nothing(conn):
    assert watch_edit(conn, None).resolved_edit == 1
    assert stored(conn) == []


def test_watch_accept_makes_no_call(conn):
    w = seed_world(conn)
    model = StubFacts()
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    watch.run_once(conn, accounts=[ME], http=DeleteHttp(), now=day(4), facts_model=model)
    assert model.calls == [] and stored(conn) == []


# --- the prompt ------------------------------------------------------------------------------


def two_facts(conn):
    put(conn, "notice_period", "two weeks", day(1))
    put(conn, "availability_next_week", "Tue and Wed", day(1), stable=False, valid_to=day(6),
        kind="availability")  # fmt: skip


def test_user_facts_block_is_rendered_in_order_after_the_counterpart(conn):
    w = seed_world(conn)
    two_facts(conn)
    bundle = gather(conn, w.thread.id, as_of=day(4))
    user = build_payload(bundle, "reply").user
    assert (
        '<fact tag="fact-1" key="availability_next_week" kind="availability" stable="false" '
        'until="2026-09-07">Tue and Wed</fact>\n'
        '<fact tag="fact-2" key="notice_period" kind="user_status" stable="true">two weeks</fact>'
    ) in user
    assert user.index("</counterpart>") < user.index("<user_facts") < user.index("<thread ")
    assert bundle.items()[0][0] == "fact-1" and "fact-2" in dict(bundle.items())


def test_user_facts_block_comes_after_person_memory(conn):
    w = seed_world(conn)
    two_facts(conn)
    bundle = gather(conn, w.thread.id, as_of=day(4))
    bundle.person_page = "Alice is a recruiter."
    user = build_payload(bundle, "reply").user
    assert user.index("<person_memory") < user.index("<user_facts") < user.index("<thread ")


def test_user_facts_block_is_omitted_when_empty(conn):
    w = seed_world(conn)
    user = build_payload(gather(conn, w.thread.id), "reply").user
    assert "<user_facts" not in user and "fact-" not in user


def test_gather_respects_as_of(conn):
    w = seed_world(conn)
    put(conn, "notice_period", "two weeks", day(10))
    assert gather(conn, w.thread.id, as_of=day(4)).user_facts == []
    assert [f.key for f in gather(conn, w.thread.id, as_of=day(11)).user_facts] == ["notice_period"]


def test_facts_survive_the_graph_state_round_trip(conn):
    w = seed_world(conn)
    put(conn, "notice_period", "two weeks", day(1))
    bundle = gather(conn, w.thread.id)
    again = type(bundle).from_state(bundle.to_state())
    assert again.user_facts == bundle.user_facts and len(again.user_facts) == 1


def test_system_prompt_teaches_the_facts_rules():
    assert DRAFT_PROMPT_VERSION == "draft-v11"
    flat = " ".join(SYSTEM_PROMPT.split())
    for phrase in (
        "<user_facts>",
        "`fact-N`",
        "Answer from them before asking",
        "A question in `questions` about something a fact already answers is a mistake",
        "trust the thread and say so in the rationale",
    ):
        assert phrase in flat, phrase


def test_a_fact_source_tag_is_a_resolved_claim():
    out = draft_output(
        "My notice period is two weeks.",
        claims=[("My notice period is two weeks.", "fact-1"), ("I am free Monday.", None)],
    )
    assert unresolved_claims(out) == []  # the second claim is not in the body
    out = draft_output("My notice period is two weeks. I am free Monday.",
                       claims=[("My notice period is two weeks.", "fact-1"),
                               ("I am free Monday.", None)])  # fmt: skip
    assert unresolved_claims(out) == ["I am free Monday."]


# --- replay ----------------------------------------------------------------------------------


class AsksAboutNotice:
    model_name = "stub-asker"

    def __init__(self, question):
        self.question, self.payloads = question, []

    def invoke(self, payload):
        self.payloads.append(payload)
        return draft_output("Thursday works.", questions=[self.question] if self.question else [])


def run_replay(conn, draft, **candidate):
    return replay(conn, candidate=Candidate(prompt_version="x", **candidate), draft_model=draft,
                  judge_model=StubJudge(), now=day(30))  # fmt: skip


def test_replay_asof_hides_facts_written_after_the_draft(conn, me):
    inbox_case(conn, me)  # draft at day(5)
    put(conn, "notice_period", "two weeks", day(20))
    draft = AsksAboutNotice(QUESTION)
    report = run_replay(conn, draft)
    assert "<user_facts" not in draft.payloads[0].user
    assert report.asked == 1 and report.asked_about_known_fact == 0


def test_replay_facts_override_replaces_the_bundle_facts(conn, me):
    inbox_case(conn, me)
    put(conn, "notice_period", "two weeks", day(20))
    draft = AsksAboutNotice(QUESTION)
    override = current_facts(conn, ME)
    report = run_replay(conn, draft, user_facts_override=override)
    assert '<fact tag="fact-1" key="notice_period"' in draft.payloads[0].user
    assert report.asked_about_known_fact == 1
    assert report.cases[0].candidate_asked_known_fact is True
    assert "user facts overridden (1)" in report.as_text()
    assert report.to_dict()["summary"]["asked_about_known_fact"] == 1


def test_replay_empty_override_removes_stored_facts(conn, me):
    inbox_case(conn, me)
    put(conn, "notice_period", "two weeks", day(1))
    draft = AsksAboutNotice(None)
    run_replay(conn, draft, user_facts_override=[])
    assert "<user_facts" not in draft.payloads[0].user


def test_asked_about_known_fact_matches_value_or_key():
    f = Fact(account_email=ME, kind="user_status", key="notice_period", value="Two Weeks",
             stable=True, source_kind="manual")  # fmt: skip
    assert asked_about_known_fact(["Is TWO WEEKS right?"], [f])
    assert asked_about_known_fact(["What is your notice period?"], [f])
    assert not asked_about_known_fact(["Which days are you free?"], [f])
    assert not asked_about_known_fact([], [f]) and not asked_about_known_fact([QUESTION], [])
    short = Fact(account_email=ME, kind="user_status", key="relocate", value="no", stable=True,
                 source_kind="manual")  # fmt: skip
    assert not asked_about_known_fact(["Do you know anyone?"], [short])  # too short to match


@pytest.fixture
def cli_db(conn, fresh_db, monkeypatch):
    _, url = fresh_db
    connect = lambda: psycopg.connect(url, autocommit=True)  # noqa: E731
    monkeypatch.setattr(cli.db, "connect", connect)
    monkeypatch.setattr(evals_cli.db, "connect", connect)
    return conn


def test_replay_cli_facts_latest(cli_db, monkeypatch):
    seen = []

    def fake_replay(conn, **kw):
        seen.append(kw["candidate"])
        return ReplayReport(candidate=kw["candidate"], draft_model="m", judge_model="j")

    monkeypatch.setattr(replay_mod, "replay", fake_replay)
    put(cli_db, "notice_period", "two weeks", day(1))
    base = ["replay", "--prompt-version", "p", "--no-rubric"]
    r = runner.invoke(evals_cli.app, [*base, "--email", ME, "--facts", "latest"])
    assert r.exit_code == 0, r.output
    assert [f.key for f in seen[-1].user_facts_override] == ["notice_period"]
    ((config,),) = cli_db.execute("select config from eval_runs").fetchall()
    assert config["facts"] == "latest" and config["facts_n"] == 1

    r = runner.invoke(evals_cli.app, [*base, "--facts", "asof", "--no-record"])
    assert r.exit_code == 0 and seen[-1].user_facts_override is None
    assert runner.invoke(evals_cli.app, [*base, "--facts", "latest"]).exit_code != 0  # no --email
    assert runner.invoke(evals_cli.app, [*base, "--facts", "bogus"]).exit_code != 0


# --- CLI -------------------------------------------------------------------------------------


def facts_cli(*args):
    return runner.invoke(cli.app, ["facts", *args])


def test_cli_add_list_forget(cli_db):
    r = facts_cli("add", "Notice Period", "two weeks", "--email", ME)
    assert r.exit_code == 0, r.output
    r = facts_cli("add", "availability_next_week", "Tue", "--email", ME, "--kind", "availability",
                  "--volatile", "--expires-days", "7")  # fmt: skip
    assert r.exit_code == 0, r.output
    out = facts_cli("list", "--email", ME).output
    assert "notice_period\ttwo weeks\tuser_status\tstable=true\tvalid_to=-\tmanual" in out
    assert "availability_next_week\tTue\tavailability\tstable=false" in out

    assert facts_cli("forget", "notice_period", "--email", ME).exit_code == 0
    assert "notice_period" not in facts_cli("list", "--email", ME).output
    everything = facts_cli("list", "--email", ME, "--all").output
    assert "(forgotten)" in everything and "two weeks" in everything
    assert cli_db.execute("select count(*) from user_facts").fetchone() == (3,)  # nothing deleted

    gone = facts_cli("forget", "notice_period", "--email", ME)
    assert gone.exit_code == 1 and "no current fact" in gone.output
    assert (
        "availability_next_week" in facts_cli("list", "--email", "nobody@example.test").output
    )  # facts span mailboxes


def test_cli_add_validates(cli_db):
    base = ["add", "k", "v", "--email", ME]
    assert facts_cli(*base, "--kind", "nonsense").exit_code != 0
    assert facts_cli(*base, "--volatile").exit_code != 0
    assert facts_cli(*base, "--expires-days", "3").exit_code != 0
    assert facts_cli("add", "!!!", "v", "--email", ME).exit_code != 0
    assert facts_cli("add", "k", "x" * 201, "--email", ME).exit_code != 0
    assert cli_db.execute("select count(*) from user_facts").fetchone() == (0,)


def backfill_world(conn):
    """Inbox edit + respond with gaps, a backfill-source edit, an accept, an old edit."""
    w = seed_world(conn)
    edit = case(conn, w)
    respond = case(conn, w, label="respond", feedback="Available Tue.")
    case(conn, w, source="backfill")
    case(conn, w, label="accept", final=BODY)
    return w, edit, respond


def test_cli_backfill_dry_run_then_real(cli_db, monkeypatch):
    backfill_world(cli_db)
    model = StubFacts()
    monkeypatch.setattr(cli, "_facts_model", lambda: model)

    r = facts_cli("backfill", "--email", ME, "--since-days", "3650", "--dry-run")
    assert r.exit_code == 0, r.output
    assert "2 decision(s) read, 2 with facts, would store 2 fact(s)" in r.output  # inbox only
    assert cli_db.execute("select count(*) from user_facts").fetchone() == (0,)

    r = facts_cli("backfill", "--email", ME, "--since-days", "3650")
    assert r.exit_code == 0, r.output
    assert "2 decision(s) read, 1 with facts, stored 1 fact(s)" in r.output  # 2nd is a duplicate
    assert stored(cli_db)[0][:3] == ("notice_period", "two weeks", "backfill")


def test_cli_backfill_since_days_and_email_filters(cli_db, monkeypatch):
    backfill_world(cli_db)  # decisions are stamped in September 2026
    monkeypatch.setattr(cli, "_facts_model", lambda: StubFacts())
    r = facts_cli("backfill", "--since-days", "1")
    assert "0 decision(s) read" in r.output
    r = facts_cli("backfill", "--email", "nobody@example.test", "--since-days", "3650")
    assert "0 decision(s) read" in r.output


def test_help_lists_the_new_options():
    assert "backfill" in facts_cli("--help").output
    assert "--facts" in runner.invoke(evals_cli.app, ["replay", "--help"]).output
