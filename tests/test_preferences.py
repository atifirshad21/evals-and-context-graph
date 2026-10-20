"""Preference memory: classification, ordering, exclusions, rendering."""

from __future__ import annotations

import datetime as dt

import psycopg
import pytest

from relay import repo
from relay.models import Decision, Draft
from relay.preferences import (
    PROMPT_VERSION,
    Preference,
    classify,
    classify_intent,
    collect,
    is_no_redraft,
    render,
)
from test_drafting_support import (
    StubIntent,
    add_feedback,
    add_message,
    add_thread,
    day,
    seed_world,
)

REAL_NOTES = [
    "already replied to her",
    "I already booked with him, it's just I used my other email to book the call",
    "Asif is my brother he has forwarded this, and I have asked him to respond",
]


def stored(conn):
    return conn.execute(
        "select d.feedback, fl.intent, fl.model, fl.prompt_version from feedback_labels fl "
        "join decisions d on d.id = fl.decision_id order by d.feedback"
    ).fetchall()


@pytest.mark.parametrize("note", REAL_NOTES)
def test_plain_language_reasons_are_ignore_reasons_via_the_model(note):
    model = StubIntent("ignore_reason")
    assert classify_intent(note, model=model) == "ignore_reason"
    assert len(model.calls) == 1
    payload = model.calls[0]
    assert payload.prompt_version == PROMPT_VERSION == "intent-v1"
    assert f"<note>\n{note}\n</note>" == payload.user
    assert "ignore_reason" in payload.system and "instruction" in payload.system


def test_prefix_fast_path_needs_no_model():
    boom = StubIntent(error=AssertionError("must not be called"))
    assert classify_intent("ignore: family matter", model=boom) == "ignore_reason"
    assert classify_intent("From now on never draft for school", model=boom) == "instruction"
    assert classify_intent("  ", model=boom) == "answer"
    assert boom.calls == []


def test_a_model_error_falls_back_to_answer():
    broken = StubIntent(error=RuntimeError("API down"))
    assert classify_intent("already replied to her", model=broken) == "answer"
    assert len(broken.calls) == 1


def test_the_default_model_is_used_when_none_is_given(monkeypatch):
    from relay import preferences

    monkeypatch.setattr(preferences, "default_intent_model", lambda: StubIntent("instruction"))
    assert classify_intent("keep it brief with the Acme team") == "instruction"


def test_classify_by_prefix():
    assert classify("ignore: family matter") == "ignore_reason"
    assert classify("Skip these") == "ignore_reason"
    assert classify("  No draft needed") == "ignore_reason"
    assert classify("Don’t reply to recruiters") == "ignore_reason"
    assert classify("do not answer") == "ignore_reason"
    assert classify("not needed") == "ignore_reason"
    assert classify("stop drafting these") == "ignore_reason"
    assert classify("from now on never draft for school emails") == "instruction"
    assert classify("In future, keep it short") == "instruction"
    assert classify("never reply to cold outreach") == "instruction"
    assert classify("Always cc Sam") == "instruction"
    assert classify("Thursday at 3pm works, room Orion") == "answer"
    # whole words only
    assert classify("Skipping lunch is fine, Thursday works") == "answer"
    assert classify("Stopover in Paris on Friday") == "answer"
    # a bare ignore decision with other text is still a reason
    assert classify("family matter", label="ignore") == "ignore_reason"
    assert is_no_redraft("ignore: x") and is_no_redraft("always cc Sam")
    assert not is_no_redraft("Friday instead")


def test_collect_classifies_the_three_kinds_and_puts_instructions_first(conn):
    w = seed_world(conn)
    answer = add_feedback(conn, w.thread, "respond", "Friday 2pm, room Orion", day(5))
    reason = add_feedback(conn, w.thread, "ignore", "ignore: family matter", day(4))
    rule = add_feedback(conn, w.thread, "ignore", "from now on never draft for school", day(1))

    prefs = collect(conn, "me@example.test", model=StubIntent("answer"))

    assert [(p.kind, p.decision_id) for p in prefs] == [
        ("instruction", rule.id),  # oldest, but instructions come first
        ("answer", answer.id),  # then newest first
        ("ignore_reason", reason.id),
    ]
    first = prefs[0]
    assert first.text == "from now on never draft for school"
    assert first.counterpart == "alice@example.test"
    assert first.thread_subject == "Planning sync"
    assert first.created_at == day(1)


def test_counterpart_specific_items_come_before_newer_ones(conn):
    w = seed_world(conn)
    bob_thread = add_thread(conn, w.me, "t-bob", "Lunch")
    add_message(
        conn, w.me, bob_thread, "b1", "inbound", day(0), "Lunch?", from_email="bob@example.test"
    )
    add_message(
        conn, w.me, bob_thread, "b2", "outbound", day(1), "Sure", to_emails=["bob@example.test"]
    )
    add_feedback(conn, bob_thread, "respond", "newer note about bob", day(9))
    add_feedback(conn, w.thread, "respond", "older note about alice", day(2))

    assert [p.text for p in collect(conn, "me@example.test")] == [
        "newer note about bob",
        "older note about alice",
    ]
    by_alice = collect(conn, "me@example.test", "Alice <ALICE@example.test>")
    assert [p.text for p in by_alice] == ["older note about alice", "newer note about bob"]
    # an instruction still beats a counterpart match
    add_feedback(conn, bob_thread, "ignore", "never draft for bob", day(0))
    assert collect(conn, "me@example.test", "alice@example.test")[0].text == "never draft for bob"


def test_machine_feedback_and_empty_feedback_are_excluded(conn):
    w = seed_world(conn)
    add_feedback(conn, w.thread, "respond", "backfill similarity=0.41", day(1))
    add_feedback(conn, w.thread, "ignore", "answered in Gmail", day(2))
    add_feedback(conn, w.thread, "ignore", "Answered in Gmail (short)", day(2))
    add_feedback(conn, w.thread, "ignore", "   ", day(3))
    add_feedback(conn, w.thread, "ignore", None, day(3))
    add_feedback(conn, w.thread, "ignore", "ignore: real reason", day(4))
    # accept / edit rows never count, whatever they carry
    draft = repo.insert_draft(conn, Draft(thread_id=w.thread.id, kind="reply", body="b"))
    repo.insert_decision(
        conn, Decision(draft_id=draft.id, label="edit", final_body="x", feedback="never")
    )

    assert [p.text for p in collect(conn)] == ["ignore: real reason"]


def test_window_account_limit_and_as_of(conn):
    w = seed_world(conn)
    other = add_thread(conn, w.me2, "t-other", "Other mailbox")
    add_feedback(conn, w.thread, "ignore", "ignore: ancient", day(-400))
    add_feedback(conn, w.thread, "ignore", "ignore: one", day(1))
    add_feedback(conn, other, "ignore", "ignore: other account", day(2))
    add_feedback(conn, w.thread, "ignore", "ignore: three", day(3))

    assert {p.text for p in collect(conn)} == {
        "ignore: one",
        "ignore: other account",
        "ignore: three",
    }
    assert {p.text for p in collect(conn, "ME@example.test")} == {"ignore: one", "ignore: three"}
    assert [p.text for p in collect(conn, limit=1)] == ["ignore: three"]
    assert [p.text for p in collect(conn, as_of=day(2.5))] == [
        "ignore: other account",
        "ignore: one",
    ]
    assert {p.text for p in collect(conn, since_days=100000, as_of=day(0))} == {"ignore: ancient"}


def test_render():
    assert render([]) == ""
    when = dt.datetime(2026, 9, 3, tzinfo=dt.UTC)
    out = render(
        [
            Preference("instruction", "from now on  never\ndraft for school", when, None, "S"),
            Preference("answer", "Friday", when, "alice@example.test", "Planning sync"),
        ]
    )
    assert out.splitlines() == [
        "What the user has told the agent:",
        "- 2026-09-03 instruction: from now on never draft for school",
        "- 2026-09-03 answer [alice@example.test]: Friday",
    ]


def test_collect_uses_stored_labels_over_the_prefix_rules(conn):
    w = seed_world(conn)
    # Looks like an ignore by prefix, but the stored label says it was an answer.
    d = add_feedback(conn, w.thread, "respond", "Stop by Thursday at 3", day(2))
    conn.execute("insert into feedback_labels (decision_id, intent) values (%s, 'answer')", (d.id,))
    spy = StubIntent("ignore_reason", error=AssertionError("no model call expected"))

    (p,) = collect(conn, "me@example.test", model=spy)

    assert p.kind == "answer" and spy.calls == []
    assert conn.execute("select count(*) from feedback_labels").fetchone() == (1,)


def test_collect_labels_old_rows_once_and_stores_them(conn):
    w = seed_world(conn)
    for i, note in enumerate(REAL_NOTES):
        add_feedback(conn, w.thread, "respond", note, day(i))
    add_feedback(conn, w.thread, "ignore", "ignore: family matter", day(5))
    add_feedback(conn, w.thread, "respond", "Friday 2pm works", day(6))
    model = StubIntent({**dict.fromkeys(REAL_NOTES, "ignore_reason"), "Friday 2pm works": "answer"})

    prefs = collect(conn, "me@example.test", model=model)

    kinds = {p.text: p.kind for p in prefs}
    assert kinds["Friday 2pm works"] == "answer"
    assert all(kinds[n] == "ignore_reason" for n in REAL_NOTES)
    assert kinds["ignore: family matter"] == "ignore_reason"
    assert len(model.calls) == 4  # the prefix row needed none
    rows = stored(conn)
    assert len(rows) == 5
    assert ("ignore: family matter", "ignore_reason", None, "prefix") in rows
    assert ("Friday 2pm works", "answer", "stub-intent", "intent-v1") in rows

    # second call: everything is labelled, nothing is classified again
    again = collect(conn, "me@example.test", model=model)
    assert {p.text: p.kind for p in again} == kinds
    assert len(model.calls) == 4 and len(stored(conn)) == 5


def test_a_lost_label_race_is_not_an_error(conn, monkeypatch):
    w = seed_world(conn)
    d = add_feedback(conn, w.thread, "respond", "already replied to her", day(1))

    class Racing(StubIntent):
        def invoke(self, payload):  # another run labels the decision while we are in the model
            conn.execute(
                "insert into feedback_labels (decision_id, intent) values (%s, 'ignore_reason')",
                (d.id,),
            )
            return super().invoke(payload)

    (p,) = collect(conn, model=Racing("ignore_reason"))
    assert p.kind == "ignore_reason"
    assert conn.execute("select count(*) from feedback_labels").fetchone() == (1,)


def test_collect_with_a_failing_model_shows_answers_and_stores_nothing(conn):
    w = seed_world(conn)
    add_feedback(conn, w.thread, "respond", "already replied to her", day(1))
    add_feedback(conn, w.thread, "respond", "handled by my assistant", day(2))
    add_feedback(conn, w.thread, "ignore", "family matter", day(3))
    broken = StubIntent(error=RuntimeError("API down"))

    prefs = collect(conn, model=broken)

    assert {p.text: p.kind for p in prefs} == {
        "already replied to her": "answer",
        "handled by my assistant": "answer",
        "family matter": "ignore_reason",  # an ignore decision is never an answer
    }
    assert len(broken.calls) == 1  # one failure stops further calls in this run
    assert stored(conn) == []
    # and a later call with a working model labels them
    ok = StubIntent("ignore_reason")
    assert {p.kind for p in collect(conn, model=ok)} == {"ignore_reason"}
    assert len(stored(conn)) == 3


def test_labels_are_append_only(conn):
    w = seed_world(conn)
    add_feedback(conn, w.thread, "ignore", "ignore: x", day(1))
    collect(conn)
    with pytest.raises(psycopg.errors.RestrictViolation):
        conn.execute("update feedback_labels set intent = 'answer'")
