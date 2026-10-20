"""Preference memory: classification, ordering, exclusions, rendering."""

from __future__ import annotations

import datetime as dt

from relay import repo
from relay.models import Decision, Draft
from relay.preferences import Preference, classify, collect, is_no_redraft, render
from test_drafting_support import add_feedback, add_message, add_thread, day, seed_world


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

    prefs = collect(conn, "me@example.test")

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
