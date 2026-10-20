"""A reply sent from the other Gmail account, in another thread, still answers the card."""

from __future__ import annotations

import pytest

from relay import watch
from relay.drafting import answered
from test_drafting_support import StubJudge, add_message, add_thread, day, seed_world
from test_watch_resolve import (  # noqa: F401  (isolated is the autouse fixture)
    LG,
    DeleteHttp,
    cycle,
    decisions,
    isolated,
    put_state,
    saved_entry,
    seed_draft,
)

CROSS = "Thursday works, I booked the Orion room for us at 3pm."


def other_thread(conn, w, key="t-other"):
    """A thread in the second account, where the user writes to Alice on her own."""
    return add_thread(conn, w.me2, key, "Quick note")


def test_cross_account_reply_resolves_the_card(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    t = other_thread(conn, w)
    sent = add_message(conn, w.me2, t, "x1", "outbound", day(3.5), CROSS)
    http = DeleteHttp()

    report = cycle(conn, http, StubJudge())

    ((label, final, category, feedback, source, judged, diff),) = decisions(conn)
    assert label == "edit" and final == CROSS and source == "inbox"
    assert feedback.startswith("answered in Gmail (other account/thread)")
    assert str(t.id) in feedback and "me2@example.test" in feedback
    assert http.deletes == [f"http://localhost:2024/threads/{LG}"]
    assert saved_entry(w)["card_closed"] is True and report.errors == []
    assert sent.id  # the other-thread message is not touched


def test_same_thread_reply_still_wins_with_the_plain_feedback(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me2, other_thread(conn, w), "x1", "outbound", day(3.4), CROSS)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), CROSS)
    cycle(conn, DeleteHttp(), StubJudge())
    ((_, _, _, feedback, *_),) = decisions(conn)
    assert feedback == "answered in Gmail"


def test_mail_before_the_draft_does_not_resolve(conn):
    w = seed_world(conn)
    seed_draft(conn, w)  # draft created at day 3.2
    put_state(w)
    add_message(conn, w.me2, other_thread(conn, w), "x1", "outbound", day(3.1), CROSS)
    http = DeleteHttp()
    cycle(conn, http, StubJudge())
    assert decisions(conn) == [] and http.deletes == []


def test_mail_to_someone_else_does_not_resolve(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(
        conn, w.me2, other_thread(conn, w), "x1", "outbound", day(3.5), CROSS,
        to_emails=["bob@example.test"],
    )  # fmt: skip
    cycle(conn, DeleteHttp(), StubJudge())
    assert decisions(conn) == []


def test_dry_run_writes_nothing_for_a_cross_account_reply(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me2, other_thread(conn, w), "x1", "outbound", day(3.5), CROSS)
    state = watch.load_state(watch.state_path(), watch_now())
    resolutions, errors = watch.resolve_answered(
        conn, http=DeleteHttp(), state=state, judge_model=StubJudge(), dry_run=True
    )
    assert len(resolutions) == 1 and errors == [] and decisions(conn) == []


def watch_now():
    from test_watch_run_once import NOW

    return NOW


# --- the shared helper ---------------------------------------------------------


def test_counterparts_are_inbound_senders_plus_person_siblings(conn):
    w = seed_world(conn)
    conn.execute(
        "insert into person_emails (email, person_id) values ('alice@work.test', %s)",
        (w.person,),
    )
    add_message(
        conn, w.me, w.thread, "m9", "inbound", day(4), "hi", from_email="Carol <Carol@Example.test>"
    )
    assert answered.counterpart_emails(conn, w.thread.id) == [
        "alice@example.test",
        "alice@work.test",
        "carol@example.test",
    ]


@pytest.mark.parametrize(
    "to, cc, hit",
    [
        (["Alice Smith <Alice@Example.test>"], None, True),
        (["ALICE@example.test"], None, True),
        (["bob@example.test"], ["Alice <alice@example.test>"], True),
        (["bob@example.test"], None, False),
        (["malice@example.test"], None, False),
    ],
)
def test_user_replied_after_matches_bare_and_named_recipients(conn, to, cc, hit):
    w = seed_world(conn)
    t = other_thread(conn, w)
    add_message(conn, w.me2, t, "x1", "outbound", day(5), CROSS, to_emails=to, cc_emails=cc)
    found = answered.user_replied_after(
        conn, counterpart_emails=["alice@example.test"], after=day(3)
    )
    assert (found is not None) is hit
    if hit:
        assert found.thread_id == t.id and found.body_text == CROSS


def test_user_replied_after_skips_drafts_reactions_and_excluded_thread(conn):
    w = seed_world(conn)
    t = other_thread(conn, w)
    add_message(conn, w.me2, t, "x1", "outbound", day(5), "wip draft", labels=["DRAFT"])
    add_message(conn, w.me2, t, "x2", "outbound", day(5.1), "\U0001f44d")
    kw = {"counterpart_emails": ["alice@example.test"], "after": day(3)}
    assert answered.user_replied_after(conn, **kw) is None
    first = add_message(conn, w.me2, t, "x3", "outbound", day(6), CROSS)
    add_message(conn, w.me2, t, "x4", "outbound", day(7), "Later still.")
    assert answered.user_replied_after(conn, **kw).id == first.id
    assert answered.user_replied_after(conn, **kw, exclude_thread_id=t.id) is None
    assert answered.user_replied_after(conn, counterpart_emails=[], after=day(3)) is None
