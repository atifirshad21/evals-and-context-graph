"""The watch loop and ask-first held drafts: a held card has no Gmail draft to compare."""

from __future__ import annotations

from datetime import UTC, datetime

from relay import watch
from relay.drafting.gmail_sync import log_gmail_draft
from test_drafting_support import StubGmailDelete, StubJudge, add_message, day, seed_world
from test_watch_resolve import DeleteHttp, cycle, decisions, put_state, saved_entry, seed_draft
from test_watch_run_once import isolated  # noqa: F401  (autouse fixture)


def test_a_held_entry_is_skipped_by_the_gmail_answer_resolver(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", None, "held")
    put_state(w)
    # the user wrote to Alice by hand after the draft; with a Gmail draft this would resolve
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), "Totally different reply text.")
    delete, http = StubGmailDelete(), DeleteHttp()

    report = cycle(conn, http, StubJudge(), delete)

    assert report.errors == []
    assert decisions(conn) == []
    assert report.resolved_subjects == [] and "answered in Gmail" not in report.as_text()
    assert delete.calls == [] and http.deletes == []
    entry = saved_entry(w)
    assert "resolved_at" not in entry and not entry.get("card_closed")


def test_the_cycle_counts_held_cards(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", None, "held")
    put_state(w)

    report = cycle(conn, DeleteHttp(), StubJudge())

    assert report.held == 1
    assert "held (questions first, not in Gmail yet): 1" in report.as_text()


def test_a_card_whose_gmail_draft_exists_is_not_counted_as_held(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", None, "held")
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    put_state(w)

    report = cycle(conn, DeleteHttp(), StubJudge())

    assert report.held == 0 and "held (" not in report.as_text()


def test_submitted_lines_mark_held_drafts():
    report = watch.WatchReport(at=datetime(2025, 1, 1, tzinfo=UTC))
    report.submitted = [
        watch.Submission("t1", "reply", "Planning sync", held=True),
        watch.Submission("t2", "reply", "Lunch"),
    ]
    text = report.as_text()
    assert 'submitted 2: reply "Planning sync" (questions first); reply "Lunch"' in text
