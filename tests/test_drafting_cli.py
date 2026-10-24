"""`relay draft` sub-app: pending candidates and the terminal review loop (stub models)."""

from __future__ import annotations

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from typer.testing import CliRunner

from relay import repo
from relay.drafting import cli
from relay.drafting.graph import build_graph
from relay.models import Decision, Draft, TriageDecision
from test_drafting_support import (
    StubDraftModel,
    StubGmail,
    StubGmailDelete,
    StubIntent,
    StubJudge,
    add_feedback,
    add_message,
    add_thread,
    day,
    seed_world,
)

runner = CliRunner()


@pytest.fixture
def wired(conn, fresh_db, monkeypatch):
    """The CLI against the test database with stub models; returns (world, gmail, judge)."""
    _, url = fresh_db
    w = seed_world(conn)
    gmail, judge = StubGmail(), StubJudge()
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    monkeypatch.setattr(
        cli,
        "_make_graph",
        lambda c: build_graph(
            c,
            StubDraftModel(),
            judge,
            gmail,
            checkpointer=InMemorySaver(),
            delete_gmail_draft=StubGmailDelete(),
        ),
    )
    monkeypatch.delenv("VISUAL", raising=False)
    monkeypatch.delenv("EDITOR", raising=False)
    return w, gmail, judge


def invoke(w, *args, **kw):
    return runner.invoke(cli.app, ["run", "--thread-id", str(w.thread.id), *args], **kw)


def decisions(conn, w):
    return conn.execute(
        "select label, final_body, edit_category from decisions "
        f"where draft_id <> '{w.past_draft.id}' order by created_at, id"
    ).fetchall()


def test_run_accept(conn, wired):
    w, gmail, _ = wired
    result = invoke(w, input="a\n")
    assert result.exit_code == 0, result.output
    assert "Re: Planning sync" in result.output and "Thursday works for me" in result.output
    assert "decision " in result.output and "accept" in result.output
    assert "gmail draft: gmail-draft-1" in result.output
    assert [d[0] for d in decisions(conn, w)] == ["accept"]
    assert len(gmail.calls) == 1


def test_run_no_gmail(conn, wired):
    w, gmail, _ = wired
    result = invoke(w, "--no-gmail", input="a\n")
    assert result.exit_code == 0, result.output
    assert "skipped (--no-gmail)" in result.output
    assert gmail.calls == [] and [d[0] for d in decisions(conn, w)] == ["accept"]


def test_run_edit_without_an_editor_reads_stdin(conn, wired):
    w, gmail, judge = wired
    result = invoke(w, input="e\nThursday 3pm works.\nSee you in Orion.\n.\n")
    assert result.exit_code == 0, result.output
    ((label, body, category),) = decisions(conn, w)
    assert (label, body, category) == (
        "edit",
        "Thursday 3pm works.\nSee you in Orion.",
        "missing_context",
    )
    assert "edit category: missing_context" in result.output
    assert gmail.calls[-1]["body"] == body and len(judge.calls) == 1


def test_run_edit_in_the_editor(conn, wired, monkeypatch, tmp_path):
    w, gmail, _ = wired
    script = tmp_path / "ed.sh"
    script.write_text('#!/bin/sh\nprintf "Edited in the editor.\\n" > "$1"\n')
    script.chmod(0o755)
    monkeypatch.setenv("EDITOR", str(script))
    result = invoke(w, input="e\n")
    assert result.exit_code == 0, result.output
    assert decisions(conn, w)[0][:2] == ("edit", "Edited in the editor.")


def test_run_respond_then_ignore(conn, wired):
    w, gmail, _ = wired
    result = invoke(w, input="r\nMake it shorter\ni\n")
    assert result.exit_code == 0, result.output
    assert [d[0] for d in decisions(conn, w)] == ["respond", "ignore"]
    assert "(draft 2)" in result.output
    assert len(gmail.calls) == 2  # one Gmail draft per round; the ignore removed the last


def test_run_respond_with_an_ignore_reason_stops_without_a_redraft(conn, wired):
    w, gmail, _ = wired
    result = invoke(w, input="r\nignore: family matter\n")
    assert result.exit_code == 0, result.output
    assert "tell the agent why to drop this" in result.output  # the card tells the user how
    assert "Reason logged; no further draft." in result.output
    assert "(draft 2)" not in result.output
    assert len(gmail.calls) == 1  # saved when drafted, removed by the ignore
    assert conn.execute(
        f"select label, feedback from decisions where draft_id <> '{w.past_draft.id}'"
    ).fetchall() == [("ignore", "ignore: family matter")]


def test_prefs_prints_what_the_user_has_told_the_agent(conn, wired):
    w, _, _ = wired
    empty = runner.invoke(cli.app, ["prefs", "--email", "me@example.test"])
    assert empty.exit_code == 0, empty.output
    assert "What the user has told the agent" not in empty.output
    assert "Nothing yet" in empty.output

    add_feedback(conn, w.thread, "ignore", "ignore: family matter", day(1))
    add_feedback(conn, w.thread, "ignore", "from now on never draft for school", day(0))
    result = runner.invoke(
        cli.app, ["prefs", "--email", "me@example.test", "--counterpart", "alice@example.test"]
    )
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "What the user has told the agent:"
    assert lines[1:] == [
        "- 2026-09-01 instruction [alice@example.test]: from now on never draft for school",
        "- 2026-09-02 ignore_reason [alice@example.test]: ignore: family matter",
    ]
    other = runner.invoke(cli.app, ["prefs", "--email", "nobody@example.test"])
    assert "Nothing yet" in other.output


def test_prefs_labels_plain_language_notes_with_the_model(conn, wired, monkeypatch):
    from relay import preferences

    w, _, _ = wired
    add_feedback(conn, w.thread, "respond", "already replied to her", day(1))
    stub = StubIntent("ignore_reason")
    monkeypatch.setattr(preferences, "default_intent_model", lambda: stub)

    result = runner.invoke(cli.app, ["prefs", "--email", "me@example.test"])

    assert result.exit_code == 0, result.output
    assert (
        "- 2026-09-02 ignore_reason [alice@example.test]: already replied to her" in result.output
    )
    assert conn.execute("select intent from feedback_labels").fetchall() == [("ignore_reason",)]
    assert "may call the model" in runner.invoke(cli.app, ["prefs", "--help"]).output.replace(
        "\n", " "
    )


def test_run_rejects_unknown_letters_and_hides_respond_on_the_last_round(conn, wired):
    w, _, _ = wired
    result = invoke(w, input="x\nr\nmore\nr\nmore\nr\ni\n")
    assert result.exit_code == 0, result.output
    assert "Pick one of the letters shown." in result.output
    # round 3 offers no respond; the stray 'r' is refused and 'i' ends the run
    assert [d[0] for d in decisions(conn, w)] == ["respond", "respond", "ignore"]


def _triage(conn, w, message, label, created_at, reason="r"):
    repo.insert_triage_decision(
        conn,
        TriageDecision(message_id=message.id, account_id=w.me.id, label=label,
                       reason=reason, created_at=created_at),
    )  # fmt: skip


def _silent_thread(conn, w):
    """A second thread where the user spoke last (a follow-up candidate)."""
    t = add_thread(conn, w.me, "t-silent", "Quiet thread")
    add_message(conn, w.me, t, "s1", "inbound", day(0), "Hello?")
    s2 = add_message(conn, w.me, t, "s2", "outbound", day(1), "Here is the proposal.")
    return t, s2


def test_pending_returns_both_kinds_one_per_thread(conn):
    w = seed_world(conn)
    _, s2 = _silent_thread(conn, w)
    _triage(conn, w, w.m3, "draft_reply", day(3.1), "Alice asks about Thursday")
    _triage(conn, w, s2, "draft_followup", day(9), "silent for a week")
    _triage(conn, w, w.m1, "notify", day(1))  # not a draft label
    # a later triage supersedes an earlier draft_reply on the same message
    _triage(conn, w, w.m1, "draft_reply", day(0.1))
    _triage(conn, w, w.m1, "ignore", day(0.2))

    found = cli.pending_candidates(conn, "me@example.test")
    assert [(c.kind, c.message_id) for c in found] == [("followup", s2.id), ("reply", w.m3.id)]
    assert found[1].subject == "Planning sync" and found[1].reason == "Alice asks about Thursday"
    assert found[1].from_email == "alice@example.test" and found[1].decided_at == day(3.1)

    with pytest.raises(ValueError, match="unknown account"):
        cli.pending_candidates(conn, "nobody@example.test")


def test_pending_drops_a_followup_on_a_closed_thread(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-closed", "Role at Acme")
    add_message(conn, w.me, t, "c1", "inbound", day(0), "We regret to inform you the role is gone.")
    c2 = add_message(
        conn, w.me, t, "c2", "outbound", day(1), "Understood, thanks for letting me know."
    )
    _triage(conn, w, c2, "draft_followup", day(9), "silent for a week")
    assert cli.pending_candidates(conn, "me@example.test") == []


def test_pending_drops_a_followup_on_a_capped_thread_but_keeps_one_nudge(conn):
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-nudged", "Proposal")
    add_message(conn, w.me, t, "n1", "inbound", day(0), "Send me the proposal.")
    add_message(conn, w.me, t, "n2", "outbound", day(1), "Here is the proposal.")
    n3 = add_message(conn, w.me, t, "n3", "outbound", day(8), "Any thoughts on the proposal?")
    _triage(conn, w, n3, "draft_followup", day(15))
    assert [c.message_id for c in cli.pending_candidates(conn, "me@example.test")] == [n3.id]

    n4 = add_message(conn, w.me, t, "n4", "outbound", day(15), "Following up once more.")
    _triage(conn, w, n4, "draft_followup", day(22))
    assert cli.pending_candidates(conn, "me@example.test") == []


def test_pending_keeps_the_latest_decision_per_thread(conn):
    w = seed_world(conn)
    # m1 is buried by the user's own reply m2, so only m3 (newer decision) qualifies anyway
    _triage(conn, w, w.m1, "draft_reply", day(0.1))
    _triage(conn, w, w.m3, "draft_reply", day(3.1))
    found = cli.pending_candidates(conn, "me@example.test")
    assert [c.message_id for c in found] == [w.m3.id]


def test_pending_excludes_a_thread_the_user_already_replied_to(conn):
    w = seed_world(conn)
    _triage(conn, w, w.m3, "draft_reply", day(3.1))
    assert len(cli.pending_candidates(conn, "me@example.test")) == 1
    # a Gmail draft and an emoji reaction after m3 are not a reply
    add_message(conn, w.me, w.thread, "d2", "outbound", day(3.2), "wip", labels=["DRAFT"])
    add_message(conn, w.me, w.thread, "r2", "outbound", day(3.3), "\U0001f44d")
    assert len(cli.pending_candidates(conn, "me@example.test")) == 1
    # the user's real reply removes it
    add_message(conn, w.me, w.thread, "m4", "outbound", day(3.5), "Thursday works.")
    assert cli.pending_candidates(conn, "me@example.test") == []


def test_pending_excludes_a_thread_answered_from_the_other_account(conn):
    w = seed_world(conn)
    _triage(conn, w, w.m3, "draft_reply", day(3.1))
    other = add_thread(conn, w.me2, "t-other", "Quick note")
    # sent BEFORE the triggering message, or to someone else: still pending
    add_message(conn, w.me2, other, "x0", "outbound", day(2.9), "Earlier note.")
    add_message(
        conn, w.me2, other, "x1", "outbound", day(3.5), "Hi Bob.", to_emails=["bob@example.test"]
    )
    assert len(cli.pending_candidates(conn, "me@example.test")) == 1
    # a draft or reaction to Alice is not an answer
    add_message(conn, w.me2, other, "x2", "outbound", day(3.6), "wip", labels=["DRAFT"])
    assert len(cli.pending_candidates(conn, "me@example.test")) == 1
    # a real mail to Alice from the other account, `Name <addr>` format, answers it
    add_message(
        conn, w.me2, other, "x3", "outbound", day(3.7), "Thursday works.",
        to_emails=["Alice Smith <Alice@example.test>"],
    )  # fmt: skip
    assert cli.pending_candidates(conn, "me@example.test") == []


def test_pending_excludes_an_already_drafted_message(conn):
    w = seed_world(conn)
    t, s2 = _silent_thread(conn, w)
    _triage(conn, w, w.m3, "draft_reply", day(3.1))
    _triage(conn, w, s2, "draft_followup", day(9))
    assert len(cli.pending_candidates(conn, "me@example.test")) == 2

    # a draft triggered by that message
    repo.insert_draft(
        conn, Draft(thread_id=w.thread.id, trigger_message_id=w.m3.id, kind="reply", body="b")
    )
    assert [c.kind for c in cli.pending_candidates(conn, "me@example.test")] == ["followup"]

    # a followup is also covered by any draft on the thread created after the decision
    repo.insert_draft(
        conn, Draft(thread_id=t.id, kind="followup", body="early", created_at=day(8))
    )  # before the decision at day 9: still pending
    assert [c.kind for c in cli.pending_candidates(conn, "me@example.test")] == ["followup"]
    repo.insert_draft(conn, Draft(thread_id=t.id, kind="followup", body="f", created_at=day(10)))
    assert cli.pending_candidates(conn, "me@example.test") == []


def ignored_thread_world(conn):
    """The live bug: inbound A, B, C; triage draft_reply on B and notify on C; both drafts
    were keyed to C (the latest inbound); the user responded, then ignored."""
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-ignored", "Dropped thread")
    a = add_message(conn, w.me, t, "ig-a", "inbound", day(10), "First")
    b = add_message(conn, w.me, t, "ig-b", "inbound", day(12), "Second")
    c = add_message(conn, w.me, t, "ig-c", "inbound", day(13), "Third")
    _triage(conn, w, a, "ignore", day(10.1))
    _triage(conn, w, b, "draft_reply", day(12.1))
    _triage(conn, w, c, "notify", day(13.1))
    d1 = repo.insert_draft(
        conn, Draft(thread_id=t.id, trigger_message_id=c.id, kind="reply", body="1",
                    created_at=day(13.2)),
    )  # fmt: skip
    d2 = repo.insert_draft(
        conn, Draft(thread_id=t.id, trigger_message_id=c.id, kind="reply", body="2",
                    created_at=day(13.4)),
    )  # fmt: skip
    repo.insert_decision(
        conn, Decision(draft_id=d1.id, label="respond", feedback="drop it", created_at=day(13.3))
    )
    repo.insert_decision(
        conn, Decision(draft_id=d2.id, label="ignore", feedback="drop it", created_at=day(13.5))
    )
    return w, t, d1, d2


def test_pending_excludes_a_thread_drafted_under_another_trigger_and_ignored(conn):
    w, t, d1, d2 = ignored_thread_world(conn)
    assert cli.pending_candidates(conn, "me@example.test") == []

    # a new inbound after the ignore, triaged for a reply, makes the thread eligible again
    d = add_message(conn, w.me, t, "ig-d", "inbound", day(15), "Fourth")
    _triage(conn, w, d, "draft_reply", day(15.1))
    found = cli.pending_candidates(conn, "me@example.test")
    assert [(c.thread_id, c.message_id) for c in found] == [(t.id, d.id)]


def test_pending_ignore_rule_alone_and_reaction_or_draft_do_not_reopen(conn):
    """No draft is newer than the trigger message, so only the ignore rule can exclude."""
    w = seed_world(conn)
    t = add_thread(conn, w.me, "t-ig2", "Dropped")
    b = add_message(conn, w.me, t, "ig2-b", "inbound", day(12), "Second")
    old = repo.insert_draft(
        conn, Draft(thread_id=t.id, trigger_message_id=b.id, kind="reply", body="x",
                    created_at=day(11)),
    )  # fmt: skip
    # E has no draft keyed to it and the draft above predates it
    e = add_message(conn, w.me, t, "ig2-e", "inbound", day(12.5), "Third")
    _triage(conn, w, e, "draft_reply", day(12.6))
    repo.insert_decision(conn, Decision(draft_id=old.id, label="ignore", created_at=day(13)))
    assert cli.pending_candidates(conn, "me@example.test") == []
    # a Gmail draft and a reaction after the ignore are not new inbound mail
    add_message(conn, w.me, t, "ig2-x", "inbound", day(14), "wip", labels=["DRAFT"])
    assert cli.pending_candidates(conn, "me@example.test") == []
    # an accept as the latest decision does not block
    repo.insert_decision(conn, Decision(draft_id=old.id, label="accept", created_at=day(14.5)))
    assert len(cli.pending_candidates(conn, "me@example.test")) == 1


def test_pending_command_output(conn, fresh_db, monkeypatch):
    _, url = fresh_db
    w = seed_world(conn)
    repo.insert_triage_decision(
        conn,
        TriageDecision(message_id=w.m3.id, account_id=w.me.id, label="draft_reply", reason="why"),
    )
    monkeypatch.setattr(cli.db, "connect", lambda: psycopg.connect(url, autocommit=True))
    result = runner.invoke(cli.app, ["pending", "--email", "me@example.test"])
    assert result.exit_code == 0, result.output
    assert f"reply    {w.thread.id}" in result.output and "Planning sync" in result.output
    assert "1 thread(s) waiting for a draft" in result.output
