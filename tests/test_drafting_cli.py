"""`relay draft` sub-app: pending candidates and the terminal review loop (stub models)."""

from __future__ import annotations

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from typer.testing import CliRunner

from relay import repo
from relay.drafting import cli
from relay.drafting.graph import build_graph
from relay.models import Draft, TriageDecision
from test_drafting_support import StubDraftModel, StubGmail, StubJudge, day, seed_world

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
        lambda c: build_graph(c, StubDraftModel(), judge, gmail, checkpointer=InMemorySaver()),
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
    assert gmail.calls[0]["body"] == body and len(judge.calls) == 1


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
    assert gmail.calls == []


def test_run_rejects_unknown_letters_and_hides_respond_on_the_last_round(conn, wired):
    w, _, _ = wired
    result = invoke(w, input="x\nr\nmore\nr\nmore\nr\ni\n")
    assert result.exit_code == 0, result.output
    assert "Pick one of the letters shown." in result.output
    # round 3 offers no respond; the stray 'r' is refused and 'i' ends the run
    assert [d[0] for d in decisions(conn, w)] == ["respond", "respond", "ignore"]


def test_pending_lists_triaged_threads_without_a_draft(conn):
    w = seed_world(conn)

    def triage(message, label, created_at, reason="r"):
        repo.insert_triage_decision(
            conn,
            TriageDecision(message_id=message.id, account_id=w.me.id, label=label,
                           reason=reason, created_at=created_at),
        )  # fmt: skip

    triage(w.m3, "draft_reply", day(3.1), "Alice asks about Thursday")
    triage(w.m2, "draft_followup", day(9), "silent for a week")
    triage(w.m1, "notify", day(1))  # not a draft label
    # a later triage supersedes an earlier draft_reply on the same message
    triage(w.m1, "draft_reply", day(0.1))
    triage(w.m1, "ignore", day(0.2))

    found = cli.pending_candidates(conn, "me@example.test")
    assert [(c.kind, c.message_id) for c in found] == [("followup", w.m2.id), ("reply", w.m3.id)]
    assert found[1].subject == "Planning sync" and found[1].reason == "Alice asks about Thursday"

    # once a draft was triggered by that message it is no longer pending
    repo.insert_draft(
        conn, Draft(thread_id=w.thread.id, trigger_message_id=w.m3.id, kind="reply", body="b")
    )
    assert [c.kind for c in cli.pending_candidates(conn, "me@example.test")] == ["followup"]

    with pytest.raises(ValueError, match="unknown account"):
        cli.pending_candidates(conn, "nobody@example.test")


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
