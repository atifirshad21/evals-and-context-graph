"""`relay draft gmail-sync`: reconcile Gmail drafts with the decision log (stubs, no Gmail)."""

from __future__ import annotations

import psycopg
from typer.testing import CliRunner

from relay import repo, watch
from relay.drafting import cli, gmail_sync
from relay.drafting.gmail_sync import current_gmail_draft_id, log_gmail_draft
from relay.models import Decision
from test_drafting_support import StubGmail, StubGmailDelete, add_message, day, seed_world
from test_watch_resolve import DRAFT_BODY, put_state, seed_draft
from test_watch_run_once import NOW, isolated  # noqa: F401  (autouse fixture)

runner = CliRunner()


def state():
    return watch.load_state(watch.state_path(), NOW)


def actions(conn, draft_id):
    return [
        r[0]
        for r in conn.execute(
            "select action from gmail_drafts where draft_id = %s order by created_at, id",
            (draft_id,),
        )
    ]


def reconcile(conn, create=None, delete=None, dry_run=False):
    create = create or StubGmail(numbered=True)
    delete = delete or StubGmailDelete()
    report = gmail_sync.reconcile(
        conn, state(), dry_run=dry_run, create_gmail_draft=create, delete_gmail_draft=delete
    )
    return report, create, delete


def test_a_waiting_card_without_a_gmail_draft_gets_one(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    put_state(w)

    report, create, delete = reconcile(conn)

    assert report.errors == [] and report.created == ["Planning sync"] and report.deleted == []
    assert create.calls == [
        {
            "email": "me@example.test",
            "provider_thread_id": "t-main",
            "to": ["alice@example.test"],
            "subject": "Re: Planning sync",
            "body": DRAFT_BODY,
            "in_reply_to_provider_message_id": "m3",
        }
    ]
    assert delete.calls == []
    assert actions(conn, draft.id) == ["created"]
    assert current_gmail_draft_id(conn, draft.id) == "gmail-draft-1"
    assert "created: 1; deleted: 0" in report.as_text()

    again, create2, _ = reconcile(conn)  # idempotent
    assert again.created == [] and create2.calls == []


def test_dry_run_reports_but_writes_and_calls_nothing(conn):
    w = seed_world(conn)
    waiting = seed_draft(conn, w)
    put_state(w)
    report, create, delete = reconcile(conn, dry_run=True)
    assert report.created == ["Planning sync"] and "would create: 1" in report.as_text()
    assert create.calls == [] and delete.calls == []
    assert actions(conn, waiting.id) == []

    # and for a delete
    repo.insert_decision(conn, Decision(draft_id=waiting.id, label="ignore"))
    log_gmail_draft(conn, waiting.id, "me@example.test", "g-1", "created")
    report, create, delete = reconcile(conn, dry_run=True)
    assert report.deleted == ["Planning sync"] and delete.calls == []
    assert current_gmail_draft_id(conn, waiting.id) == "g-1"


def test_nothing_is_created_for_decided_resolved_or_answered_cards(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)

    put_state(w)  # decided in the inbox
    repo.insert_decision(conn, Decision(draft_id=draft.id, label="accept", final_body="x"))
    assert reconcile(conn)[1].calls == []

    put_state(w, {"resolved_label": "edit", "resolved_at": NOW.isoformat()})  # resolved entry
    assert reconcile(conn)[1].calls == []


def test_nothing_is_created_when_the_user_already_answered(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), "Done by hand.")
    assert reconcile(conn)[1].calls == []


def test_an_ignored_draft_loses_its_gmail_draft_and_a_404_is_fine(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    repo.insert_decision(conn, Decision(draft_id=draft.id, label="ignore"))
    put_state(w)
    delete = StubGmailDelete(missing={"g-1"})

    report, create, _ = reconcile(conn, delete=delete)

    assert report.deleted == ["Planning sync"] and report.errors == []
    assert delete.calls == [{"email": "me@example.test", "draft_id": "g-1"}]
    assert create.calls == []
    assert actions(conn, draft.id) == ["created", "deleted"]
    assert reconcile(conn)[2].calls == []  # a second pass has nothing to do


def test_a_responded_draft_loses_its_stale_gmail_draft(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    repo.insert_decision(conn, Decision(draft_id=draft.id, label="respond", feedback="shorter"))
    report, _, delete = reconcile(conn)
    assert len(delete.calls) == 1 and report.deleted == ["Planning sync"]


def test_a_resolved_entry_deletes_the_gmail_draft_even_after_an_accept(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    repo.insert_decision(conn, Decision(draft_id=draft.id, label="accept", final_body=DRAFT_BODY))

    put_state(w)  # card still open and accepted: the user sends it from Gmail
    assert reconcile(conn)[2].calls == []

    put_state(w, {"resolved_label": "accept", "resolved_at": NOW.isoformat()})
    report, _, delete = reconcile(conn)
    assert len(delete.calls) == 1 and actions(conn, draft.id) == ["created", "deleted"]


def test_a_gone_card_keeps_an_accepted_draft_but_not_an_undecided_one(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    put_state(w, {"resolved_label": watch.CARD_GONE, "resolved_at": NOW.isoformat()})

    repo.insert_decision(conn, Decision(draft_id=draft.id, label="edit", final_body="mine"))
    assert reconcile(conn)[2].calls == []

    # a newer, undecided draft on the same thread whose card went away
    newer = seed_draft(conn, w, created_at=day(3.3))
    log_gmail_draft(conn, newer.id, "me@example.test", "g-2", "created")
    _, _, delete = reconcile(conn)
    assert delete.calls == [{"email": "me@example.test", "draft_id": "g-2"}]


def test_one_failure_does_not_stop_the_rest(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    put_state(w)
    report, _, _ = reconcile(conn, create=StubGmail(fail_times=1))
    assert report.created == [] and len(report.errors) == 1
    assert actions(conn, draft.id) == []
    assert "! create for" in report.as_text()


def test_cli_dry_run(conn, fresh_db, monkeypatch):
    _, url = fresh_db
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)

    class FrozenDatetime:
        @staticmethod
        def now(tz=None):
            return NOW

    monkeypatch.setattr(gmail_sync, "datetime", FrozenDatetime)  # the state entry is recent
    monkeypatch.setattr("relay.db.connect", lambda: psycopg.connect(url, autocommit=True))

    result = runner.invoke(cli.app, ["gmail-sync", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "would create: 1" in result.output and "Planning sync" in result.output
    assert conn.execute("select count(*) from gmail_drafts").fetchone() == (0,)
