"""`resolve_answered`: cards the user answered directly in Gmail become decisions."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from relay import repo, watch
from relay.drafting.gmail_sync import current_gmail_draft_id, log_gmail_draft
from relay.models import Decision, Draft
from test_drafting_support import StubGmailDelete, StubJudge, add_message, day, seed_world
from test_watch_run_once import NOW, FakeHttp, isolated  # noqa: F401  (autouse fixture)

DRAFT_BODY = "Hi Alice,\n\nThursday at 3pm works for me, see you then.\n\nPat"
LG = "lg-thread-1"


class DeleteHttp(FakeHttp):
    def __init__(self, delete_up: bool = True, **kw):
        super().__init__(**kw)
        self.delete_up = delete_up
        self.deletes: list[str] = []

    def delete(self, url):
        self.deletes.append(url)
        if not self.delete_up:
            raise ConnectionRefusedError("[Errno 61] Connection refused")
        return {}


def seed_draft(conn, w, created_at=None):
    created_at = created_at or day(3.2)
    return repo.insert_draft(
        conn,
        Draft(
            thread_id=w.thread.id,
            trigger_message_id=w.m3.id,
            kind="reply",
            body=DRAFT_BODY,
            created_at=created_at,
        ),
    )


def put_state(w, extra=None):
    entry = {
        "langgraph_thread_id": LG,
        "run_id": "run-1",
        "submitted_at": (NOW - timedelta(hours=1)).isoformat(),
        "kind": "reply",
        "message_id": str(w.m3.id),
        **(extra or {}),
    }
    watch.save_state(watch.state_path(), {str(w.thread.id): entry})


def cycle(conn, http, judge=None, delete_gmail_draft=None):
    return watch.run_once(
        conn, accounts=["me@example.test"], http=http, now=NOW, judge_model=judge, submit=True,
        delete_gmail_draft=delete_gmail_draft or StubGmailDelete(),
    )  # fmt: skip


def decisions(conn):
    return conn.execute(
        "select label, final_body, edit_category, feedback, source, judge, diff from decisions "
        "where draft_id in (select id from drafts where thread_id = %s and created_at = %s)",
        (_thread_id(conn), day(3.2)),
    ).fetchall()


def _thread_id(conn):
    return conn.execute("select id from threads where provider_thread_id = 't-main'").fetchone()[0]


def saved_entry(w):
    return json.loads(watch.state_path().read_text())[str(w.thread.id)]


def test_edit_reply_becomes_decision_and_card_is_closed(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(
        conn, w.me, w.thread, "m5", "outbound", day(3.5),
        "Thursday works, I booked the Orion room for us at 3pm.\n\n"
        "On Thu, Sep 4, Alice wrote:\n> How about Thursday at 3pm for the sync?",
    )  # fmt: skip
    judge, http = StubJudge(), DeleteHttp()

    report = cycle(conn, http, judge)

    rows = decisions(conn)
    assert len(rows) == 1
    label, final, category, feedback, source, judged, diff = rows[0]
    assert (label, category, feedback, source) == (
        "edit", "missing_context", "answered in Gmail", "inbox",
    )  # fmt: skip
    assert final == "Thursday works, I booked the Orion room for us at 3pm."
    assert judged["category"] == "missing_context" and judged["missing_items"] == ["meeting room"]
    assert diff
    assert len(judge.calls) == 1
    assert http.deletes == [f"http://localhost:2024/threads/{LG}"]
    entry = saved_entry(w)
    assert entry["card_closed"] is True and entry["resolved_at"] == NOW.isoformat()
    assert (report.resolved_accept, report.resolved_edit, report.resolved_ignore) == (0, 1, 0)
    assert report.resolved_subjects == ["Planning sync"]
    assert 'answered in Gmail 1 (accept=0 edit=1 ignore=0): "Planning sync"' in report.as_text()
    assert report.errors == []

    # a second cycle neither re-judges nor re-deletes
    cycle(conn, http, judge)
    assert len(decisions(conn)) == 1 and len(judge.calls) == 1 and len(http.deletes) == 1


def test_matching_reply_is_an_accept_without_a_judge_call(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    judge = StubJudge()
    report = cycle(conn, DeleteHttp(), judge)
    assert decisions(conn)[0][0] == "accept" and judge.calls == []
    assert report.resolved_accept == 1


def test_followup_uses_the_latest_draft_on_the_thread(conn):
    w = seed_world(conn)
    repo.insert_draft(
        conn, Draft(thread_id=w.thread.id, kind="followup", body=DRAFT_BODY, created_at=day(3.2))
    )
    put_state(w, {"kind": "followup", "message_id": str(w.m2.id)})
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    cycle(conn, DeleteHttp(), StubJudge())
    assert [d[0] for d in decisions(conn)] == ["accept"]


def test_no_reply_does_nothing(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    http = DeleteHttp()
    report = cycle(conn, http, StubJudge())
    assert decisions(conn) == [] and http.deletes == []
    assert "resolved_at" not in saved_entry(w)
    assert report.resolved_subjects == [] and "answered in Gmail" not in report.as_text()


def test_reply_before_the_draft_does_nothing(conn):
    w = seed_world(conn)
    seed_draft(conn, w, created_at=day(4))
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    # a Gmail draft and a reaction after the draft do not count as replies either
    add_message(conn, w.me, w.thread, "m6", "outbound", day(4.5), "hi there", labels=["DRAFT"])
    add_message(conn, w.me, w.thread, "m7", "outbound", day(4.6), "\U0001f44d")
    http = DeleteHttp()
    cycle(conn, http, StubJudge())
    assert http.deletes == []
    count = conn.execute(
        "select count(*) from decisions d join drafts r on r.id = d.draft_id "
        "where r.created_at = %s",
        (day(4),),
    ).fetchone()[0]
    assert count == 0


def test_short_reply_is_ignore_without_judge(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), "Sounds good.")
    judge, http = StubJudge(), DeleteHttp()
    report = cycle(conn, http, judge)
    rows = decisions(conn)
    assert rows[0][0] == "ignore" and rows[0][3] == "answered in Gmail (short)"
    assert rows[0][5] is None and judge.calls == []
    assert http.deletes == [f"http://localhost:2024/threads/{LG}"]
    assert report.resolved_ignore == 1


def test_decision_made_in_the_inbox_is_left_alone(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    repo.insert_decision(conn, Decision(
        draft_id=draft.id, label="accept", final_body=DRAFT_BODY))  # fmt: skip
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    http = DeleteHttp()
    cycle(conn, http, StubJudge())
    assert len(decisions(conn)) == 1 and http.deletes == []


def test_unreachable_server_records_once_and_retries_the_delete(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), "Totally different reply text.")
    judge = StubJudge()
    down = DeleteHttp(delete_up=False)

    first = cycle(conn, down, judge)
    assert len(decisions(conn)) == 1
    entry = saved_entry(w)
    assert entry["card_closed"] is False and entry["resolved_at"] == NOW.isoformat()
    assert any("closing card" in e for e in first.errors)
    assert first.resolved_edit == 1

    # still down: no new decision, no new judge call, DELETE retried
    second = cycle(conn, down, judge)
    assert len(decisions(conn)) == 1 and len(judge.calls) == 1
    assert len(down.deletes) == 2 and second.resolved_edit == 0

    up = DeleteHttp()
    third = cycle(conn, up, judge)
    assert len(decisions(conn)) == 1 and len(judge.calls) == 1
    assert up.deletes == [f"http://localhost:2024/threads/{LG}"]
    assert saved_entry(w)["card_closed"] is True and third.errors == []


def test_already_deleted_card_counts_as_closed(conn):
    import urllib.error

    class Gone(DeleteHttp):
        def delete(self, url):
            raise urllib.error.HTTPError(url, 404, "not found", None, None)

    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), "Sounds good.")
    report = cycle(conn, Gone(), StubJudge())
    assert saved_entry(w)["card_closed"] is True and report.errors == []


def test_judge_is_built_lazily_only_for_edits(conn, monkeypatch):
    from relay.drafting import model

    def boom(*a, **kw):
        raise AssertionError("real judge must not be built")

    monkeypatch.setattr(model, "AnthropicJudgeModel", boom)
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)  # accept
    report = cycle(conn, DeleteHttp())
    assert report.resolved_accept == 1 and report.errors == []


def test_dry_run_writes_and_deletes_nothing(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), "Totally different reply text.")
    http = DeleteHttp()
    state = watch.load_state(watch.state_path(), NOW)
    resolutions, errors = watch.resolve_answered(
        conn, http=http, state=state, judge_model=StubJudge(), dry_run=True, now=NOW
    )
    assert [r.label for r in resolutions] == ["edit"] and errors == []
    assert decisions(conn) == [] and http.deletes == []
    assert "resolved_at" not in state[str(w.thread.id)]


def test_no_submit_records_the_decision_but_leaves_the_card(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), "Sounds good.")
    http = DeleteHttp()
    watch.run_once(conn, accounts=["me@example.test"], http=http, now=NOW, submit=False)
    assert len(decisions(conn)) == 1 and http.deletes == []
    assert saved_entry(w)["card_closed"] is False


def test_submission_records_kind_and_message_id(conn):
    from test_watch_run_once import world_with_two_candidates

    w, t = world_with_two_candidates(conn)
    watch.run_once(conn, accounts=["me@example.test"], http=FakeHttp(), now=NOW)
    entry = json.loads(watch.state_path().read_text())[str(w.thread.id)]
    assert entry["kind"] == "reply" and entry["message_id"] == str(w.m3.id)


@pytest.mark.parametrize("url", ["http://x/threads/abc"])
def test_urllib_client_has_delete(url):
    assert callable(watch.UrllibHttp().delete)


# --- the agent's Gmail draft must not linger ------------------------------------------


def gmail_actions(conn, draft_id):
    return [
        r[0]
        for r in conn.execute(
            "select action from gmail_drafts where draft_id = %s order by created_at, id",
            (draft_id,),
        )
    ]


def test_a_reply_written_by_hand_deletes_the_agents_gmail_draft(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), "Totally different reply text.")
    delete = StubGmailDelete()

    report = cycle(conn, DeleteHttp(), StubJudge(), delete)

    assert delete.calls == [{"email": "me@example.test", "draft_id": "g-1"}]
    assert gmail_actions(conn, draft.id) == ["created", "deleted"]
    assert current_gmail_draft_id(conn, draft.id) is None
    assert len(decisions(conn)) == 1 and report.errors == []

    cycle(conn, DeleteHttp(), StubJudge(), delete)  # nothing left to delete the next cycle
    assert len(delete.calls) == 1


def test_sending_our_draft_from_gmail_is_a_404_on_delete_and_still_logs(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)  # sent as written
    delete = StubGmailDelete(missing={"g-1"})  # Gmail removed the draft when it was sent

    report = cycle(conn, DeleteHttp(), StubJudge(), delete)

    assert decisions(conn)[0][0] == "accept"
    assert len(delete.calls) == 1 and report.errors == []
    assert gmail_actions(conn, draft.id) == ["created", "deleted"]


def test_no_gmail_draft_means_no_delete_call(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    delete = StubGmailDelete()
    cycle(conn, DeleteHttp(), StubJudge(), delete)
    assert delete.calls == []


def test_a_failed_gmail_delete_is_reported_and_does_not_undo_the_decision(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)

    def broken(**kw):
        raise RuntimeError("gmail is down")

    report = cycle(conn, DeleteHttp(), StubJudge(), broken)

    assert len(decisions(conn)) == 1 and report.resolved_accept == 1
    assert any("deleting gmail draft" in e for e in report.errors)
    assert gmail_actions(conn, draft.id) == ["created"]  # left for `relay draft gmail-sync`


def test_dry_run_deletes_no_gmail_draft(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    delete = StubGmailDelete()
    state = watch.load_state(watch.state_path(), NOW)
    watch.resolve_answered(
        conn, http=DeleteHttp(), state=state, dry_run=True, now=NOW, delete_gmail_draft=delete
    )
    assert delete.calls == [] and current_gmail_draft_id(conn, draft.id) == "g-1"


class _Gone(DeleteHttp):
    def get(self, url):
        import urllib.error

        raise urllib.error.HTTPError(url, 404, "not found", None, None)


def test_a_card_that_is_gone_takes_the_undecided_gmail_draft_with_it(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    put_state(w)
    delete = StubGmailDelete()

    report = cycle(conn, _Gone(), StubJudge(), delete)

    assert saved_entry(w)["resolved_label"] == "card_gone" and report.errors == []
    assert delete.calls == [{"email": "me@example.test", "draft_id": "g-1"}]
    assert gmail_actions(conn, draft.id) == ["created", "deleted"]
    assert decisions(conn) == []


def test_a_card_that_is_gone_keeps_the_gmail_draft_of_an_accepted_draft(conn):
    w = seed_world(conn)
    draft = seed_draft(conn, w)
    log_gmail_draft(conn, draft.id, "me@example.test", "g-1", "created")
    repo.insert_decision(conn, Decision(draft_id=draft.id, label="accept", final_body=DRAFT_BODY))
    put_state(w)
    delete = StubGmailDelete()
    cycle(conn, _Gone(), StubJudge(), delete)
    assert delete.calls == [] and current_gmail_draft_id(conn, draft.id) == "g-1"
