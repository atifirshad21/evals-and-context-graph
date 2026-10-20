"""`resolve_answered`: deleted cards are retired, and one bad entry cannot poison the rest."""

from __future__ import annotations

import urllib.error
from datetime import timedelta

import psycopg
import pytest

from relay import db, repo, watch
from relay.models import Draft
from test_drafting_support import StubJudge, add_message, add_thread, day, seed_world
from test_watch_resolve import DRAFT_BODY, LG, DeleteHttp, cycle, decisions, put_state, seed_draft
from test_watch_run_once import NOW, FakeHttp, isolated  # noqa: F401  (autouse fixture)

CAROL = "carol@example.test"


class GoneHttp(DeleteHttp):
    """GET /threads/{id} answers 404 for ids in `gone`, 200 for the rest."""

    def __init__(self, gone=(LG,), down: bool = False, **kw):
        super().__init__(**kw)
        self.gone, self.down = set(gone), down

    def get(self, url):
        self.gets.append(url)
        if self.down:
            raise ConnectionRefusedError("[Errno 61] Connection refused")
        if url.rsplit("/", 1)[-1] in self.gone:
            raise urllib.error.HTTPError(url, 404, "not found", None, None)
        return {"thread_id": url.rsplit("/", 1)[-1]}


def saved(w):
    return watch.load_state(watch.state_path(), NOW)[str(w.thread.id)]


def test_404_thread_is_marked_and_skipped_next_cycle_without_a_get(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    http = GoneHttp()

    first = cycle(conn, http, StubJudge())
    assert http.gets == [f"http://localhost:2024/threads/{LG}"]
    entry = saved(w)
    assert entry["card_closed"] is True and entry["resolved_label"] == "card_gone"
    assert entry["resolved_at"] == NOW.isoformat()
    assert first.cards_gone == 1 and "cards gone from the server: 1" in first.as_text()
    assert decisions(conn) == [] and http.deletes == [] and first.errors == []

    # even with a reply in Gmail now, the entry is skipped: no GET, no decision
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    second = cycle(conn, http, StubJudge())
    assert len(http.gets) == 1 and decisions(conn) == [] and http.deletes == []
    assert second.cards_gone == 0 and "cards gone" not in second.as_text()


def test_existing_thread_is_checked_once_per_cycle_and_still_resolves(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    http = GoneHttp(gone=())
    report = cycle(conn, http, StubJudge())
    assert http.gets == [f"http://localhost:2024/threads/{LG}"]
    assert report.resolved_accept == 1 and report.cards_gone == 0


def test_unreachable_server_skips_the_check_and_carries_on(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    http = GoneHttp(down=True)
    report = cycle(conn, http, StubJudge())
    entry = saved(w)
    assert "resolved_label" in entry and entry["resolved_label"] == "accept"
    assert report.cards_gone == 0 and report.resolved_accept == 1


def test_no_check_for_entries_already_resolved(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w, {"resolved_at": NOW.isoformat(), "resolved_label": "edit", "card_closed": False})
    http = GoneHttp()
    cycle(conn, http, StubJudge())
    assert http.gets == [] and len(http.deletes) == 1


def test_dry_run_does_not_check_or_mark(conn):
    w = seed_world(conn)
    seed_draft(conn, w)
    put_state(w)
    http = GoneHttp()
    state = watch.load_state(watch.state_path(), NOW)
    watch.resolve_answered(conn, http=http, state=state, dry_run=True, now=NOW)
    assert http.gets == [] and "resolved_at" not in state[str(w.thread.id)]


# --- one failing entry must not stop the others -----------------------------------


class Flaky:
    """Wraps the real test connection; once `dead` every call raises OperationalError."""

    def __init__(self, real, dead: bool = False):
        self.real, self.dead, self.closed = real, dead, False

    def _check(self):
        if self.dead:
            raise psycopg.OperationalError("the connection is closed")

    def execute(self, *a, **kw):
        self._check()
        return self.real.execute(*a, **kw)

    def cursor(self, *a, **kw):
        self._check()
        return self.real.cursor(*a, **kw)

    def transaction(self, *a, **kw):
        self._check()
        return self.real.transaction(*a, **kw)

    def close(self):
        self.closed = True  # the shared real connection stays open for the test


@pytest.fixture
def pool(monkeypatch, conn):
    made: list[Flaky] = []
    script: list[bool] = []  # dead flags for upcoming connections; default alive

    def fake_connect(url=None):
        made.append(Flaky(conn, dead=script.pop(0) if script else False))
        return made[-1]

    monkeypatch.setattr(db, "connect", fake_connect)
    return made, script


def two_answered_threads(conn):
    """Alice's thread (accept) and Carol's thread (short reply -> ignore), both with cards."""
    w = seed_world(conn)
    seed_draft(conn, w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), DRAFT_BODY)
    t = add_thread(conn, w.me, "t-carol", "Carol proposal")
    add_message(conn, w.me, t, "c1", "inbound", day(0), "Hello?", from_email=CAROL)
    repo.insert_draft(
        conn, Draft(thread_id=t.id, kind="followup", body=DRAFT_BODY, created_at=day(3.2))
    )
    add_message(conn, w.me, t, "c2", "outbound", day(3.5), "Sounds good.", to_emails=[CAROL])
    base = {"submitted_at": (NOW - timedelta(hours=1)).isoformat(), "run_id": "r"}
    return w, t, {
        str(t.id): {**base, "langgraph_thread_id": "lg-carol", "kind": "followup"},
        str(w.thread.id): {
            **base, "langgraph_thread_id": LG, "kind": "reply", "message_id": str(w.m3.id)
        },
    }  # fmt: skip


def count_decisions(conn):
    """Decisions on the drafts these tests seed (seed_world holds another decision)."""
    return conn.execute(
        "select count(*) from decisions d join drafts r on r.id = d.draft_id "
        "where r.created_at = %s",
        (day(3.2),),
    ).fetchone()[0]


def test_a_failing_entry_does_not_stop_later_entries_and_succeeds_on_retry(conn, pool):
    made, script = pool
    w, t, state = two_answered_threads(conn)
    http = GoneHttp(gone=())
    script[:] = [True, True]  # first entry: both attempts hit a closed connection

    resolutions, errors = watch.resolve_answered(None, http=http, state=state, now=NOW)
    assert len(errors) == 1 and errors[0].startswith(f"resolve {t.id}: OperationalError")
    assert [r.relay_thread_id for r in resolutions] == [str(w.thread.id)]
    assert count_decisions(conn) == 1
    assert len(made) == 3 and all(c.closed for c in made)  # one fresh connection per attempt
    assert "resolved_at" not in state[str(t.id)]

    resolutions, errors = watch.resolve_answered(None, http=http, state=state, now=NOW)
    assert errors == [] and [r.relay_thread_id for r in resolutions] == [str(t.id)]
    assert count_decisions(conn) == 2
    assert state[str(t.id)]["card_closed"] is True


def test_a_single_dropped_connection_is_retried_inside_the_entry(conn, pool):
    made, script = pool
    _, _, state = two_answered_threads(conn)
    script[:] = [True]
    resolutions, errors = watch.resolve_answered(None, http=GoneHttp(gone=()), state=state, now=NOW)
    assert errors == [] and len(resolutions) == 2 and count_decisions(conn) == 2
    assert len(made) == 3


def test_connection_lost_during_the_judge_call_reconnects_before_the_insert(conn, pool):
    made, _ = pool
    w = seed_world(conn)
    seed_draft(conn, w)
    add_message(conn, w.me, w.thread, "m5", "outbound", day(3.5), "Totally different reply text.")
    put_state(w)
    state = watch.load_state(watch.state_path(), NOW)

    class SlowJudge(StubJudge):
        def invoke(self, payload):
            made[0].dead = True  # the pooler dropped the connection while the model ran
            return super().invoke(payload)

    judge = SlowJudge()
    resolutions, errors = watch.resolve_answered(
        None, http=GoneHttp(gone=()), state=state, judge_model=judge, now=NOW
    )
    assert errors == [] and [r.label for r in resolutions] == ["edit"]
    assert len(judge.calls) == 1  # no second paid judge call
    assert count_decisions(conn) == 1
    assert all(c.closed for c in made) and len(made) == 2
