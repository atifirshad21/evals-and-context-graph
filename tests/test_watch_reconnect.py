"""Connection-drop resilience: fresh connection per watch step, one reconnect retry."""

from __future__ import annotations

from types import SimpleNamespace

import psycopg
import pytest

from relay import db, watch
from relay.gmail import sync as gmail_sync
from test_watch_run_once import FakeHttp  # noqa: F401  (also reused below)


class FakeConn:
    def __init__(self, name: str, dead: bool = False):
        self.name, self.dead, self.closed = name, dead, False

    def check(self):
        if self.dead:
            raise psycopg.OperationalError("the connection is lost")

    def close(self):
        self.closed = True


@pytest.fixture
def pool(monkeypatch):
    """db.connect hands out FakeConns from a script; `made` records every one."""
    made: list[FakeConn] = []
    script: list[bool] = []  # dead flags for upcoming connections; default alive

    def fake_connect(url=None):
        conn = FakeConn(f"c{len(made)}", dead=script.pop(0) if script else False)
        made.append(conn)
        return conn

    monkeypatch.setattr(db, "connect", fake_connect)
    return SimpleNamespace(made=made, script=script)


def test_with_fresh_conn_retries_once_after_operational_error(pool):
    pool.script[:] = [True]  # first connection is dead, second works
    seen = []

    def fn(conn):
        conn.check()
        seen.append(conn.name)
        return "ok"

    assert db.with_fresh_conn(fn) == "ok"
    assert seen == ["c1"]
    assert [c.closed for c in pool.made] == [True, True]


def test_with_fresh_conn_gives_up_after_one_retry(pool):
    pool.script[:] = [True, True, True]
    with pytest.raises(psycopg.OperationalError):
        db.with_fresh_conn(lambda c: c.check())
    assert len(pool.made) == 2 and all(c.closed for c in pool.made)


def test_with_fresh_conn_does_not_retry_other_errors(pool):
    def fn(conn):
        raise ValueError("bad")

    with pytest.raises(ValueError):
        db.with_fresh_conn(fn)
    assert len(pool.made) == 1 and pool.made[0].closed


def test_connect_failure_is_retried(monkeypatch):
    calls = []

    def flaky(url=None):
        calls.append(1)
        if len(calls) == 1:
            raise psycopg.OperationalError("connection refused")
        return FakeConn("ok")

    monkeypatch.setattr(db, "connect", flaky)
    assert db.with_fresh_conn(lambda c: c.name) == "ok"


def test_connect_sets_keepalives(monkeypatch):
    captured = {}
    monkeypatch.setattr(psycopg, "connect", lambda url, **kw: captured.update(kw))
    db.connect("postgresql://x/y")
    assert captured == {
        "autocommit": True,
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 3,
    }


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    monkeypatch.setattr(watch, "_SUBMITTED", set())
    monkeypatch.setenv("RELAY_WATCH_STATE", str(tmp_path / "state.json"))
    seen: dict[str, list] = {
        k: [] for k in ("sync", "triage", "graph", "followups", "misses", "pending")
    }

    def rec(key, ret):
        def fn(conn, *a, **kw):
            conn.check()
            seen[key].append(conn.name)
            return ret

        return fn

    monkeypatch.setattr(
        watch, "sync_account", lambda c, e, **kw: rec("sync", SimpleNamespace(
            messages_inserted=1, errors=[]))(c))  # fmt: skip
    monkeypatch.setattr(watch, "triage_pending", rec("triage", []))
    monkeypatch.setattr(watch, "link_recent_threads", rec("graph", (0, 0)))
    monkeypatch.setattr(watch, "find_followup_candidates", rec("followups", []))
    monkeypatch.setattr(watch, "detect_misses", rec("misses", 0))
    monkeypatch.setattr(watch, "pending_candidates", rec("pending", []))
    monkeypatch.setattr(
        watch, "link_outcomes", lambda c: (c.check(), SimpleNamespace(total_inserted=4))[1]
    )
    return seen


def test_each_step_gets_its_own_connection(pool, stubs):
    report = watch.run_once(None, accounts=["a@x.test"], http=FakeHttp())
    # sync, triage, graph, followups, misses, pending, outcomes: seven distinct connections
    assert len(pool.made) == 7 and all(c.closed for c in pool.made)
    assert report.errors == [] and report.outcomes_inserted == 4
    used = [n for key in stubs.values() for n in key]
    assert len(set(used)) == 6  # no connection shared between steps


def test_a_dropped_connection_costs_one_retry(pool, stubs):
    # connections: sync ok, triage dead then ok, everything after ok
    pool.script[:] = [False, True]
    report = watch.run_once(None, accounts=["a@x.test"], http=FakeHttp())
    assert report.errors == [] and report.outcomes_inserted == 4
    assert stubs["triage"] == ["c2"]


def test_triage_failure_does_not_affect_other_steps(pool, stubs):
    pool.script[:] = [False, True, True]  # triage: dead twice -> reported, not raised
    report = watch.run_once(None, accounts=["a@x.test"], http=FakeHttp())
    assert len(report.errors) == 1 and report.errors[0].startswith("triage a@x.test")
    assert stubs["triage"] == []
    assert stubs["followups"] and stubs["misses"] and stubs["pending"]
    assert report.outcomes_inserted == 4 and report.synced == {"a@x.test": 1}


def test_explicit_conn_is_used_for_everything(pool, stubs):
    mine = FakeConn("mine")
    watch.run_once(mine, accounts=["a@x.test"], http=FakeHttp())
    assert pool.made == [] and not mine.closed
    assert {n for names in stubs.values() for n in names} == {"mine"}


# --- sync_account: per-thread reconnect --------------------------------------


def test_sync_retries_a_thread_on_a_fresh_connection(conn, fresh_db, monkeypatch):
    _, url = fresh_db
    from test_gmail_sync import THREE, FakeClient

    real_store = gmail_sync._store_thread
    calls = []

    def flaky(c, account, payload):
        calls.append(c)
        if len(calls) == 1:
            raise psycopg.OperationalError("the connection is closed")
        return real_store(c, account, payload)

    monkeypatch.setattr(gmail_sync, "_store_thread", flaky)
    opened = []

    def reconnect():
        opened.append(db.connect(url))
        return opened[-1]

    report = gmail_sync.sync_account(
        conn, "me@example.test", client=FakeClient({"t-three": THREE}), reconnect=reconnect
    )
    assert report.errors == [] and report.threads_synced == 1 and report.watermark_advanced
    assert len(opened) == 1 and calls[1] is opened[0] and opened[0].closed
    assert conn.execute("select count(*) from messages").fetchone()[0] > 0


def test_sync_without_reconnect_records_the_error_and_keeps_watermark(conn, monkeypatch):
    from test_gmail_sync import THREE, FakeClient

    def dead(c, account, payload):
        raise psycopg.OperationalError("the connection is lost")

    monkeypatch.setattr(gmail_sync, "_store_thread", dead)
    report = gmail_sync.sync_account(conn, "me@example.test", client=FakeClient({"t": THREE}))
    assert len(report.errors) == 1 and not report.watermark_advanced
