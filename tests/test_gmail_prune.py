"""`relay gmail prune`: removes only what no decision depends on, and only when told to."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from relay.gmail import prune as pr
from relay.gmail import sync as sync_mod
from relay.gmail.parse import MessageData, ThreadData
from test_drafting_support import add_message, add_thread, day


@pytest.fixture
def world(conn):
    from types import SimpleNamespace

    from relay import repo
    from relay.models import Account

    account = repo.upsert_account(conn, Account(email="me@example.test", display_name="Me"))
    return SimpleNamespace(conn=conn, account=account)


def _promo(conn, w, key, mid, sent_at, **kw):
    t = add_thread(conn, w.account, key, f"Sale {key}")
    m = add_message(
        conn,
        w.account,
        t,
        mid,
        "inbound",
        sent_at,
        "Buy now " * 50,
        labels=["INBOX", "CATEGORY_PROMOTIONS"],
        **kw,
    )
    return t, m


def _count(conn, sql, *args):
    return conn.execute(sql, args).fetchone()[0]


def test_migration_adds_retention_and_drops_the_fts_index(conn):
    cols = {
        r[0]
        for r in conn.execute(
            "select column_name from information_schema.columns where table_name='accounts'"
        )
    }
    assert "retention_days" in cols
    assert _count(conn, "select count(*) from pg_indexes where indexname='messages_fts_idx'") == 0


def test_dry_run_reports_and_changes_nothing(world):
    conn = world.conn
    _promo(conn, world, "p1", "pm-1", day(1))
    before = _count(conn, "select count(*) from messages")
    report = pr.prune(conn, now=day(10))
    assert report.dry_run and report.deleted == 1 and report.bytes > 0
    assert "nothing changed" in report.as_text()
    assert _count(conn, "select count(*) from messages") == before


def test_category_pass_deletes_strips_and_protects(world):
    conn = world.conn
    t1, m1 = _promo(conn, world, "p1", "pm-1", day(1))  # plain promo: deleted
    t2, m2 = _promo(conn, world, "p2", "pm-2", day(1))  # promo with a triage row: stripped
    conn.execute(
        "insert into triage_decisions (message_id, account_id, label, reason, confidence,"
        " model, prompt_version, trajectory)"
        " values (%s, %s, 'ignore', 'rule:promo_label', 1.0, 'rule', 'rules-v1', '{}')",
        (m2.id, world.account.id),
    )
    t3, m3 = _promo(conn, world, "p3", "pm-3", day(1))  # promo in a thread with a draft: kept
    conn.execute(
        "insert into drafts (thread_id, trigger_message_id, kind, body, rationale, model,"
        " prompt_version, trajectory, predicted_decision, prediction_confidence)"
        " values (%s, %s, 'reply', 'hi', '', 'm', 'v', '{}', 'accept', 0.5)",
        (t3.id, m3.id),
    )
    t4 = add_thread(conn, world.account, "p4", "Mine")
    add_message(
        conn,
        world.account,
        t4,
        "out-1",
        "outbound",
        day(1),
        "my reply",
        labels=["SENT", "CATEGORY_PROMOTIONS"],
    )  # outbound: never touched

    report = pr.prune(conn, dry_run=False, now=day(10))
    assert (report.deleted, report.stripped) == (1, 1)
    assert _count(conn, "select count(*) from messages where id=%s", m1.id) == 0
    body, raw = conn.execute("select body_text, raw from messages where id=%s", (m2.id,)).fetchone()
    assert body == "" and raw is None
    assert _count(conn, "select count(*) from messages where id=%s and body_text <> ''", m3.id) == 1
    assert (
        _count(
            conn,
            "select count(*) from messages"
            " where provider_message_id='out-1' and body_text='my reply'",
        )
        == 1
    )
    assert _count(conn, "select count(*) from threads where id=%s", t1.id) == 0
    assert (
        _count(conn, "select count(*) from threads where id in (%s, %s, %s)", t2.id, t3.id, t4.id)
        == 3
    )


def test_retention_pass_is_per_account_and_filterable(world):
    conn = world.conn
    t = add_thread(conn, world.account, "old", "Old news")
    add_message(conn, world.account, t, "old-1", "inbound", day(1), "ancient", labels=["INBOX"])
    t2 = add_thread(conn, world.account, "new", "Fresh")
    add_message(conn, world.account, t2, "new-1", "inbound", day(9), "recent", labels=["INBOX"])
    assert pr.prune(conn, categories=(), strip_raw_days=0, now=day(10)).deleted == 0
    assert pr.set_retention(conn, world.account.email, 5) == 5
    assert (
        pr.prune(
            conn, categories=(), strip_raw_days=0, account_email="nobody@example.test", now=day(10)
        ).deleted
        == 0
    )
    report = pr.prune(conn, categories=(), strip_raw_days=0, dry_run=False, now=day(10))
    assert report.deleted == 1
    assert _count(conn, "select count(*) from messages where provider_message_id='old-1'") == 0
    assert _count(conn, "select count(*) from messages where provider_message_id='new-1'") == 1
    assert pr.set_retention(conn, world.account.email, 0) is None
    with pytest.raises(LookupError):
        pr.set_retention(conn, "nobody@example.test", 3)


def test_raw_pass_blanks_only_old_inbound_outside_kept_threads(world):
    conn = world.conn
    t = add_thread(conn, world.account, "r", "Raw")
    old = add_message(
        conn, world.account, t, "r-old", "inbound", day(1), "x", labels=["INBOX"], raw={"a": 1}
    )
    add_message(
        conn, world.account, t, "r-new", "inbound", day(9), "y", labels=["INBOX"], raw={"a": 1}
    )
    add_message(conn, world.account, t, "r-out", "outbound", day(1), "z", raw={"a": 1})
    report = pr.prune(conn, categories=(), strip_raw_days=5, dry_run=False, now=day(10))
    assert report.stripped == 1
    rows = dict(
        conn.execute(
            "select provider_message_id, raw from messages where thread_id=%s", (t.id,)
        ).fetchall()
    )
    assert rows["r-old"] is None and rows["r-new"] is not None and rows["r-out"] is not None
    assert _count(conn, "select count(*) from messages where id=%s and body_text='x'", old.id) == 1


def test_vacuum_needs_autocommit(conn):
    conn.autocommit = False
    try:
        with pytest.raises(ValueError):
            pr.vacuum(conn)
    finally:
        conn.rollback()
        conn.autocommit = True
    pr.vacuum(conn)  # plain vacuum on the migrated test database runs


def test_store_thread_filters_promotions(conn, monkeypatch):
    from relay import repo
    from relay.models import Account

    account = repo.upsert_account(conn, Account(email="me@example.test", display_name="Me"))
    stamp = datetime(2026, 1, 1, tzinfo=UTC)

    def fake_parse(payload, email):
        thread = ThreadData(provider_thread_id="t-p", subject="Sale", last_message_at=stamp)
        mk = lambda pid, direction, labels: MessageData(  # noqa: E731
            provider_message_id=pid,
            direction=direction,
            from_email="shop@example.test",
            to_emails=[email],
            cc_emails=[],
            sent_at=stamp,
            snippet="",
            body_text="b",
            labels=labels,
            raw={},
        )
        return thread, [
            mk("in-promo", "inbound", ["INBOX", "CATEGORY_PROMOTIONS"]),
            mk("out-reply", "outbound", ["SENT", "CATEGORY_PROMOTIONS"]),
        ]

    monkeypatch.setattr(sync_mod, "parse_thread", fake_parse)
    assert sync_mod._store_thread(conn, account, {}) == (1, 0)
    ids = {r[0] for r in conn.execute("select provider_message_id from messages")}
    assert ids == {"out-reply"}
    assert sync_mod._store_thread(conn, account, {}, store_promotions=True) == (1, 1)
    assert conn.execute("select count(*) from messages").fetchone()[0] == 2
