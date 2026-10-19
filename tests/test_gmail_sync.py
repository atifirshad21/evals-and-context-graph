"""Sync tests: a fake client feeds fixture threads into a real (throwaway) Postgres."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from google.auth.exceptions import RefreshError

from relay import repo
from relay.gmail.sync import (
    DEFAULT_SINCE_DAYS,
    INCREMENTAL_SLACK_DAYS,
    build_query,
    resolve_since_days,
    sync_account,
)
from relay.models import Account

FIXTURES = Path(__file__).parent / "fixtures" / "gmail"
ME = "me@example.test"
THREE = json.loads((FIXTURES / "thread_three.json").read_text())
WITH_DRAFT = json.loads((FIXTURES / "thread_with_draft.json").read_text())
CALENDAR = json.loads((FIXTURES / "calendar_invite.json").read_text())
FUTURE_DATE = "Sun, 01 Jan 2090 00:00:00 +0000"
FIRST_SYNC = datetime(2024, 3, 5, 12, 0, tzinfo=UTC)
NEWEST = datetime(2024, 3, 5, 10, 0, tzinfo=UTC)  # newest message in thread_three


class FakeClient:
    """Stands in for GmailClient. `threads` maps thread id to payload or an Exception."""

    def __init__(self, threads: dict):
        self.threads = threads
        self.queries: list[str] = []

    def list_thread_ids(self, query: str, max_pages: int | None = None):
        self.queries.append(query)
        yield from self.threads

    def get_thread(self, thread_id: str) -> dict:
        value = self.threads[thread_id]
        if isinstance(value, Exception):
            raise value
        return value


def count(conn, table: str) -> int:
    return conn.execute(f"select count(*) from {table}").fetchone()[0]  # noqa: S608


def test_sync_twice_is_idempotent(conn):
    client = FakeClient({"t-three": THREE})

    first = sync_account(conn, ME, client=client)
    assert (first.threads_seen, first.threads_synced) == (1, 1)
    assert (first.messages_inserted, first.messages_updated) == (3, 0)
    assert first.errors == []
    assert count(conn, "threads") == 1
    assert count(conn, "messages") == 3

    second = sync_account(conn, ME, client=client)
    assert (second.messages_inserted, second.messages_updated) == (0, 3)
    assert count(conn, "accounts") == 1
    assert count(conn, "threads") == 1
    assert count(conn, "messages") == 3


def test_synced_rows_match_parsed_fields(conn):
    sync_account(conn, ME, client=FakeClient({"t-three": THREE}))
    account = repo.upsert_account(conn, Account(email=ME))
    row = conn.execute(
        "select id, subject, last_message_at from threads where account_id = %s", (account.id,)
    ).fetchone()
    assert row[1] == "Meeting"
    assert row[2] == NEWEST

    messages = repo.fetch_thread_messages(conn, row[0])
    assert [m.provider_message_id for m in messages] == ["m-3a", "m-3b", "m-3c"]
    assert [m.direction for m in messages] == ["inbound", "outbound", "inbound"]
    assert messages[1].cc_emails == ["bob@example.test"]
    assert messages[0].body_text == "Can we meet next week?"
    assert messages[0].raw["labelIds"] == ["INBOX"]
    assert "payload" not in messages[0].raw


def test_resync_refreshes_labels(conn):
    sync_account(conn, ME, client=FakeClient({"t-three": THREE}))
    changed = json.loads(json.dumps(THREE))
    changed["messages"][2]["labelIds"] = ["INBOX"]  # got marked read
    sync_account(conn, ME, client=FakeClient({"t-three": changed}))
    labels = conn.execute(
        "select labels from messages where provider_message_id = 'm-3c'"
    ).fetchone()[0]
    assert labels == ["INBOX"]


def test_thread_failure_keeps_earlier_threads(conn):
    client = FakeClient({"t-three": THREE, "t-bad": RuntimeError("boom")})
    report = sync_account(conn, ME, client=client)

    assert report.threads_seen == 2
    assert report.threads_synced == 1
    assert report.messages_inserted == 3
    assert len(report.errors) == 1
    assert report.errors[0][0] == "t-bad"
    assert "boom" in report.errors[0][1]
    assert count(conn, "threads") == 1
    assert count(conn, "messages") == 3


def test_failure_mid_thread_rolls_back_that_thread(conn):
    broken = json.loads(json.dumps(THREE))
    broken["id"] = "t-broken"
    for i, m in enumerate(broken["messages"]):
        m["id"] = f"b-{i}"
    broken["messages"][2].pop("id")  # parse fails on the third message
    client = FakeClient({"t-three": THREE, "t-broken": broken})

    report = sync_account(conn, ME, client=client)
    assert report.threads_synced == 1
    assert [e[0] for e in report.errors] == ["t-broken"]
    assert count(conn, "threads") == 1  # no half-written thread row
    assert count(conn, "messages") == 3


def test_failing_db_write_mid_thread_rolls_back(conn, monkeypatch):
    """A message write that fails after the thread row and two messages are in leaves nothing."""
    other = json.loads(json.dumps(THREE))
    other["id"] = "t-other"
    for i, m in enumerate(other["messages"]):
        m["id"] = f"o-{i}"

    real = repo.upsert_message
    calls = {"n": 0}

    def flaky(conn, message):
        if message.provider_message_id == "o-2":
            raise RuntimeError("db write failed")
        calls["n"] += 1
        return real(conn, message)

    monkeypatch.setattr("relay.gmail.sync.repo.upsert_message", flaky)
    report = sync_account(conn, ME, client=FakeClient({"t-other": other, "t-three": THREE}))

    assert calls["n"] >= 5  # o-0 and o-1 were really written before the failure, then t-three
    assert [e[0] for e in report.errors] == ["t-other"]
    assert report.threads_synced == 1
    assert count(conn, "threads") == 1  # t-other's thread row and 2 messages rolled back
    assert count(conn, "messages") == 3


def test_nul_bytes_in_headers_do_not_break_a_thread(conn):
    payload = json.loads(json.dumps(THREE))
    payload["messages"][2]["payload"]["headers"].append({"name": "X-Bad", "value": "a\u0000b"})
    report = sync_account(conn, ME, client=FakeClient({"t-three": payload}))
    assert report.errors == []
    assert count(conn, "messages") == 3


def test_first_sync_uses_default_window_and_user_query(conn):
    client = FakeClient({"t-three": THREE})
    report = sync_account(conn, ME, client=client, query="from:alice")
    assert client.queries == [f"newer_than:{DEFAULT_SINCE_DAYS}d from:alice"]
    assert report.query == client.queries[0]


def watermark(conn, email: str = ME):
    return conn.execute(
        "select sync_watermark, last_full_sync_at from accounts where email = %s", (email,)
    ).fetchone()


def test_drafts_are_not_stored(conn):
    report = sync_account(conn, ME, client=FakeClient({"t-draft": WITH_DRAFT}))
    assert report.errors == []
    assert report.messages_inserted == 1
    ids = [r[0] for r in conn.execute("select provider_message_id from messages")]
    assert ids == ["m-d1"]
    assert count(conn, "messages") == 1
    outbound = conn.execute("select count(*) from messages where direction = 'outbound'")
    assert outbound.fetchone()[0] == 0  # the draft was not mistaken for sent mail


def test_thread_holding_only_drafts_stores_nothing(conn):
    only = json.loads(json.dumps(WITH_DRAFT))
    only["messages"] = only["messages"][1:]
    report = sync_account(conn, ME, client=FakeClient({"t-draft": only}))
    assert report.errors == []
    assert (count(conn, "threads"), count(conn, "messages")) == (0, 0)


def test_calendar_invite_is_stored_with_mime_types(conn):
    sync_account(conn, ME, client=FakeClient({"t-cal": {"id": "t-cal", "messages": [CALENDAR]}}))
    mime_types = conn.execute("select raw->'mime_types' from messages").fetchone()[0]
    assert "text/calendar" in mime_types


def test_first_sync_sets_watermark_and_full_sync_time(conn):
    sync_account(conn, ME, client=FakeClient({"t-three": THREE}), now=FIRST_SYNC)
    assert watermark(conn) == (FIRST_SYNC, FIRST_SYNC)


def test_incremental_window_comes_from_the_watermark(conn):
    sync_account(conn, ME, client=FakeClient({"t-three": THREE}), now=FIRST_SYNC)

    now = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)  # 10 days after the watermark
    client = FakeClient({"t-three": THREE})
    report = sync_account(conn, ME, client=client, now=now)
    assert client.queries == [f"newer_than:{10 + INCREMENTAL_SLACK_DAYS}d"]
    assert report.watermark_advanced
    assert watermark(conn) == (now, FIRST_SYNC)  # incremental leaves last_full_sync_at alone

    client = FakeClient({})
    sync_account(conn, ME, client=client, now=now, full=True)
    assert client.queries == [f"newer_than:{DEFAULT_SINCE_DAYS}d"]
    assert watermark(conn) == (now, now)  # a full sync refreshes both

    client = FakeClient({})
    sync_account(conn, ME, client=client, now=now, since_days=30, query="is:unread")
    assert client.queries == ["newer_than:30d is:unread"]  # explicit --days wins


def test_future_dated_message_does_not_pin_the_window(conn):
    """Sender-controlled dates must not influence the incremental window."""
    future = json.loads(json.dumps(THREE))
    for m in future["messages"]:
        m["payload"]["headers"] = [
            h if h["name"] != "Date" else {"name": "Date", "value": FUTURE_DATE}
            for h in m["payload"]["headers"]
        ]
    sync_account(conn, ME, client=FakeClient({"t-three": future}), now=FIRST_SYNC)

    client = FakeClient({})
    sync_account(conn, ME, client=client, now=datetime(2024, 3, 15, 12, 0, tzinfo=UTC))
    assert client.queries == [f"newer_than:{10 + INCREMENTAL_SLACK_DAYS}d"]


def test_failed_thread_leaves_watermark_and_next_run_retries_it(conn):
    flaky = FakeClient({"t-three": THREE, "t-bad": RuntimeError("boom")})
    report = sync_account(conn, ME, client=flaky, now=FIRST_SYNC)
    assert len(report.errors) == 1
    assert not report.watermark_advanced
    assert watermark(conn) == (None, None)

    # Next run: still no watermark, so it covers the full window again and
    # picks up the thread that failed.
    healed = FakeClient({"t-three": THREE, "t-bad": json.loads(json.dumps(WITH_DRAFT))})
    later = datetime(2024, 3, 6, 12, 0, tzinfo=UTC)
    report = sync_account(conn, ME, client=healed, now=later)
    assert healed.queries == [f"newer_than:{DEFAULT_SINCE_DAYS}d"]
    assert report.errors == []
    assert report.threads_synced == 2
    assert watermark(conn) == (later, later)


def test_failure_after_a_good_sync_keeps_the_old_watermark(conn):
    sync_account(conn, ME, client=FakeClient({"t-three": THREE}), now=FIRST_SYNC)

    now = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)
    report = sync_account(conn, ME, client=FakeClient({"t-bad": RuntimeError("boom")}), now=now)
    assert report.errors
    assert watermark(conn) == (FIRST_SYNC, FIRST_SYNC)

    client = FakeClient({"t-three": THREE})
    sync_account(conn, ME, client=client, now=now)  # same range as the failed run
    assert client.queries == [f"newer_than:{10 + INCREMENTAL_SLACK_DAYS}d"]


def test_crash_mid_sync_does_not_advance_the_watermark(conn):
    class Crashing(FakeClient):
        def list_thread_ids(self, query, max_pages=None):
            yield "t-three"
            raise ConnectionError("network died after the first page")

    with pytest.raises(ConnectionError):
        sync_account(conn, ME, client=Crashing({"t-three": THREE}), now=FIRST_SYNC)
    assert count(conn, "messages") == 3  # the first page was kept
    assert watermark(conn) == (None, None)


def test_partial_runs_do_not_advance_the_watermark(conn):
    """A filtered query, a page cap or a short --days did not cover the whole window."""
    for kwargs in ({"query": "from:alice"}, {"max_pages": 1}, {"since_days": 7}):
        client = FakeClient({"t-three": THREE})
        report = sync_account(conn, ME, client=client, now=FIRST_SYNC, **kwargs)
        assert not report.watermark_advanced
        assert watermark(conn) == (None, None)

    # but an explicit window at least as long as the automatic one is fine
    sync_account(conn, ME, client=FakeClient({}), now=FIRST_SYNC, since_days=365)
    assert watermark(conn) == (FIRST_SYNC, FIRST_SYNC)


def test_refresh_error_aborts_the_sync_and_keeps_the_watermark(conn):
    client = FakeClient({"t-three": RefreshError("invalid_grant")})
    with pytest.raises(RefreshError):
        sync_account(conn, ME, client=client, now=FIRST_SYNC)
    assert watermark(conn) == (None, None)


def test_incremental_is_per_account(conn):
    sync_account(conn, ME, client=FakeClient({"t-three": THREE}), now=FIRST_SYNC)
    other = FakeClient({})
    sync_account(conn, "other@example.test", client=other, now=datetime(2024, 3, 15, tzinfo=UTC))
    assert other.queries == [f"newer_than:{DEFAULT_SINCE_DAYS}d"]  # no watermark for this account


def test_resolve_since_days_and_build_query():
    now = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)
    assert resolve_since_days(None, None, False, now) == DEFAULT_SINCE_DAYS
    assert resolve_since_days(FIRST_SYNC, None, False, now) == 10 + INCREMENTAL_SLACK_DAYS
    assert resolve_since_days(FIRST_SYNC, None, True, now) == DEFAULT_SINCE_DAYS
    assert resolve_since_days(FIRST_SYNC, 7, False, now) == 7
    # a watermark "in the future" (clock skew) never yields a negative window
    assert resolve_since_days(datetime(2024, 4, 1, tzinfo=UTC), None, False, now) == (
        INCREMENTAL_SLACK_DAYS
    )
    assert build_query(5) == "newer_than:5d"
    assert build_query(5, "label:x") == "newer_than:5d label:x"
