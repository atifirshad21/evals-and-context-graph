"""History-based incremental sync: a fake client, a real (throwaway) Postgres, no network."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httplib2
import pytest
from googleapiclient.errors import HttpError

from relay.db import run_migrations_on
from relay.gmail.client import GmailClient
from relay.gmail.sync import DEFAULT_SINCE_DAYS, sync_account, sync_account_incremental

FIXTURES = Path(__file__).parent / "fixtures" / "gmail"
ME = "me@example.test"
THREE = json.loads((FIXTURES / "thread_three.json").read_text())
WITH_DRAFT = json.loads((FIXTURES / "thread_with_draft.json").read_text())
T0 = datetime(2024, 3, 5, 12, 0, tzinfo=UTC)
T1 = datetime(2024, 3, 5, 12, 1, tzinfo=UTC)


def http_error(status: int) -> HttpError:
    return HttpError(httplib2.Response({"status": status}), b"{}")


def added(message_id: str, thread_id: str | None = "t-three") -> dict:
    message = {"id": message_id, "labelIds": ["INBOX"]}
    if thread_id:
        message["threadId"] = thread_id
    return {"message": message}


class FakeClient:
    """Window listing plus profile and history. `pages` is a list of list_history responses."""

    def __init__(self, threads=None, profile="100", pages=None, history_error=None, minimal=None):
        self.threads = threads or {}
        self.profile = profile
        self.pages = pages if pages is not None else [{"historyId": profile}]
        self.history_error = history_error
        self.minimal = minimal or {}
        self.queries: list[str] = []
        self.history_calls: list[tuple[str, str | None]] = []
        self.fetched: list[str] = []
        self.minimal_fetched: list[str] = []
        self.profile_calls = 0

    def list_thread_ids(self, query, max_pages=None):
        self.queries.append(query)
        yield from self.threads

    def get_thread(self, thread_id):
        self.fetched.append(thread_id)
        return self.threads[thread_id]

    def get_profile(self):
        self.profile_calls += 1
        return {"emailAddress": ME, "historyId": self.profile}

    def list_history(self, start_history_id, page_token=None):
        self.history_calls.append((start_history_id, page_token))
        if self.history_error:
            raise self.history_error
        return self.pages[len(self.history_calls) - 1]

    def get_message(self, message_id, format="minimal"):
        self.minimal_fetched.append(message_id)
        return {"id": message_id, "threadId": self.minimal[message_id]}


def history_id(conn) -> str | None:
    return conn.execute("select history_id from accounts where email = %s", (ME,)).fetchone()[0]


def seed(conn, profile="100"):
    sync_account(conn, ME, client=FakeClient({"t-three": THREE}, profile=profile), now=T0)
    assert history_id(conn) == profile


def test_migration_adds_history_id_column(fresh_db):
    conn, _ = fresh_db
    applied = run_migrations_on(conn)
    assert "0006_history_cursor" in applied
    row = conn.execute(
        "select data_type, is_nullable from information_schema.columns "
        "where table_name = 'accounts' and column_name = 'history_id'"
    ).fetchone()
    assert row == ("text", "YES")
    assert run_migrations_on(conn) == []  # idempotent


def test_no_history_id_runs_window_sync_then_stores_profile_id(conn):
    client = FakeClient({"t-three": THREE}, profile="100")
    report = sync_account(conn, ME, client=client, now=T0)

    assert client.queries == [f"newer_than:{DEFAULT_SINCE_DAYS}d"]
    assert client.history_calls == []
    assert history_id(conn) == "100"
    assert report.messages_inserted == 3
    assert report.api_calls == 3  # profile + one list page + one thread get


def test_sync_account_incremental_without_history_id_does_the_same(conn):
    client = FakeClient({"t-three": THREE}, profile="77")
    report = sync_account_incremental(conn, ME, client=client, now=T0)
    assert client.queries and client.history_calls == []
    assert history_id(conn) == "77"
    assert report.errors == []


def test_two_added_messages_in_one_thread_fetch_that_thread_once(conn):
    seed(conn, "100")
    client = FakeClient(
        {"t-three": THREE},
        pages=[
            {
                "history": [
                    {"id": "101", "messagesAdded": [added("m-3a")]},
                    {"id": "102", "messagesAdded": [added("m-3b")]},
                ],
                "historyId": "103",
            }
        ],
    )
    report = sync_account(conn, ME, client=client, now=T1)

    assert client.history_calls == [("100", None)]
    assert client.fetched == ["t-three"]
    assert client.queries == []  # no window search
    assert (report.threads_seen, report.threads_synced) == (1, 1)
    assert (report.messages_inserted, report.messages_updated) == (0, 3)  # re-upsert of the thread
    assert history_id(conn) == "103"
    assert report.api_calls == 2  # one history page + one thread get


def test_history_is_paged_and_threads_deduplicated_across_pages(conn):
    seed(conn, "100")
    other = json.loads(json.dumps(THREE))
    other["id"] = "t-other"
    for i, m in enumerate(other["messages"]):
        m["id"] = f"o-{i}"
    client = FakeClient(
        {"t-three": THREE, "t-other": other},
        pages=[
            {
                "history": [{"id": "101", "messagesAdded": [added("m-3a")]}],
                "nextPageToken": "p2",
                "historyId": "110",
            },
            {
                "history": [
                    {"id": "105", "messagesAdded": [added("o-0", "t-other")]},
                    {"id": "106", "labelsAdded": [added("m-3a")]},
                ],
                "historyId": "110",
            },
        ],
    )
    report = sync_account(conn, ME, client=client, now=T1)

    assert client.history_calls == [("100", None), ("100", "p2")]
    assert client.fetched == ["t-three", "t-other"]
    assert report.messages_inserted == 3  # t-other is new
    assert history_id(conn) == "110"
    assert report.api_calls == 4  # two history pages + two thread gets


def test_empty_history_fetches_no_threads_and_keeps_the_id(conn):
    seed(conn, "100")
    client = FakeClient(pages=[{"historyId": "100"}])
    report = sync_account(conn, ME, client=client, now=T1)

    assert client.fetched == [] and client.queries == []
    assert client.profile_calls == 0
    assert (report.threads_seen, report.messages_inserted, report.messages_updated) == (0, 0, 0)
    assert report.api_calls == 1  # the whole cost of a quiet minute
    assert history_id(conn) == "100"
    assert report.watermark_advanced


def test_empty_history_without_a_returned_id_uses_the_profile(conn):
    seed(conn, "100")
    client = FakeClient(profile="120", pages=[{}])
    report = sync_account(conn, ME, client=client, now=T1)
    assert client.fetched == []
    assert history_id(conn) == "120"
    assert report.api_calls == 2  # history + profile


def test_label_only_changes_refetch_the_thread_and_refresh_labels(conn):
    seed(conn, "100")
    changed = json.loads(json.dumps(THREE))
    changed["messages"][2]["labelIds"] = ["INBOX", "STARRED"]
    client = FakeClient(
        {"t-three": changed},
        pages=[
            {
                "history": [
                    {"id": "101", "labelsAdded": [added("m-3c")]},
                    {"id": "102", "labelsRemoved": [added("m-3c")]},
                ],
                "historyId": "102",
            }
        ],
    )
    sync_account(conn, ME, client=client, now=T1)

    assert client.fetched == ["t-three"]
    labels = conn.execute(
        "select labels from messages where provider_message_id = 'm-3c'"
    ).fetchone()[0]
    assert labels == ["INBOX", "STARRED"]


def test_history_entries_without_thread_id_look_it_up_with_a_minimal_get(conn):
    seed(conn, "100")
    client = FakeClient(
        {"t-three": THREE},
        minimal={"m-3a": "t-three"},
        pages=[{"history": [{"id": "101", "messagesAdded": [added("m-3a", None)]}]}],
    )
    report = sync_account(conn, ME, client=client, now=T1)
    assert client.minimal_fetched == ["m-3a"]
    assert client.fetched == ["t-three"]
    assert history_id(conn) == "101"
    assert report.api_calls == 3  # history + minimal get + thread get


def test_drafts_in_history_threads_are_still_skipped_by_the_parser(conn):
    seed(conn, "100")
    client = FakeClient(
        {"t-draft": WITH_DRAFT},
        pages=[
            {
                "history": [{"id": "101", "messagesAdded": [added("m-d2", "t-draft")]}],
                "historyId": "101",
            }  # fmt: skip
        ],
    )
    sync_account(conn, ME, client=client, now=T1)
    ids = {r[0] for r in conn.execute("select provider_message_id from messages")}
    assert "m-d1" in ids
    assert not any(
        "DRAFT" in (r[0] or []) for r in conn.execute("select labels from messages").fetchall()
    )


def test_expired_history_id_falls_back_to_window_and_reseeds(conn):
    seed(conn, "100")
    client = FakeClient({"t-three": THREE}, profile="900", history_error=http_error(404))
    report = sync_account(conn, ME, client=client, now=T1)

    assert client.history_calls == [("100", None)]
    assert len(client.queries) == 1 and client.queries[0].startswith("newer_than:")
    assert history_id(conn) == "900"
    assert any("expired" in n and "100" in n for n in report.notes)
    assert report.api_calls == 4  # failed history + profile + list page + thread get
    assert report.errors == []


def test_expired_history_with_failing_window_leaves_the_id_cleared(conn):
    seed(conn, "100")

    class Broken(FakeClient):
        def get_thread(self, thread_id):
            raise RuntimeError("boom")

    client = Broken({"t-three": THREE}, profile="900", history_error=http_error(404))
    report = sync_account(conn, ME, client=client, now=T1)
    assert report.errors
    assert history_id(conn) is None  # next run does the window sync again


def test_non_404_history_error_propagates_and_keeps_the_id(conn):
    seed(conn, "100")
    client = FakeClient(history_error=http_error(403))
    with pytest.raises(HttpError):
        sync_account(conn, ME, client=client, now=T1)
    assert history_id(conn) == "100"


def test_failed_thread_does_not_advance_the_id(conn):
    seed(conn, "100")

    class Broken(FakeClient):
        def get_thread(self, thread_id):
            raise RuntimeError("boom")

    client = Broken(pages=[{"history": [{"id": "101", "messagesAdded": [added("m-3a")]}],
                            "historyId": "101"}])  # fmt: skip
    report = sync_account(conn, ME, client=client, now=T1)
    assert [e[0] for e in report.errors] == ["t-three"]
    assert history_id(conn) == "100"  # retried next run


def test_deleted_thread_is_skipped_not_an_error(conn):
    seed(conn, "100")

    class Gone(FakeClient):
        def get_thread(self, thread_id):
            raise http_error(404)

    client = Gone(pages=[{"history": [{"id": "101", "messagesAdded": [added("m-3a")]}],
                          "historyId": "101"}])  # fmt: skip
    report = sync_account(conn, ME, client=client, now=T1)
    assert report.errors == []
    assert history_id(conn) == "101"
    assert any("t-three" in n for n in report.notes)


def test_explicit_options_bypass_history_and_full_reseeds(conn):
    seed(conn, "100")

    client = FakeClient({"t-three": THREE}, profile="200")
    sync_account(conn, ME, client=client, now=T1, since_days=7)
    assert client.history_calls == [] and client.profile_calls == 0
    assert history_id(conn) == "100"  # a partial window run leaves the cursor alone

    client = FakeClient({"t-three": THREE}, profile="300")
    sync_account(conn, ME, client=client, now=T1, query="from:alice")
    assert client.history_calls == [] and history_id(conn) == "100"

    client = FakeClient({"t-three": THREE}, profile="400")
    sync_account(conn, ME, client=client, now=T1, full=True)
    assert client.queries == [f"newer_than:{DEFAULT_SINCE_DAYS}d"]
    assert client.history_calls == []
    assert history_id(conn) == "400"  # --full re-seeds


def test_client_without_profile_support_still_syncs_and_stores_no_id(conn):
    class Plain:
        def list_thread_ids(self, query, max_pages=None):
            yield "t-three"

        def get_thread(self, thread_id):
            return THREE

    report = sync_account(conn, ME, client=Plain(), now=T0)
    assert report.errors == [] and report.messages_inserted == 3
    assert history_id(conn) is None


# --- GmailClient request shapes -------------------------------------------------


class Recorder:
    """Records the arguments of each chained discovery call and returns a canned response."""

    def __init__(self, response):
        self.response = response
        self.calls: list[tuple[str, dict]] = []

    def __getattr__(self, name):
        def call(**kwargs):
            self.calls.append((name, kwargs))
            return self

        return call

    def execute(self, num_retries=0):
        return self.response


def test_client_history_profile_and_minimal_message_requests():
    rec = Recorder({"historyId": "5"})
    client = GmailClient(rec, ME)

    assert client.get_profile() == {"historyId": "5"}
    client.list_history("4", "tok")
    client.get_message("m1")

    names = [c[0] for c in rec.calls]
    assert names == ["users", "getProfile", "users", "history", "list", "users", "messages", "get"]
    assert rec.calls[1][1] == {"userId": "me"}
    assert rec.calls[4][1] == {
        "userId": "me",
        "startHistoryId": "4",
        "historyTypes": ["messageAdded", "labelAdded", "labelRemoved"],
        "pageToken": "tok",
    }
    assert rec.calls[7][1] == {"userId": "me", "id": "m1", "format": "minimal"}
