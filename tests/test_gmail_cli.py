"""CLI wiring for `relay gmail ...`, with the database and Gmail client faked out."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import pytest
from google.auth.exceptions import RefreshError
from typer.testing import CliRunner

from relay.gmail import cli
from relay.gmail.auth import AuthError

THREE = json.loads((Path(__file__).parent / "fixtures" / "gmail" / "thread_three.json").read_text())
runner = CliRunner()


class FakeClient:
    def __init__(self, threads):
        self.threads = threads
        self.queries: list[str] = []

    def list_thread_ids(self, query, max_pages=None):
        self.queries.append(query)
        yield from self.threads

    def get_thread(self, thread_id):
        value = self.threads[thread_id]
        if isinstance(value, Exception):
            raise value
        return value


@pytest.fixture
def wired(conn, monkeypatch):
    """Point the CLI at the test database and a fake Gmail client."""
    holder = {"client": FakeClient({"t-three": THREE})}
    monkeypatch.setattr(cli.db, "connect", lambda: nullcontext(conn))
    monkeypatch.setattr(
        "relay.gmail.sync.GmailClient.for_account", classmethod(lambda c, email: holder["client"])
    )
    return holder


def test_accounts_empty_then_listed(wired):
    result = runner.invoke(cli.app, ["accounts"])
    assert result.exit_code == 0
    assert "no accounts" in result.output

    assert runner.invoke(cli.app, ["sync", "--email", "me@example.test"]).exit_code == 0
    result = runner.invoke(cli.app, ["accounts"])
    assert "me@example.test" in result.output
    assert "messages=3" in result.output


def test_sync_command_reports_and_passes_options(wired):
    result = runner.invoke(
        cli.app, ["sync", "--email", "Me@Example.test", "--days", "9", "--query", "from:alice"]
    )
    assert result.exit_code == 0, result.output
    assert "messages_inserted=3" in result.output
    assert wired["client"].queries == ["newer_than:9d from:alice"]


def test_sync_command_exits_nonzero_on_thread_errors(wired):
    wired["client"] = FakeClient({"t-three": THREE, "t-bad": RuntimeError("boom")})
    result = runner.invoke(cli.app, ["sync", "--email", "me@example.test"])
    assert result.exit_code == 1
    assert "t-bad" in result.output
    assert "threads_synced=1" in result.output


def test_sync_all_covers_every_account_and_reports_auth_failures(wired, monkeypatch):
    assert runner.invoke(cli.app, ["sync", "--email", "a@example.test"]).exit_code == 0
    assert runner.invoke(cli.app, ["sync", "--email", "b@example.test"]).exit_code == 0

    def for_account(c, email):
        if email == "b@example.test":
            raise AuthError("no token for b@example.test")
        return FakeClient({})

    monkeypatch.setattr("relay.gmail.sync.GmailClient.for_account", classmethod(for_account))
    result = runner.invoke(cli.app, ["sync-all", "--full"])
    assert result.exit_code == 1
    assert "a@example.test: query='newer_than:180d'" in result.output
    assert "no token for b@example.test" in result.output


def test_sync_all_survives_a_refresh_error_and_still_syncs_the_rest(wired, monkeypatch):
    for email in ("a@example.test", "b@example.test", "c@example.test"):
        assert runner.invoke(cli.app, ["sync", "--email", email]).exit_code == 0

    def for_account(c, email):
        if email == "b@example.test":
            raise RefreshError("invalid_grant: Token has been expired or revoked.")
        return FakeClient({"t-three": THREE})

    monkeypatch.setattr("relay.gmail.sync.GmailClient.for_account", classmethod(for_account))
    result = runner.invoke(cli.app, ["sync-all", "--full"])
    assert result.exit_code == 1
    assert "b@example.test: needs re-authorization, run `relay gmail auth`" in result.output
    assert "a@example.test: query=" in result.output  # before the failure
    assert "c@example.test: query=" in result.output  # after it: the loop kept going


def test_sync_all_exits_zero_when_every_account_succeeds(wired, monkeypatch):
    assert runner.invoke(cli.app, ["sync", "--email", "a@example.test"]).exit_code == 0
    monkeypatch.setattr(
        "relay.gmail.sync.GmailClient.for_account", classmethod(lambda c, e: FakeClient({}))
    )
    assert runner.invoke(cli.app, ["sync-all"]).exit_code == 0


def test_sync_command_reports_refresh_error_cleanly(wired, monkeypatch):
    def for_account(c, email):
        raise RefreshError("invalid_grant")

    monkeypatch.setattr("relay.gmail.sync.GmailClient.for_account", classmethod(for_account))
    result = runner.invoke(cli.app, ["sync", "--email", "me@example.test"])
    assert result.exit_code == 1
    assert "relay gmail auth" in result.output


def test_auth_docs_warn_that_compose_scope_can_send():
    from relay.gmail import auth

    assert "users.messages.send" in (cli.auth_command.__doc__ or "")
    assert "SENDING" in (auth.__doc__ or "") + open(auth.__file__).read()
