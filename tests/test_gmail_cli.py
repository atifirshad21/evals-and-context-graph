"""CLI wiring for `relay gmail ...`, with the database and Gmail client faked out."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import pytest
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
