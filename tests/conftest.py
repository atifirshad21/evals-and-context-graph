"""Shared fixtures: a throwaway Postgres (via pgserver) with migrations applied.

If pgserver cannot be imported or started, every test that needs a database is
skipped with the underlying reason rather than silently passing.
"""

from __future__ import annotations

import itertools
import shutil
import tempfile
from datetime import UTC, datetime

import psycopg
import pytest

from relay import repo
from relay.db import run_migrations_on
from relay.models import Account, Message, Thread

_db_counter = itertools.count()


@pytest.fixture(scope="session")
def pg_server():
    try:
        import pgserver

        # Short path: the Postgres unix socket lives inside this directory and
        # macOS limits socket paths to ~100 characters.
        pgdata = tempfile.mkdtemp(prefix="relaypg")
        server = pgserver.get_server(pgdata, cleanup_mode="delete")
        with psycopg.connect(server.get_uri()) as probe:
            probe.execute("select 1")
    except Exception as exc:  # noqa: BLE001 - report any startup failure as a skip reason
        pytest.skip(f"pgserver could not start a Postgres instance: {exc!r}")
    yield server
    server.cleanup()
    shutil.rmtree(pgdata, ignore_errors=True)


@pytest.fixture
def fresh_db(pg_server):
    """A new empty database on the shared server: (connection, database url)."""
    name = f"relay_test_{next(_db_counter)}"
    with psycopg.connect(pg_server.get_uri(), autocommit=True) as admin:
        admin.execute(f'create database "{name}"')
    url = pg_server.get_uri(database=name)
    conn = psycopg.connect(url, autocommit=True)
    yield conn, url
    conn.close()
    # Drop the database afterwards: a full run creates one per test, and leaving
    # them behind grew the throwaway server to several gigabytes.
    with psycopg.connect(pg_server.get_uri(), autocommit=True) as admin:
        admin.execute(f'drop database if exists "{name}" with (force)')


@pytest.fixture
def conn(fresh_db):
    """A connection to a fresh, fully migrated database."""
    connection, _ = fresh_db
    run_migrations_on(connection)
    return connection


@pytest.fixture
def seed(conn):
    """One account, thread and message to hang event rows off."""
    account = repo.upsert_account(conn, Account(email="me@example.test", display_name="Me"))
    thread = repo.upsert_thread(
        conn, Thread(account_id=account.id, provider_thread_id="t-1", subject="Hello")
    )
    message = repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id="m-1",
            direction="inbound",
            from_email="alice@example.test",
            to_emails=["me@example.test"],
            sent_at=datetime(2024, 3, 4, 9, 0, tzinfo=UTC),
        ),
    )
    return account, thread, message


@pytest.fixture(autouse=True)
def no_real_intent_model(monkeypatch):
    """Notes the prefix rules do not recognise would otherwise reach the real Haiku
    classifier (a paid call) whenever a key is in .env. Tests that care inject their own."""
    from relay import preferences

    class _AlwaysAnswer:
        model_name = "test-intent-default"

        def invoke(self, payload):
            return preferences.IntentVerdict(intent="answer", reason="test default")

    monkeypatch.setattr(preferences, "default_intent_model", lambda: _AlwaysAnswer())


@pytest.fixture(autouse=True)
def no_voice_trust_override(monkeypatch):
    """A RELAY_VOICE_TRUST left in the shell must not decide what a test sees."""
    monkeypatch.delenv("RELAY_VOICE_TRUST", raising=False)
