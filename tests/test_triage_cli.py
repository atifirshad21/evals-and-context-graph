"""Triage sub-app smoke tests. Data is rule-decidable, so no model is ever called."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from typer.testing import CliRunner

from relay import repo
from relay.db import run_migrations_on
from relay.models import Account, Message, Thread
from relay.triage.cli import app

runner = CliRunner()
NOW = datetime.now(UTC)


@pytest.fixture
def cli_db(fresh_db, monkeypatch):
    conn, url = fresh_db
    run_migrations_on(conn)
    monkeypatch.setattr("relay.db.connect", lambda: psycopg.connect(url, autocommit=True))
    account = repo.upsert_account(conn, Account(email="me@example.test"))
    thread = repo.upsert_thread(
        conn, Thread(account_id=account.id, provider_thread_id="t", subject="Big sale")
    )
    repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id="m",
            direction="inbound",
            from_email="deals@shop.test",
            sent_at=NOW - timedelta(days=20),
            labels=["CATEGORY_PROMOTIONS"],
        ),
    )
    return conn, account


def test_run_dry_run_then_real_then_digest_and_eval(cli_db):
    conn, _ = cli_db
    base = ["--email", "me@example.test"]

    out = runner.invoke(app, ["run", *base, "--days", "30", "--dry-run"])
    assert out.exit_code == 0, out.output
    assert "1 message(s) triaged (dry run" in out.output
    assert conn.execute("select count(*) from triage_decisions").fetchone()[0] == 0

    out = runner.invoke(app, ["run", *base, "--days", "30"])
    assert out.exit_code == 0, out.output
    assert "ignore" in out.output
    assert conn.execute("select count(*) from triage_decisions").fetchone()[0] == 1

    out = runner.invoke(app, ["digest", *base, "--days", "1"])
    assert out.exit_code == 0 and "Big sale" in out.output

    out = runner.invoke(app, ["eval", *base, "--limit", "5"])
    assert out.exit_code == 0, out.output
    assert "Confusion matrix" in out.output and "decided by rules: 1 (100%)" in out.output

    out = runner.invoke(app, ["misses", *base])
    assert out.exit_code == 0 and "0 new miss(es)" in out.output

    out = runner.invoke(app, ["followups", *base, "--silence-days", "7", "--dry-run"])
    assert out.exit_code == 0 and "0 follow-up candidate(s)" in out.output
