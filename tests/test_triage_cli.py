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

    out = runner.invoke(app, ["digest", *base, "--days", "30"])
    assert out.exit_code == 0 and "Big sale" not in out.output  # ignored mail is hidden
    assert "1 message(s)" in out.output and "Caught misses" in out.output

    out = runner.invoke(app, ["digest", *base, "--days", "30", "--show-ignored"])
    assert out.exit_code == 0 and "Big sale" in out.output

    out = runner.invoke(app, ["eval", *base, "--limit", "5"])
    assert out.exit_code == 0, out.output
    assert "Confusion matrix" in out.output and "decided by rules: 1 (100%)" in out.output

    out = runner.invoke(app, ["misses", *base])
    assert out.exit_code == 0 and "0 new miss(es)" in out.output

    out = runner.invoke(app, ["followups", *base, "--silence-days", "7", "--dry-run"])
    assert out.exit_code == 0 and "0 follow-up candidate(s)" in out.output


def test_eval_flags_rules_only_sample_and_validation(cli_db):
    base = ["eval", "--email", "me@example.test", "--limit", "5"]

    out = runner.invoke(app, [*base, "--rules-only", "--sample", "stratified"])
    assert out.exit_code == 0, out.output
    assert "Sampling: stratified" in out.output
    assert "Rules-only" in out.output and "decided by rules: 1 (100%)" in out.output

    out = runner.invoke(app, [*base, "--model-only"])
    assert out.exit_code == 0, out.output  # the only message is rule-decided, so skipped
    assert "Model-only: 1 rule-decided message(s) skipped" in out.output

    out = runner.invoke(app, [*base, "--sample", "random"])
    assert out.exit_code != 0 and "--sample must be one of" in out.output

    out = runner.invoke(app, [*base, "--rules-only", "--model-only"])
    assert out.exit_code != 0 and "cannot be combined" in out.output

    out = runner.invoke(app, [*base, "--rules-only", "--repeats", "2"])
    assert out.exit_code != 0

    out = runner.invoke(app, ["eval", "--help"], env={"COLUMNS": "400"})
    assert "--repeats" in out.output and "Cost scales with N" in out.output
