"""Migration 0002: sync state columns, array indexes and uniqueness guards."""

from __future__ import annotations

import shutil

import psycopg
import pytest

from relay.db import MIGRATIONS_DIR, run_migrations_on

MIGRATION = "0002_sync_state_and_indexes"


def columns(conn, table: str) -> dict[str, str]:
    return {
        r[0]: r[1]
        for r in conn.execute(
            "select column_name, data_type from information_schema.columns "
            "where table_schema = 'public' and table_name = %s",
            (table,),
        )
    }


def index_def(conn, name: str) -> str | None:
    row = conn.execute(
        "select indexdef from pg_indexes where schemaname = 'public' and indexname = %s", (name,)
    ).fetchone()
    return row[0] if row else None


def test_migration_applies_on_an_empty_database(fresh_db):
    conn, _ = fresh_db
    applied = run_migrations_on(conn)
    assert applied[:2] == ["0001_init", MIGRATION]

    cols = columns(conn, "accounts")
    assert cols["sync_watermark"] == "timestamp with time zone"
    assert cols["last_full_sync_at"] == "timestamp with time zone"
    assert "gin" in index_def(conn, "messages_to_emails_gin_idx")
    assert "gin" in index_def(conn, "messages_cc_emails_gin_idx")


def test_migration_upgrades_a_database_that_already_has_data(fresh_db, tmp_path):
    conn, _ = fresh_db
    shutil.copy(MIGRATIONS_DIR / "0001_init.sql", tmp_path / "0001_init.sql")
    assert run_migrations_on(conn, tmp_path) == ["0001_init"]
    conn.execute("insert into accounts (email) values ('old@example.test')")

    assert run_migrations_on(conn)[0] == MIGRATION  # later migrations follow
    row = conn.execute(
        "select sync_watermark, last_full_sync_at from accounts where email = 'old@example.test'"
    ).fetchone()
    assert row == (None, None)  # existing accounts have no watermark, so they full-sync


def test_two_draft_followup_decisions_for_one_message_are_rejected(conn, seed):
    account, _, message = seed
    sql = "insert into triage_decisions (message_id, account_id, label) values (%s, %s, %s)"
    conn.execute(sql, (message.id, account.id, "draft_followup"))
    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(sql, (message.id, account.id, "draft_followup"))

    # the guard is only for draft_followup: other labels may repeat
    conn.execute(sql, (message.id, account.id, "draft_reply"))
    conn.execute(sql, (message.id, account.id, "draft_reply"))
    conn.execute(sql, (message.id, account.id, "ignore"))
    assert conn.execute("select count(*) from triage_decisions").fetchone()[0] == 4


def test_triage_misses_are_unique_per_message(conn, seed):
    _, _, message = seed
    sql = "insert into triage_misses (message_id, detected_via) values (%s, %s)"
    conn.execute(sql, (message.id, "manual_reply"))
    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(sql, (message.id, "digest_flag"))
