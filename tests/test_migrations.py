import psycopg
import pytest

from relay import repo
from relay.db import MIGRATIONS_DIR, applied_versions, migration_files, run_migrations_on

EXPECTED_TABLES = {
    "accounts",
    "people",
    "person_emails",
    "threads",
    "messages",
    "meetings",
    "triage_decisions",
    "drafts",
    "decisions",
    "outcomes",
    "triage_misses",
    "gap_labels",
    "feedback_labels",
    "eval_runs",
    "gmail_drafts",
    "meeting_facts",
    "person_memory",
    "style_profiles",
    "user_facts",
    "draft_ratings",
    "graph_nodes",
    "graph_edges",
    "schema_migrations",
}


def test_migrations_apply_cleanly(fresh_db):
    conn, _ = fresh_db
    applied = run_migrations_on(conn)
    assert applied == [p.stem for p in migration_files(MIGRATIONS_DIR)]
    assert applied_versions(conn) == applied

    tables = {
        r[0]
        for r in conn.execute(
            "select table_name from information_schema.tables "
            "where table_schema = 'public' and table_type = 'BASE TABLE'"
        )
    }
    assert tables == EXPECTED_TABLES
    views = {
        r[0]
        for r in conn.execute(
            "select table_name from information_schema.views where table_schema = 'public'"
        )
    }
    assert views == {"v_accept_rate_weekly", "v_prediction_accuracy"}


def test_migrations_are_idempotent(fresh_db):
    conn, _ = fresh_db
    first = run_migrations_on(conn)
    assert first
    assert run_migrations_on(conn) == []
    (count,) = conn.execute("select count(*) from schema_migrations").fetchone()
    assert count == len(first)


def test_failed_migration_rolls_back(fresh_db, tmp_path):
    conn, _ = fresh_db
    (tmp_path / "0001_good.sql").write_text("create table good (id int);")
    (tmp_path / "0002_bad.sql").write_text("create table half (id int); select 1/0;")
    try:
        run_migrations_on(conn, tmp_path)
    except Exception:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected the bad migration to fail")
    assert applied_versions(conn) == ["0001_good"]
    assert conn.execute("select to_regclass('public.half')").fetchone()[0] is None


def test_row_level_security_enabled_everywhere_with_no_policies(conn):
    rows = conn.execute(
        "select c.relname, c.relrowsecurity from pg_class c "
        "join pg_namespace n on n.oid = c.relnamespace "
        "where n.nspname = 'public' and c.relkind = 'r'"
    ).fetchall()
    assert {name for name, _ in rows} == EXPECTED_TABLES
    assert all(enabled for _, enabled in rows), rows
    (policies,) = conn.execute("select count(*) from pg_policies").fetchone()
    assert policies == 0


def test_decisions_judge_column_exists(fresh_db):
    conn, _ = fresh_db
    run_migrations_on(conn)
    assert "0003_decision_judge" in applied_versions(conn)
    (dtype,) = conn.execute(
        "select data_type from information_schema.columns "
        "where table_name = 'decisions' and column_name = 'judge'"
    ).fetchone()
    assert dtype == "jsonb"


def test_gap_labels_is_append_only_and_unique_per_decision_item(conn, seed):
    from relay.models import Decision, Draft

    assert "0004_gap_labels" in applied_versions(conn)
    _, thread, _ = seed
    draft = repo.insert_draft(conn, Draft(thread_id=thread.id, kind="reply", body="Hi"))
    decision = repo.insert_decision(conn, Decision(draft_id=draft.id, label="edit"))
    insert = "insert into gap_labels (decision_id, item, category, kind) values (%s, %s, %s, %s)"
    conn.execute(insert, (decision.id, "meeting time", "availability", "user_only"))

    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(insert, (decision.id, "meeting time", "availability", "user_only"))
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(insert, (decision.id, "x", "availability", "sometimes"))
    for statement in (
        "update gap_labels set category = 'other'",
        "delete from gap_labels",
        "truncate gap_labels",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(statement)
    assert conn.execute("select count(*) from gap_labels").fetchone() == (1,)


def test_feedback_labels_is_append_only_and_unique_per_decision(conn, seed):
    from relay.models import Decision, Draft

    assert "0005_feedback_labels" in applied_versions(conn)
    _, thread, _ = seed
    draft = repo.insert_draft(conn, Draft(thread_id=thread.id, kind="reply", body="Hi"))
    decision = repo.insert_decision(conn, Decision(draft_id=draft.id, label="respond"))
    insert = "insert into feedback_labels (decision_id, intent) values (%s, %s)"
    conn.execute(insert, (decision.id, "ignore_reason"))

    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(insert, (decision.id, "answer"))
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            insert,
            (repo.insert_decision(conn, Decision(draft_id=draft.id, label="respond")).id, "maybe"),
        )
    for statement in (
        "update feedback_labels set intent = 'answer'",
        "delete from feedback_labels",
        "truncate feedback_labels",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(statement)
    assert conn.execute("select count(*) from feedback_labels").fetchone() == (1,)


def test_gmail_drafts_is_append_only_with_checked_actions(conn, seed):
    from relay.models import Draft

    assert "0008_gmail_drafts" in applied_versions(conn)
    _, thread, _ = seed
    draft = repo.insert_draft(conn, Draft(thread_id=thread.id, kind="reply", body="Hi"))
    insert = (
        "insert into gmail_drafts (draft_id, account_email, gmail_draft_id, action) "
        "values (%s, 'me@example.test', 'g-1', %s)"
    )
    conn.execute(insert, (draft.id, "created"))
    conn.execute(insert, (draft.id, "replaced"))
    conn.execute(insert, (draft.id, "deleted"))

    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(insert, (draft.id, "sent"))
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute(insert, ("00000000-0000-0000-0000-000000000000", "created"))
    for statement in (
        "update gmail_drafts set action = 'created'",
        "delete from gmail_drafts",
        "truncate gmail_drafts",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(statement)

    from relay.drafting.gmail_sync import current_gmail_draft_id

    assert conn.execute("select count(*) from gmail_drafts").fetchone() == (3,)
    assert current_gmail_draft_id(conn, draft.id) is None  # the latest entry is 'deleted'
    conn.execute(insert, (draft.id, "created"))
    assert current_gmail_draft_id(conn, draft.id) == "g-1"


def test_person_memory_is_versioned_append_only_with_people_columns(conn):
    assert "0010_person_memory" in applied_versions(conn)
    columns = {
        r[0]
        for r in conn.execute(
            "select column_name from information_schema.columns where table_name = 'people'"
        )
    }
    assert {"primary_email", "raw"} <= columns

    person = conn.execute("insert into people (name) values ('P') returning id").fetchone()[0]
    insert = "insert into person_memory (person_id, version, page_md) values (%s, %s, 'page')"
    conn.execute(insert, (person, 1))
    conn.execute(insert, (person, 2))
    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(insert, (person, 2))
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute(insert, ("00000000-0000-0000-0000-000000000000", 1))
    for statement in (
        "update person_memory set page_md = 'x'",
        "delete from person_memory",
        "truncate person_memory",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
            conn.execute(statement)
    (latest,) = conn.execute(
        "select max(version) from person_memory where person_id = %s", (person,)
    ).fetchone()
    assert latest == 2
    assert conn.execute("select sources from person_memory limit 1").fetchone() == ({},)
