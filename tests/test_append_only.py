import psycopg
import pytest

from relay import repo
from relay.models import Decision, Draft, Outcome, TriageDecision, TriageMiss

EVENT_TABLES = ["triage_decisions", "drafts", "decisions", "outcomes", "triage_misses"]


@pytest.fixture
def events(conn, seed):
    account, thread, message = seed
    repo.insert_triage_decision(
        conn, TriageDecision(message_id=message.id, account_id=account.id, label="ignore")
    )
    draft = repo.insert_draft(conn, Draft(thread_id=thread.id, kind="reply", body="Hi"))
    repo.insert_decision(conn, Decision(draft_id=draft.id, label="accept"))
    repo.insert_outcome(conn, Outcome(thread_id=thread.id, kind="no_reply_7d"))
    repo.insert_triage_miss(conn, TriageMiss(message_id=message.id, detected_via="digest_flag"))


def test_update_and_delete_on_decisions_raise(conn, events):
    with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
        conn.execute("update decisions set label = 'ignore'")
    with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
        conn.execute("delete from decisions")
    assert conn.execute("select label from decisions").fetchall() == [("accept",)]


@pytest.mark.parametrize("table", EVENT_TABLES)
def test_every_event_table_forbids_update_delete_truncate(conn, events, table):
    (before,) = conn.execute(f"select count(*) from {table}").fetchone()
    assert before == 1
    for statement in (
        f"update {table} set created_at = now()",
        f"delete from {table}",
        f"truncate {table} cascade",
    ):
        with pytest.raises(psycopg.errors.RestrictViolation):
            conn.execute(statement)
    (after,) = conn.execute(f"select count(*) from {table}").fetchone()
    assert after == before


def test_reference_tables_remain_mutable(conn, seed):
    account, _, _ = seed
    conn.execute("update accounts set display_name = 'Renamed' where id = %s", (account.id,))
    assert conn.execute("select display_name from accounts").fetchone() == ("Renamed",)
