"""`relay graph build`: the dry run is reliable in both connection modes, and the number of
queries does not grow with the number of threads."""

from __future__ import annotations

import re

import psycopg
import pytest
from typer.testing import CliRunner

from graph_world import acme_world, vandelay_world
from relay import repo
from relay.graph import cli as graph_cli
from relay.graph.link import build
from relay.models import Account
from test_drafting_support import add_message, add_thread, day

runner = CliRunner()


class _Borrowed:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self.conn

    def __exit__(self, *exc):
        return False


def graph_rows(conn):
    return tuple(
        conn.execute(f"select count(*) from {t}").fetchone()[0]
        for t in ("graph_nodes", "graph_edges")
    )


@pytest.mark.parametrize("autocommit", [True, False])
def test_cli_dry_run_prints_the_report_and_writes_nothing(fresh_db, conn, monkeypatch, autocommit):
    acme_world(conn)
    vandelay_world(conn)
    _, url = fresh_db
    cli_conn = psycopg.connect(url, autocommit=autocommit)
    monkeypatch.setattr(graph_cli.db, "connect", lambda: _Borrowed(cli_conn))
    try:
        result = runner.invoke(
            graph_cli.app, ["build", "--dry-run", "--no-model", "--since-days", "5000"]
        )
        assert result.exit_code == 0, result.output
        assert result.exception is None
        assert "threads linked=8" in result.output and "dry run, nothing written" in result.output
        if not autocommit:
            cli_conn.commit()
    finally:
        cli_conn.close()
    assert graph_rows(conn) == (0, 0)


@pytest.mark.parametrize("autocommit", [True, False])
def test_cli_build_writes_in_both_modes(fresh_db, conn, monkeypatch, autocommit):
    acme_world(conn)
    _, url = fresh_db
    cli_conn = psycopg.connect(url, autocommit=autocommit)

    class Borrowed(_Borrowed):
        def __exit__(self, *exc):
            if not autocommit:
                self.conn.commit()
            return False

    monkeypatch.setattr(graph_cli.db, "connect", lambda: Borrowed(cli_conn))
    try:
        result = runner.invoke(graph_cli.app, ["build", "--no-model", "--since-days", "5000"])
        assert result.exit_code == 0, result.output
    finally:
        cli_conn.close()
    assert graph_rows(conn)[0] == 2


def test_cli_prints_progress_to_stderr(conn, monkeypatch):
    acme_world(conn)
    monkeypatch.setattr(graph_cli.db, "connect", lambda: _Borrowed(conn))
    monkeypatch.setattr("relay.graph.link.PROGRESS_EVERY", 1)
    result = runner.invoke(
        graph_cli.app, ["build", "--dry-run", "--no-model", "--since-days", "5000"]
    )
    assert result.exit_code == 0, result.output
    assert "pass 1: 2/2 threads" in result.stderr
    assert "pass 2: 2/2 threads" in result.stderr
    assert "threads linked=4" in result.stdout and "pass 1" not in result.stdout


# --- query counting -----------------------------------------------------------------------------


class _Counting(psycopg.Cursor):
    log: list[str] = []

    def execute(self, query, *a, **kw):
        _Counting.log.append(query if isinstance(query, str) else str(query))
        return super().execute(query, *a, **kw)


def world_of(conn, n: int):
    """n threads: a mix of ones the user wrote in (some with a rejection) and mail-only
    threads from the same companies (pass two), across several companies and two mailboxes."""
    me = repo.upsert_account(conn, Account(email="me@example.test"))
    me2 = repo.upsert_account(conn, Account(email="me2@example.test"))
    for i in range(n):
        account = me if i % 2 else me2
        company = f"co{i % 7}.com"
        sender = f"hr{i}@{company}"
        t = add_thread(conn, account, f"scale-{i}", f"Role {i % 3} at Co{i % 7}")
        add_message(conn, account, t, f"sc-{i}-a", "inbound", day(i % 10),
                    "Thanks for your application, next steps for the interview.",
                    from_email=sender, to_emails=[account.email])  # fmt: skip
        if i % 3 != 2:  # the user wrote back in two of three threads
            add_message(conn, account, t, f"sc-{i}-b", "outbound", day(i % 10 + 1), "Thanks!",
                        to_emails=[sender])  # fmt: skip
        if i % 5 == 0:
            add_message(conn, account, t, f"sc-{i}-c", "inbound", day(i % 10 + 2),
                        "Unfortunately we are not moving forward.",
                        from_email=sender, to_emails=[account.email])  # fmt: skip
    return me


def count_queries(conn, n: int) -> tuple[int, int]:
    world_of(conn, n)
    _Counting.log = []
    conn.cursor_factory = _Counting
    try:
        report = build(conn, since_days=5000, now=day(30))
    finally:
        conn.cursor_factory = psycopg.Cursor
    reads = [q for q in _Counting.log if not re.match(r"\s*insert into graph_", q)]
    assert report.threads_linked >= n * 0.8  # the rest are mail from unknown organizations
    return len(reads), len(_Counting.log) - len(reads)


def test_query_count_does_not_grow_with_the_number_of_threads(fresh_db, conn):
    small, _ = count_queries(conn, 10)
    _, url = fresh_db
    with psycopg.connect(url, autocommit=True) as big_conn:
        # a clean database for the second world: the first one would add its 10 threads
        big_conn.execute("delete from messages")  # reference tables are mutable
        big_conn.execute("delete from threads")
        big = count_queries(big_conn, 40)[0]
    assert small <= 25 and big <= 25
    assert big <= small + 2, (small, big)


def test_inserts_are_batched_not_per_row(conn):
    _, inserts = count_queries(conn, 40)
    rows = conn.execute("select count(*) from graph_edges").fetchone()[0]
    assert rows > 50 and inserts <= 4  # one node insert and one edge insert per pass
