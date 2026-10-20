"""Database connection and plain-SQL migration runner."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import psycopg

from relay.settings import get_settings

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"
_MIGRATION_NAME = re.compile(r"^\d{4}_[a-z0-9_]+\.sql$")
# Arbitrary constant so concurrent `relay migrate` runs serialize.
_MIGRATION_LOCK_ID = 7_265_001

T = TypeVar("T")

# TCP keepalives so a long wait (e.g. Gmail quota backoff) does not look idle to the
# Supabase session pooler, which drops idle connections.
KEEPALIVES = {
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 3,
}

_BOOTSTRAP_SQL = """
create table if not exists schema_migrations (
    version    text primary key,
    applied_at timestamptz not null default now()
);
alter table schema_migrations enable row level security;
"""


def connect(database_url: str | None = None) -> psycopg.Connection:
    """Open a connection from settings (or an explicit URL).

    The connection is in autocommit mode: each statement commits on its own.
    Use `with conn.transaction():` when several statements must be atomic.
    """
    url = database_url or get_settings().database_url
    return psycopg.connect(url, autocommit=True, **KEEPALIVES)


def close_quietly(conn: psycopg.Connection) -> None:
    try:
        conn.close()
    except Exception:  # noqa: BLE001 - a dead connection may refuse to close cleanly
        pass


def with_fresh_conn(fn: Callable[[psycopg.Connection], T], database_url: str | None = None) -> T:
    """Run `fn(conn)` on a new autocommit connection, then close it.

    If the connection is lost or closed (`psycopg.OperationalError`, including a failure
    to connect), reconnect once and run `fn` one more time, so `fn` must be safe to
    repeat. Any other error, or a second OperationalError, propagates.
    """
    for attempt in (1, 2):
        conn = None
        try:
            conn = connect(database_url)
            return fn(conn)
        except psycopg.OperationalError:
            if attempt == 2:
                raise
        finally:
            if conn is not None:
                close_quietly(conn)
    raise AssertionError("unreachable")  # pragma: no cover


def migration_files(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    """Migration files in apply order. Files must be named NNNN_name.sql."""
    files = sorted(p for p in directory.glob("*.sql"))
    bad = [p.name for p in files if not _MIGRATION_NAME.match(p.name)]
    if bad:
        raise ValueError(f"Migration files must be named NNNN_name.sql, got: {bad}")
    return files


def applied_versions(conn: psycopg.Connection) -> list[str]:
    """Versions recorded in schema_migrations (empty if the table does not exist yet)."""
    exists = conn.execute("select to_regclass('public.schema_migrations') is not null").fetchone()
    if not exists or not exists[0]:
        return []
    rows = conn.execute("select version from schema_migrations order by version").fetchall()
    return [r[0] for r in rows]


def run_migrations_on(conn: psycopg.Connection, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply pending migrations from `directory`, one transaction each.

    Returns the versions applied by this call (empty when already up to date).
    """
    conn.execute(_BOOTSTRAP_SQL)
    applied: list[str] = []
    for path in migration_files(directory):
        version = path.stem
        with conn.transaction():
            conn.execute("select pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK_ID,))
            done = conn.execute(
                "select 1 from schema_migrations where version = %s", (version,)
            ).fetchone()
            if done:
                continue
            conn.execute(path.read_text())
            conn.execute("insert into schema_migrations (version) values (%s)", (version,))
        applied.append(version)
    return applied


def migrate() -> list[str]:
    """Apply pending migrations to the database named by DATABASE_URL."""
    with connect() as conn:
        return run_migrations_on(conn)
