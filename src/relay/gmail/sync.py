"""Sync Gmail threads for one account into the database.

Each thread is written inside its own transaction (thread row, then its
messages), so an interrupted sync leaves whole threads, never half of one.
Re-running is idempotent: `repo.upsert_thread` / `repo.upsert_message` conflict
on (account_id, provider_*_id).

Incremental windows come from `accounts.sync_watermark`: the start time of the
last sync that finished with zero errors and covered its whole window. A crash
or a failed thread leaves the watermark alone, so the next run re-covers the
same range and retries. The watermark is never derived from message dates,
which are sender-controlled.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

import psycopg
from google.auth.exceptions import RefreshError

from relay import repo
from relay.db import close_quietly
from relay.gmail.client import GmailClient
from relay.gmail.parse import parse_thread
from relay.models import Account, Message, Thread

DEFAULT_SINCE_DAYS = 180
# Slack added to the incremental window so mail that arrived late or was
# re-labelled around the last sync boundary is still picked up.
INCREMENTAL_SLACK_DAYS = 2


class ThreadSource(Protocol):
    """What sync needs from a client; `GmailClient` and test fakes both fit."""

    def list_thread_ids(self, query: str, max_pages: int | None = None): ...

    def get_thread(self, thread_id: str) -> dict: ...


@dataclass
class SyncReport:
    email: str
    query: str = ""
    threads_seen: int = 0
    threads_synced: int = 0
    messages_inserted: int = 0
    messages_updated: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)  # (thread id, message)
    watermark_advanced: bool = False


def get_watermark(conn: psycopg.Connection, account_id) -> datetime | None:
    row = conn.execute(
        "select sync_watermark from accounts where id = %s", (account_id,)
    ).fetchone()
    return row[0] if row else None


def record_sync_success(
    conn: psycopg.Connection, account_id, started_at: datetime, *, full: bool
) -> None:
    """Advance the watermark (and, for a full sync, `last_full_sync_at`) to `started_at`.

    `accounts` is a reference table, so a plain UPDATE is allowed here.
    """
    conn.execute(
        """
        update accounts
        set sync_watermark = %(at)s,
            last_full_sync_at = case when %(full)s then %(at)s else last_full_sync_at end
        where id = %(id)s
        """,
        {"at": started_at, "full": full, "id": account_id},
    )


def resolve_since_days(
    watermark: datetime | None,
    since_days: int | None,
    full: bool,
    now: datetime,
) -> int:
    """How many days back to search.

    An explicit `since_days` always wins. Otherwise `full` or an account with no
    watermark gets the 180 day default, and an account with a watermark gets the
    days since it plus a small slack.
    """
    if since_days is not None:
        return since_days
    if full or watermark is None:
        return DEFAULT_SINCE_DAYS
    return max(0, (now - watermark).days) + INCREMENTAL_SLACK_DAYS


def build_query(since_days: int, query: str = "") -> str:
    return f"newer_than:{since_days}d {query}".strip()


def sync_account(
    conn: psycopg.Connection,
    email: str,
    *,
    since_days: int | None = None,
    full: bool = False,
    query: str = "",
    client: ThreadSource | None = None,
    max_pages: int | None = None,
    now: datetime | None = None,
    reconnect: Callable[[], psycopg.Connection] | None = None,
) -> SyncReport:
    """Sync one account. Returns counts; per-thread failures go in `report.errors`.

    `since_days=None` means automatic: incremental from the account's watermark
    (unless `full`), and a full 180 days when there is no watermark yet.

    The watermark moves to this sync's start time only when the run had no
    errors and covered the whole automatic window: no extra `query` filter, no
    `max_pages` cap, and no explicit `since_days` shorter than the window.
    Otherwise it is left alone so the next run covers the same range.

    A `RefreshError` (revoked or expired credentials) aborts the sync and
    propagates; it would otherwise fail every remaining thread identically.

    `reconnect` makes the sync survive a dropped database connection (Gmail quota
    backoff can leave it idle for minutes). When a thread write or the final watermark
    write raises `psycopg.OperationalError`, a new connection is opened with
    `reconnect()` and that write is retried once; later threads use the new connection.
    Connections opened here are closed before returning; the caller's `conn` is not.
    """
    email = email.strip().lower()
    started_at = now or datetime.now(UTC)
    opened: list[psycopg.Connection] = []

    def renew() -> psycopg.Connection:
        assert reconnect is not None
        if opened:
            close_quietly(opened.pop())
        fresh = reconnect()
        opened.append(fresh)
        return fresh

    try:
        return _sync(conn, email, started_at, since_days, full, query, client, max_pages,
                     renew if reconnect is not None else None)  # fmt: skip
    finally:
        for extra in opened:
            close_quietly(extra)


def _sync(
    conn: psycopg.Connection,
    email: str,
    started_at: datetime,
    since_days: int | None,
    full: bool,
    query: str,
    client: ThreadSource | None,
    max_pages: int | None,
    renew: Callable[[], psycopg.Connection] | None,
) -> SyncReport:
    account = repo.upsert_account(conn, Account(email=email))
    assert account.id is not None

    watermark = get_watermark(conn, account.id)
    required_days = resolve_since_days(watermark, None, full, started_at)
    days = since_days if since_days is not None else required_days
    report = SyncReport(email=email, query=build_query(days, query))
    source = client if client is not None else GmailClient.for_account(email)

    for thread_id in source.list_thread_ids(report.query, max_pages):
        report.threads_seen += 1
        try:
            payload = source.get_thread(thread_id)
            try:
                inserted, updated = _store_thread(conn, account, payload)
            except psycopg.OperationalError:
                if renew is None:
                    raise
                conn = renew()  # dropped connection: one retry on a fresh one
                inserted, updated = _store_thread(conn, account, payload)
        except RefreshError:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad thread must not stop the sync
            report.errors.append((thread_id, f"{type(exc).__name__}: {exc}"))
            continue
        report.threads_synced += 1
        report.messages_inserted += inserted
        report.messages_updated += updated

    covered_everything = not query.strip() and max_pages is None and days >= required_days
    if not report.errors and covered_everything:
        full_sync = full or watermark is None
        try:
            record_sync_success(conn, account.id, started_at, full=full_sync)
        except psycopg.OperationalError:
            if renew is None:
                raise
            record_sync_success(renew(), account.id, started_at, full=full_sync)
        report.watermark_advanced = True
    return report


def _store_thread(conn: psycopg.Connection, account: Account, payload: dict) -> tuple[int, int]:
    thread_data, messages = parse_thread(payload, account.email)
    if not messages:  # e.g. a thread that only holds drafts: nothing to store
        return 0, 0
    with conn.transaction():
        thread = repo.upsert_thread(
            conn,
            Thread(
                account_id=account.id,
                provider_thread_id=thread_data.provider_thread_id,
                subject=thread_data.subject,
                last_message_at=thread_data.last_message_at,
            ),
        )
        existing = {
            r[0]
            for r in conn.execute(
                "select provider_message_id from messages where thread_id = %s", (thread.id,)
            ).fetchall()
        }
        inserted = updated = 0
        for m in messages:
            repo.upsert_message(
                conn,
                Message(
                    thread_id=thread.id,
                    account_id=account.id,
                    provider_message_id=m.provider_message_id,
                    direction=m.direction,
                    from_email=m.from_email,
                    to_emails=m.to_emails,
                    cc_emails=m.cc_emails,
                    sent_at=m.sent_at,
                    snippet=m.snippet,
                    body_text=m.body_text,
                    labels=m.labels,
                    raw=m.raw,
                ),
            )
            if m.provider_message_id in existing:
                updated += 1
            else:
                inserted += 1
    return inserted, updated
