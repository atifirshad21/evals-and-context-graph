"""Sync Gmail threads for one account into the database.

Each thread is written inside its own transaction (thread row, then its
messages), so an interrupted sync leaves whole threads, never half of one.
Re-running is idempotent: `repo.upsert_thread` / `repo.upsert_message` conflict
on (account_id, provider_*_id).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

import psycopg

from relay import repo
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


def newest_sent_at(conn: psycopg.Connection, account_id) -> datetime | None:
    row = conn.execute(
        "select max(sent_at) from messages where account_id = %s", (account_id,)
    ).fetchone()
    return row[0] if row else None


def resolve_since_days(
    newest: datetime | None,
    since_days: int | None,
    full: bool,
    now: datetime,
) -> int:
    """How many days back to search.

    An explicit `since_days` always wins. Otherwise `full` or an empty account
    gets the 180 day default, and an account with mail gets the days since its
    newest message plus a small slack.
    """
    if since_days is not None:
        return since_days
    if full or newest is None:
        return DEFAULT_SINCE_DAYS
    return max(0, (now - newest).days) + INCREMENTAL_SLACK_DAYS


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
) -> SyncReport:
    """Sync one account. Returns counts; per-thread failures go in `report.errors`.

    `since_days=None` means automatic: incremental when the account already has
    messages (unless `full`), otherwise 180 days.
    """
    email = email.strip().lower()
    account = repo.upsert_account(conn, Account(email=email))
    assert account.id is not None

    days = resolve_since_days(
        newest_sent_at(conn, account.id), since_days, full, now or datetime.now(UTC)
    )
    report = SyncReport(email=email, query=build_query(days, query))
    source = client if client is not None else GmailClient.for_account(email)

    for thread_id in source.list_thread_ids(report.query, max_pages):
        report.threads_seen += 1
        try:
            payload = source.get_thread(thread_id)
            inserted, updated = _store_thread(conn, account, payload)
        except Exception as exc:  # noqa: BLE001 - one bad thread must not stop the sync
            report.errors.append((thread_id, f"{type(exc).__name__}: {exc}"))
            continue
        report.threads_synced += 1
        report.messages_inserted += inserted
        report.messages_updated += updated
    return report


def _store_thread(conn: psycopg.Connection, account: Account, payload: dict) -> tuple[int, int]:
    thread_data, messages = parse_thread(payload, account.email)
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
