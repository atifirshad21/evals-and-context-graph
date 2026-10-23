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

Once an account has a stored `accounts.history_id`, automatic syncs skip the
search entirely and ask Gmail's history API what changed since that id: only the
threads with new or re-labelled messages are fetched, so a quiet mailbox costs one
API call per run. The id is stored only after a clean run, so a failed thread is
retried. A history id Gmail has expired (404) falls back to the window search and
re-seeds the id.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

import psycopg
from google.auth.exceptions import RefreshError
from googleapiclient.errors import HttpError

from relay import repo
from relay.db import close_quietly
from relay.gmail.client import GmailClient
from relay.gmail.parse import parse_thread
from relay.models import Account, Message, Thread

DEFAULT_SINCE_DAYS = 180
# Slack added to the incremental window so mail that arrived late or was
# re-labelled around the last sync boundary is still picked up.
INCREMENTAL_SLACK_DAYS = 2
THREAD_LIST_PAGE_SIZE = 100  # GmailClient.list_thread_ids asks for 100 per page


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
    api_calls: int = 0  # Gmail API requests this sync made (a list page counts as one)
    notes: list[str] = field(default_factory=list)  # e.g. "history id expired; ..."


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


def get_history_id(conn: psycopg.Connection, account_id) -> str | None:
    row = conn.execute("select history_id from accounts where id = %s", (account_id,)).fetchone()
    return row[0] if row else None


def set_history_id(conn: psycopg.Connection, account_id, history_id: str | None) -> None:
    """Store (or, with None, clear) the account's Gmail history cursor."""
    conn.execute("update accounts set history_id = %s where id = %s", (history_id, account_id))


def _is_not_found(exc: Exception) -> bool:
    return isinstance(exc, HttpError) and exc.resp.status == 404


def _retry_write(
    conn: psycopg.Connection,
    renew: Callable[[], psycopg.Connection] | None,
    write: Callable[[psycopg.Connection], None],
) -> psycopg.Connection:
    """Run `write(conn)`; on a dropped connection retry once on `renew()`. Returns the live conn."""
    try:
        write(conn)
    except psycopg.OperationalError:
        if renew is None:
            raise
        conn = renew()
        write(conn)
    return conn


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

    With no `since_days`, `full`, `query` or `max_pages`, this is
    `sync_account_incremental`: the Gmail history API when the account has a stored
    `history_id`, otherwise the window search followed by seeding the id. Any window
    run that covers the whole automatic window cleanly (including `full`) re-seeds
    the id; partial runs leave it alone.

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
    automatic = since_days is None and not full and not query.strip() and max_pages is None

    def work(renew: Callable[[], psycopg.Connection] | None) -> SyncReport:
        if automatic:
            return _sync_auto(conn, email, started_at, client, renew)
        return _sync(conn, email, started_at, since_days, full, query, client, max_pages, renew)

    return _with_reconnect(reconnect, work)


def sync_account_incremental(
    conn: psycopg.Connection,
    email: str,
    *,
    client: ThreadSource | None = None,
    reconnect: Callable[[], psycopg.Connection] | None = None,
    now: datetime | None = None,
) -> SyncReport:
    """Sync only what changed since the last sync, using Gmail's history API.

    With no stored `accounts.history_id` this runs the window-based sync and then
    stores the mailbox's current historyId. With one, it pages `users.history.list`,
    fetches each thread that gained a message or had its labels changed (once each),
    upserts them, and on a clean run stores the newest historyId. If Gmail answers
    404 (the id is too old) the id is cleared, the window sync runs and the id is
    re-seeded; `report.notes` says so. `report.api_calls` counts the requests made.

    `reconnect` behaves as in `sync_account`.
    """
    email = email.strip().lower()
    started_at = now or datetime.now(UTC)
    return _with_reconnect(
        reconnect, lambda renew: _sync_auto(conn, email, started_at, client, renew)
    )


def _with_reconnect(
    reconnect: Callable[[], psycopg.Connection] | None,
    work: Callable[[Callable[[], psycopg.Connection] | None], SyncReport],
) -> SyncReport:
    """Run `work(renew)`, closing every connection `renew` opened before returning."""
    opened: list[psycopg.Connection] = []

    def renew() -> psycopg.Connection:
        assert reconnect is not None
        if opened:
            close_quietly(opened.pop())
        fresh = reconnect()
        opened.append(fresh)
        return fresh

    try:
        return work(renew if reconnect is not None else None)
    finally:
        for extra in opened:
            close_quietly(extra)


def _sync_auto(
    conn: psycopg.Connection,
    email: str,
    started_at: datetime,
    client: ThreadSource | None,
    renew: Callable[[], psycopg.Connection] | None,
) -> SyncReport:
    """History sync when the account has a cursor, else the window sync (which seeds it)."""
    account = repo.upsert_account(conn, Account(email=email))
    assert account.id is not None
    history_id = get_history_id(conn, account.id)
    if history_id is None:
        return _sync(conn, email, started_at, None, False, "", client, None, renew)

    source = client if client is not None else GmailClient.for_account(email)
    try:
        return _sync_history(conn, account, history_id, started_at, source, renew)
    except _HistoryExpired as expired:
        # Gmail no longer has that history: forget it and rebuild from a window search.
        set_history_id(conn, account.id, None)
        report = _sync(conn, email, started_at, None, False, "", source, None, renew)
        report.api_calls += expired.api_calls
        report.notes.insert(
            0,
            f"history id {history_id} expired (404); ran the window sync and re-seeded the id",
        )
        return report


class _HistoryExpired(Exception):
    def __init__(self, api_calls: int) -> None:
        super().__init__("history id expired")
        self.api_calls = api_calls


def _seed_history_id(source: ThreadSource, report: SyncReport) -> str | None:
    """The mailbox's current historyId, or None for a client that cannot say."""
    get_profile = getattr(source, "get_profile", None)
    if get_profile is None:
        return None
    report.api_calls += 1
    history_id = get_profile().get("historyId")
    return str(history_id) if history_id else None


def _sync_history(
    conn: psycopg.Connection,
    account: Account,
    history_id: str,
    started_at: datetime,
    source,
    renew: Callable[[], psycopg.Connection] | None,
) -> SyncReport:
    assert account.id is not None
    report = SyncReport(email=account.email, query=f"history:{history_id}")

    thread_ids: dict[str, None] = {}  # distinct, in first-seen order
    newest = int(history_id)
    page_token: str | None = None
    while True:
        report.api_calls += 1
        try:
            resp = source.list_history(history_id, page_token)
        except HttpError as exc:
            if _is_not_found(exc):
                raise _HistoryExpired(report.api_calls) from exc
            raise
        if resp.get("historyId"):
            newest = max(newest, int(resp["historyId"]))
        for entry in resp.get("history", []):
            if entry.get("id"):
                newest = max(newest, int(entry["id"]))
            for key in ("messagesAdded", "labelsAdded", "labelsRemoved"):
                for item in entry.get(key, []):
                    message = item.get("message", {})
                    thread_id = message.get("threadId")
                    if not thread_id and message.get("id"):
                        report.api_calls += 1
                        thread_id = source.get_message(message["id"], "minimal").get("threadId")
                    if thread_id:
                        thread_ids[thread_id] = None
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    if newest == int(history_id) and not resp.get("historyId"):
        # nothing came back to say where the mailbox is now: ask the profile
        seeded = _seed_history_id(source, report)
        if seeded:
            newest = max(newest, int(seeded))

    for thread_id in thread_ids:
        report.threads_seen += 1
        try:
            report.api_calls += 1
            try:
                payload = source.get_thread(thread_id)
            except HttpError as exc:
                if not _is_not_found(exc):
                    raise
                report.notes.append(f"thread {thread_id} no longer exists; skipped")
                continue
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

    if not report.errors:
        has_watermark = get_watermark(conn, account.id) is not None

        def write(c: psycopg.Connection) -> None:
            set_history_id(c, account.id, str(newest))
            if has_watermark:
                # history covered everything since the last sync, so the window
                # fallback (if it is ever needed) can start from here
                record_sync_success(c, account.id, started_at, full=False)

        _retry_write(conn, renew, write)
        report.watermark_advanced = has_watermark
    return report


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

    covered_everything = not query.strip() and max_pages is None and days >= required_days
    # Read the mailbox's history position BEFORE listing: anything that changes
    # while we sync is then replayed by the next history run instead of being lost.
    # An existing cursor is only replaced by --full (or after it was cleared): a wide
    # explicit window does not cover label changes on threads older than the window.
    reseed = covered_everything and (full or get_history_id(conn, account.id) is None)
    seed = _seed_history_id(source, report) if reseed else None

    for thread_id in source.list_thread_ids(report.query, max_pages):
        report.threads_seen += 1
        try:
            report.api_calls += 1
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
    report.api_calls += max(1, math.ceil(report.threads_seen / THREAD_LIST_PAGE_SIZE))

    if not report.errors and covered_everything:
        full_sync = full or watermark is None

        def write(c: psycopg.Connection) -> None:
            record_sync_success(c, account.id, started_at, full=full_sync)
            if seed is not None:
                set_history_id(c, account.id, seed)

        _retry_write(conn, renew, write)
        report.watermark_advanced = True
    return report


# Gmail categories that are never stored for inbound mail: promotions, social and forum
# bulk mail is noise for triage (it is always ignored by rule) and was a fifth of the
# database. The user's own replies in such threads are still stored.
SKIP_LABELS = frozenset({"CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL", "CATEGORY_FORUMS"})
STORE_PROMOTIONS = False


def _store_thread(
    conn: psycopg.Connection,
    account: Account,
    payload: dict,
    *,
    store_promotions: bool | None = None,
) -> tuple[int, int]:
    thread_data, messages = parse_thread(payload, account.email)
    if not (STORE_PROMOTIONS if store_promotions is None else store_promotions):
        messages = [
            m
            for m in messages
            if m.direction == "outbound" or not (set(m.labels or ()) & SKIP_LABELS)
        ]
    if not messages:  # e.g. a thread that only holds drafts or promotions: nothing to store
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
