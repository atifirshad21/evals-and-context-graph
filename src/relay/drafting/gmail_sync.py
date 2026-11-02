"""Keep the Gmail drafts the agent saved in step with the decision log.

The agent saves a Gmail DRAFT in the thread as soon as it records a draft. Every Gmail
draft it creates, replaces or removes is logged in `gmail_drafts` (append-only), so the
current Gmail draft for a draft row is its latest entry unless that entry is 'deleted'.

This module holds that bookkeeping plus `reconcile`, behind `relay draft gmail-sync`:
cards that were waiting before this feature get their Gmail draft, and Gmail drafts whose
card was ignored or answered by hand are removed. Nothing here sends mail.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

log = logging.getLogger(__name__)

# Decision labels after which the agent holds nothing for the user to send.
CLOSED_LABELS = ("ignore", "respond")
# `gmail_drafts` actions after which no Gmail draft exists for the row.
NO_GMAIL_DRAFT = ("deleted", "held")


def current_gmail_draft(conn: psycopg.Connection, draft_id: UUID) -> tuple[str, str] | None:
    """(account_email, gmail_draft_id) of the live Gmail draft for a draft row, else None."""
    row = conn.execute(
        """
        select account_email, gmail_draft_id, action from gmail_drafts
        where draft_id = %s order by created_at desc, id desc limit 1
        """,
        (draft_id,),
    ).fetchone()
    if row is None or row[2] in NO_GMAIL_DRAFT or row[1] is None:
        return None
    return row[0], row[1]


def is_held(conn: psycopg.Connection, draft_id: UUID) -> bool:
    """True when the newest `gmail_drafts` entry for a draft row is 'held': ask-first kept
    it out of Gmail because it still has questions for the user."""
    row = conn.execute(
        "select action from gmail_drafts where draft_id = %s order by created_at desc, id desc "
        "limit 1",
        (draft_id,),
    ).fetchone()
    return row is not None and row[0] == "held"


def current_gmail_draft_id(conn: psycopg.Connection, draft_id: UUID) -> str | None:
    """The Gmail draft id currently held for a draft row (None if none, or deleted)."""
    found = current_gmail_draft(conn, draft_id)
    return found[1] if found else None


def log_gmail_draft(
    conn: psycopg.Connection,
    draft_id: UUID,
    account_email: str,
    gmail_draft_id: str | None,
    action: str,
) -> None:
    conn.execute(
        "insert into gmail_drafts (draft_id, account_email, gmail_draft_id, action) "
        "values (%s, %s, %s, %s)",
        (draft_id, account_email, gmail_draft_id, action),
    )


def latest_label(conn: psycopg.Connection, draft_id: UUID) -> str | None:
    """Label of the newest decision on a draft row (None if undecided)."""
    row = conn.execute(
        "select label from decisions where draft_id = %s order by created_at desc, id desc limit 1",
        (draft_id,),
    ).fetchone()
    return row[0] if row else None


def is_open(conn: psycopg.Connection, draft_id: UUID) -> bool:
    """True when nothing was kept for the user: undecided, or ignored / answered with respond.

    An accepted or edited draft is one the user approved to send from Gmail, so it is not open.
    """
    label = latest_label(conn, draft_id)
    return label is None or label in CLOSED_LABELS


def delete_tolerating_404(delete: Callable[..., Any], email: str, gmail_draft_id: str) -> None:
    """Call `delete(email=, draft_id=)`; a draft that is already gone (404) is not an error."""
    from relay.gmail.drafts import is_not_found

    try:
        delete(email=email, draft_id=gmail_draft_id)
    except Exception as exc:  # noqa: BLE001
        if not is_not_found(exc):
            raise


def remove_gmail_draft(
    conn: psycopg.Connection,
    draft_id: UUID,
    delete: Callable[..., Any] | None = None,
) -> str | None:
    """Delete the live Gmail draft of a draft row (a 404 counts as deleted) and log it.

    Returns the Gmail draft id removed, or None when the row holds no live Gmail draft.
    Errors other than 404 propagate and log nothing, so a later pass can try again.
    """
    found = current_gmail_draft(conn, draft_id)
    if found is None:
        return None
    email, gmail_id = found
    if delete is None:
        from relay.gmail.drafts import delete_draft_if_exists as delete
    delete_tolerating_404(delete, email, gmail_id)
    log_gmail_draft(conn, draft_id, email, gmail_id, "deleted")
    return gmail_id


# --- reconcile ------------------------------------------------------------------------


@dataclass
class SyncReport:
    dry_run: bool = False
    created: list[str] = field(default_factory=list)  # subjects
    deleted: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def as_text(self) -> str:
        verb = ("would create", "would delete") if self.dry_run else ("created", "deleted")
        lines = [f"gmail drafts {verb[0]}: {len(self.created)}; {verb[1]}: {len(self.deleted)}"]
        lines += [f"  + {s}" for s in self.created]
        lines += [f"  - {s}" for s in self.deleted]
        lines += [f"  ! {e}" for e in self.errors]
        return "\n".join(lines)


def _subject(conn: psycopg.Connection, draft_id: UUID) -> str:
    row = conn.execute(
        "select t.subject from drafts d join threads t on t.id = d.thread_id where d.id = %s",
        (draft_id,),
    ).fetchone()
    return (row[0] if row else None) or "(no subject)"


def reconcile(
    conn: psycopg.Connection,
    state: dict[str, dict[str, Any]],
    *,
    dry_run: bool = False,
    create_gmail_draft: Callable[..., str] | None = None,
    delete_gmail_draft: Callable[..., Any] | None = None,
) -> SyncReport:
    """Bring Gmail drafts in line with the log. `state` is the watch state (thread -> entry).

    (a) Every undecided draft whose card is still waiting (an unresolved watch entry) and
    that holds no Gmail draft gets one. (b) Every draft whose latest decision is ignore or
    respond, or whose watch entry is resolved, loses the Gmail draft it still holds; a
    draft the user approved (accept / edit) keeps it unless the user answered by hand.
    With `dry_run` nothing is written and Gmail is not touched.
    """
    from relay.drafting import context as ctx
    from relay.watch import CARD_GONE, _find_draft, _find_reply

    report = SyncReport(dry_run=dry_run)
    create = create_gmail_draft
    if create is None:
        from relay.gmail.drafts import create_reply_draft as create

    resolved_drafts: dict[UUID, str] = {}  # draft id -> the entry's resolved label
    for key, entry in state.items():
        if not entry.get("langgraph_thread_id"):
            continue
        try:
            draft = _find_draft(conn, key, entry.get("kind"), entry.get("message_id"))
            if draft is None:
                continue
            if entry.get("resolved_label"):
                resolved_drafts[draft["id"]] = entry["resolved_label"]
                continue
            if entry.get("card_closed") or latest_label(conn, draft["id"]) is not None:
                continue
            if current_gmail_draft_id(conn, draft["id"]) is not None:
                continue
            if is_held(conn, draft["id"]):
                continue  # ask-first: the questions come first, the Gmail draft after
            if _find_reply(conn, key, draft["created_at"]) is not None:
                continue  # the user already answered; the next watch cycle resolves the card
            bundle = ctx.gather(conn, UUID(key), precedents=False)
            if not bundle.messages:
                continue
            kind = entry.get("kind") or "reply"
            subject = _subject(conn, draft["id"])
            if dry_run:
                report.created.append(subject)
                continue
            trigger = bundle.trigger_message(kind)
            gmail_id = create(
                email=bundle.account_email,
                provider_thread_id=bundle.provider_thread_id,
                to=bundle.reply_to(kind),
                subject=bundle.reply_subject(),
                body=draft["body"],
                in_reply_to_provider_message_id=trigger.provider_message_id if trigger else None,
            )
            log_gmail_draft(conn, draft["id"], bundle.account_email, gmail_id, "created")
            report.created.append(subject)
        except Exception as exc:  # noqa: BLE001 - one bad thread must not stop the rest
            report.errors.append(f"create for {key}: {type(exc).__name__}: {exc}")

    live = conn.execute(
        """
        select draft_id from (
            select distinct on (draft_id) draft_id, action from gmail_drafts
            order by draft_id, created_at desc, id desc
        ) latest
        where action not in ('deleted', 'held')
        """
    ).fetchall()
    for (draft_id,) in live:
        try:
            label = latest_label(conn, draft_id)
            by_hand = resolved_drafts.get(draft_id)
            if by_hand == CARD_GONE:
                stale = is_open(conn, draft_id)
            else:
                stale = label in CLOSED_LABELS or by_hand is not None
            if not stale:
                continue
            if dry_run:
                report.deleted.append(_subject(conn, draft_id))
                continue
            if remove_gmail_draft(conn, draft_id, delete_gmail_draft) is not None:
                report.deleted.append(_subject(conn, draft_id))
        except Exception as exc:  # noqa: BLE001
            report.errors.append(f"delete for draft {draft_id}: {type(exc).__name__}: {exc}")
    return report


def run(dry_run: bool = False, state_file: Path | None = None) -> SyncReport:
    """Open the database and the watch state file and reconcile (what the CLI calls)."""
    from relay import db
    from relay.watch import load_state, state_path

    state = load_state(state_file or state_path(), datetime.now(UTC))
    with db.connect() as conn:
        return reconcile(conn, state, dry_run=dry_run)
