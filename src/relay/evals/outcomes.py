"""Outcome linking: what happened after the user sent something.

A human accepting a draft is only a proxy. The real reward is whether the other
party answered. For every decision whose label means "the user sent something"
(`accept`, `edit`) this module looks at the thread after the send and records:

- `replied`:        an inbound message from someone other than the user arrived.
- `meeting_booked`: a calendar invite email arrived, or a synced meeting with the
                    counterpart took place after the send.
- `no_reply_7d` / `no_reply_14d`: nothing inbound within the window, and the window
                    has fully elapsed (never emitted early).

Outcomes are append-only facts, so one decision can accumulate several kinds
(no_reply_7d, then replied on day 10). A (draft, kind) pair is written at most once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from relay import repo
from relay.models import Outcome
from relay.triage.context import (
    account_id_for,
    normalize_email,
    not_draft_sql,
    not_reaction_sql,
)

SENT_LABELS = ("accept", "edit")
NO_REPLY_WINDOWS: tuple[tuple[str, int], ...] = (("no_reply_7d", 7), ("no_reply_14d", 14))
INVITE_SUBJECT_PREFIXES = ("invitation:", "accepted:", "updated invitation:")
ALL_KINDS = ("replied", "meeting_booked", "no_reply_7d", "no_reply_14d")


@dataclass
class OutcomeReport:
    considered: int = 0  # accept/edit decisions looked at
    inserted: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ALL_KINDS, 0))
    pending: int = 0  # (decision, no-reply window) pairs whose window has not elapsed yet
    skipped_existing: int = 0  # (draft, kind) pairs already in the log
    no_anchor: int = 0  # backfill decisions where the real reply could not be found
    dry_run: bool = False

    @property
    def total_inserted(self) -> int:
        return sum(self.inserted.values())

    def as_text(self) -> str:
        verb = "would insert" if self.dry_run else "inserted"
        kinds = ", ".join(f"{k}={self.inserted[k]}" for k in ALL_KINDS)
        lines = [
            f"decisions considered: {self.considered}",
            f"outcomes {verb}: {self.total_inserted} ({kinds})",
            f"pending (window not elapsed): {self.pending}",
            f"already recorded: {self.skipped_existing}",
        ]
        if self.no_anchor:
            lines.append(f"skipped, no real reply found to anchor on: {self.no_anchor}")
        if self.dry_run:
            lines.append("dry run: nothing was written")
        return "\n".join(lines)


# --- helpers ----------------------------------------------------------------


def _header_value(raw: Any, name: str) -> str | None:
    """A header from a message's `raw` (Gmail-style list of {name, value}, or a dict)."""
    if not isinstance(raw, dict):
        return None
    headers = raw.get("headers")
    wanted = name.lower()
    if isinstance(headers, list):
        for h in headers:
            if isinstance(h, dict) and str(h.get("name", "")).lower() == wanted:
                return str(h.get("value", ""))
    elif isinstance(headers, dict):
        for k, v in headers.items():
            if str(k).lower() == wanted:
                return str(v)
    return None


def invite_via(raw: Any) -> str | None:
    """How a message looks like a calendar invite: 'subject', 'mime_type' or None."""
    subject = (_header_value(raw, "Subject") or "").strip().lower()
    if subject.startswith(INVITE_SUBJECT_PREFIXES):
        return "subject"
    mime_types = raw.get("mime_types") if isinstance(raw, dict) else None
    if isinstance(mime_types, list) and "text/calendar" in mime_types:
        return "mime_type"
    return None


def _days(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() / 86400


def _uuid_or_none(value: Any) -> UUID | None:
    try:
        return UUID(str(value))
    except (ValueError, TypeError):
        return None


def _user_addresses(conn: psycopg.Connection) -> set[str]:
    return {normalize_email(r[0]) for r in conn.execute("select email from accounts").fetchall()}


def _thread_messages(conn: psycopg.Connection, thread_id: UUID) -> list[dict[str, Any]]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select m.id, m.direction, m.from_email, m.to_emails, m.cc_emails, m.sent_at, m.raw
            from messages m
            where m.thread_id = %s
              and {not_draft_sql("m")}
              and {not_reaction_sql("m")}
            order by m.sent_at asc nulls last, m.id
            """,
            (thread_id,),
        )
        return list(cur.fetchall())


def _anchor_time(
    conn: psycopg.Connection,
    row: dict[str, Any],
    messages: list[dict[str, Any]],
    user_addrs: set[str],
) -> datetime | None:
    """The moment the user's send happened, which outcomes are measured from."""
    if row["source"] != "backfill":
        return row["decision_created_at"]

    by_id = {m["id"]: m for m in messages}
    trajectory = row["trajectory"]
    reply_id = (
        _uuid_or_none(trajectory.get("reply_message_id")) if isinstance(trajectory, dict) else None
    )
    if reply_id is not None:
        if reply_id in by_id and by_id[reply_id]["sent_at"] is not None:
            return by_id[reply_id]["sent_at"]
        found = conn.execute(
            "select sent_at from messages where id = %s and thread_id = %s",
            (reply_id, row["thread_id"]),
        ).fetchone()
        if found and found[0] is not None:
            return found[0]

    trigger = by_id.get(row["trigger_message_id"])
    after = trigger["sent_at"] if trigger else None
    outbound = [
        m["sent_at"]
        for m in messages
        if m["direction"] == "outbound"
        and m["sent_at"] is not None
        and normalize_email(m["from_email"]) in user_addrs | {""}
        and (after is None or m["sent_at"] > after)
    ]
    return max(outbound) if outbound else None


def _counterparts(messages: list[dict[str, Any]], user_addrs: set[str]) -> set[str]:
    out: set[str] = set()
    for m in messages:
        if m["direction"] == "inbound":
            out.add(normalize_email(m["from_email"]))
        else:
            for addr in (m["to_emails"] or []) + (m["cc_emails"] or []):
                out.add(normalize_email(addr))
    return {a for a in out if a and a not in user_addrs}


def _first_meeting(
    conn: psycopg.Connection, counterparts: set[str], anchor: datetime
) -> dict[str, Any] | None:
    if not counterparts:
        return None
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select mt.id, mt.title, mt.meeting_at
            from meetings mt
            where mt.meeting_at > %(anchor)s
              and exists (
                  select 1 from unnest(coalesce(mt.participant_emails, '{}')) as p(addr)
                  where lower(trim(p.addr)) = any(%(addrs)s)
              )
            order by mt.meeting_at asc
            limit 1
            """,
            {"anchor": anchor, "addrs": sorted(counterparts)},
        )
        return cur.fetchone()


# --- main entry point --------------------------------------------------------


def link_outcomes(
    conn: psycopg.Connection,
    account_email: str | None = None,
    *,
    now: datetime | None = None,
    dry_run: bool = False,
) -> OutcomeReport:
    """Write outcome rows for every accepted/edited draft whose result is knowable."""
    now = now or datetime.now(UTC)
    report = OutcomeReport(dry_run=dry_run)
    account_id = account_id_for(conn, account_email) if account_email else None
    user_addrs = _user_addresses(conn)

    seen: set[tuple[UUID, str]] = {
        (r[0], r[1])
        for r in conn.execute(
            "select draft_id, kind from outcomes where draft_id is not null"
        ).fetchall()
    }

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select d.id as decision_id, d.draft_id, d.label, d.source,
                   d.created_at as decision_created_at,
                   dr.thread_id, dr.trigger_message_id, dr.trajectory
            from decisions d
            join drafts dr on dr.id = d.draft_id
            join threads t on t.id = dr.thread_id
            where d.label = any(%(labels)s)
              and (%(account_id)s::uuid is null or t.account_id = %(account_id)s::uuid)
            order by d.created_at, d.id
            """,
            {"labels": list(SENT_LABELS), "account_id": account_id},
        )
        decisions = cur.fetchall()

    def emit(row: dict[str, Any], kind: str, observed_at: datetime, evidence: dict[str, Any]):
        key = (row["draft_id"], kind)
        if key in seen:
            report.skipped_existing += 1
            return
        seen.add(key)
        report.inserted[kind] += 1
        if not dry_run:
            repo.insert_outcome(
                conn,
                Outcome(
                    thread_id=row["thread_id"],
                    draft_id=row["draft_id"],
                    kind=kind,  # type: ignore[arg-type]
                    observed_at=observed_at,
                    evidence=evidence,
                ),
            )

    for row in decisions:
        report.considered += 1
        messages = _thread_messages(conn, row["thread_id"])
        anchor = _anchor_time(conn, row, messages, user_addrs)
        if anchor is None:
            report.no_anchor += 1
            continue

        inbound = [
            m
            for m in messages
            if m["direction"] == "inbound"
            and m["sent_at"] is not None
            and m["sent_at"] > anchor
            and normalize_email(m["from_email"]) not in user_addrs
        ]  # already ordered by sent_at

        if inbound:
            first = inbound[0]
            emit(
                row,
                "replied",
                first["sent_at"],
                {"message_id": str(first["id"]), "days": _days(first["sent_at"], anchor)},
            )

        invites = [(m, via) for m in inbound if (via := invite_via(m["raw"])) is not None]
        meeting = _first_meeting(conn, _counterparts(messages, user_addrs), anchor)
        candidates: list[tuple[datetime, dict[str, Any]]] = []
        if invites:
            m, via = invites[0]
            candidates.append(
                (
                    m["sent_at"],
                    {
                        "source": "invite_email",
                        "via": via,
                        "message_id": str(m["id"]),
                        "days": _days(m["sent_at"], anchor),
                    },
                )
            )
        if meeting is not None:
            candidates.append(
                (
                    meeting["meeting_at"],
                    {
                        "source": "meeting",
                        "meeting_id": str(meeting["id"]),
                        "title": meeting["title"],
                        "days": _days(meeting["meeting_at"], anchor),
                    },
                )
            )
        if candidates:
            observed_at, evidence = min(candidates, key=lambda c: c[0])
            emit(row, "meeting_booked", observed_at, evidence)

        for kind, window_days in NO_REPLY_WINDOWS:
            window_end = anchor + timedelta(days=window_days)
            if any(m["sent_at"] <= window_end for m in inbound):
                continue  # they answered inside the window
            if (row["draft_id"], kind) in seen:
                report.skipped_existing += 1
            elif now <= window_end:
                report.pending += 1
            else:
                emit(
                    row,
                    kind,
                    window_end,
                    {"window_days": window_days, "anchor": anchor.isoformat()},
                )

    return report
