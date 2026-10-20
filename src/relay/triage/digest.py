"""Making wrong skips visible.

A message triaged `ignore` or `notify` produces no feedback when it was wrong.
`skipped_digest` is a ranked digest of recent skips plus the caught misses, and
`detect_misses` logs a `TriageMiss` when the user replied by hand anyway.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import psycopg
import psycopg.errors

from relay import repo
from relay.models import TriageMiss
from relay.triage.context import account_id_for, normalize_email, not_draft_sql, not_reaction_sql
from relay.triage.rules import RULE_AUTOMATED_SENDER, RULE_UPDATES_UNKNOWN

MISS_WINDOW_DAYS = 14

# Latest triage decision per message (the log is append-only, so a message can
# carry several; the newest one is the current verdict).
_LATEST_DECISION = """
    select distinct on (td.message_id)
        td.message_id, td.label, td.reason, td.model, td.trajectory, td.created_at
    from triage_decisions td
    where td.account_id = %(account)s
    order by td.message_id, td.created_at desc, td.id desc
"""


# Senders that mostly send automated receipts / notifications. Matched against the
# sender's domain: a dotted entry matches itself and its subdomains, an undotted one
# (workday, myworkday...) matches any domain containing it. Order matters: the first
# match names the group, so "myworkday" must precede "workday".
AUTOMATED_DOMAINS: tuple[str, ...] = (
    "linkedin.com",
    "greenhouse-mail.io",
    "ashbyhq.com",
    "hibob.com",
    "lever.co",
    "myworkday",
    "workday",
    "smartrecruiters",
    "gem.com",
    "calendar.google.com",
    "luma-mail.com",
)
_RECEIPT_SUBJECT = re.compile(
    r"your application|thank you for applying|application was (sent|viewed|received)"
    r"|we received your application",
    re.IGNORECASE,
)
_GROUP_BREAKDOWN_LIMIT = 6
_NOTICE_SENDER_LIMIT = 8
# Rule notifies that collapse into the per-sender "automated notices" line when the
# action gate was empty. Calendar and model/known-sender decisions are always listed.
_NOTICE_RULES = frozenset({RULE_AUTOMATED_SENDER, RULE_UPDATES_UNKNOWN})


@dataclass(frozen=True)
class _Entry:
    label: str
    reason: str | None
    sent_at: datetime | None
    sender: str | None
    subject: str | None
    model_decided: bool
    known: bool
    rule: str | None = None  # the deciding rule id, None when the model decided
    gated: bool = False  # the action gate matched (an action phrase was seen)


def automated_group_key(sender: str | None, subject: str | None) -> str | None:
    """Breakdown key for an entry that belongs to the collapsed receipts group, else None.

    The key is the matching `AUTOMATED_DOMAINS` entry when the sender's domain is one
    of them, else the sender's own domain (the subject looked like a receipt).
    """
    domain = normalize_email(sender).rpartition("@")[2]
    for entry in AUTOMATED_DOMAINS:
        if "." in entry:
            if domain == entry or domain.endswith("." + entry):
                return entry
        elif entry in domain:
            return entry
    if subject and _RECEIPT_SUBJECT.search(subject):
        return domain or "unknown sender"
    return None


def _format_entry(e: _Entry) -> list[str]:
    when = e.sent_at.strftime("%Y-%m-%d %H:%M") if e.sent_at else "unknown date"
    by = "model" if e.model_decided else "rule"
    known = ", known sender" if e.known else ""
    return [
        f"[{e.label}] {when}  {e.sender or 'unknown sender'}",
        f"    {e.subject or '(no subject)'}",
        f"    why ({by}{known}): {e.reason or '(no reason recorded)'}",
    ]


def _group_line(keys: list[str]) -> str:
    counts = Counter(keys).most_common()
    shown = ", ".join(f"{key} \u00d7{n}" for key, n in counts[:_GROUP_BREAKDOWN_LIMIT])
    more = " \u2026" if len(counts) > _GROUP_BREAKDOWN_LIMIT else ""
    return f"{len(keys)} application receipts ({shown}{more})"


def _notices_line(senders: list[str]) -> str:
    counts = sorted(Counter(senders).items(), key=lambda kv: (-kv[1], kv[0]))
    shown = ", ".join(f"{addr} \u00d7{n}" for addr, n in counts[:_NOTICE_SENDER_LIMIT])
    more = " \u2026" if len(counts) > _NOTICE_SENDER_LIMIT else ""
    return f"automated notices: {shown}{more}"


def skipped_digest(
    conn: psycopg.Connection,
    account_email: str,
    days: int = 1,
    now: datetime | None = None,
    *,
    show_ignored: bool = False,
) -> str:
    """Plain-text, ranked digest of messages triaged ignore/notify sent in the last `days` days.

    The window is on the message's `sent_at`, not when it was triaged, so a backfill
    does not flood a short window. Only the latest decision per message counts.

    Shows `notify` entries only (`show_ignored=True` adds `ignore`). The header counts
    every skip by label either way. Entries rank model-decided before rule-decided,
    then known senders first, then newest first. Rule-decided receipts from automated
    senders collapse into one summary line, and other ungated notifies from automated or
    unknown "updates" senders collapse into one line per sender address. A final section
    lists misses caught in the window, so the digest doubles as the error report.
    """
    account_id = account_id_for(conn, account_email)
    since = (now or datetime.now(UTC)) - timedelta(days=days)
    rows = conn.execute(
        f"""
        select d.label, d.reason, d.model, d.trajectory, m.sent_at, m.from_email, t.subject
        from ({_LATEST_DECISION}) d
        join messages m on m.id = d.message_id
        join threads t on t.id = m.thread_id
        where d.label in ('ignore', 'notify') and m.sent_at >= %(since)s
        """,
        {"account": account_id, "since": since},
    ).fetchall()

    counts = Counter(r[0] for r in rows)
    header = f"Skipped by triage in the last {days} day(s): {len(rows)} message(s)"
    if rows:
        header += f" ({counts['notify']} notify, {counts['ignore']} ignore)"
    lines = [header]

    entries: list[_Entry] = []
    for label, reason, model, trajectory, sent_at, sender, subject in rows:
        if label == "ignore" and not show_ignored:
            continue
        ctx = trajectory.get("ctx") if isinstance(trajectory, dict) else None
        gate = trajectory.get("gate") if isinstance(trajectory, dict) else None
        decided_by_rule = (model or "").startswith("rule:")
        entries.append(
            _Entry(
                label=label,
                reason=reason,
                sent_at=sent_at,
                sender=sender,
                subject=subject,
                model_decided=not decided_by_rule,
                known=bool(isinstance(ctx, dict) and ctx.get("sender_known")),
                rule=model if decided_by_rule else None,
                gated=bool(gate),
            )
        )
    entries.sort(
        key=lambda e: (
            not e.model_decided,
            not e.known,
            -(e.sent_at.timestamp() if e.sent_at else float("-inf")),
        )
    )

    if not rows:
        lines.append("(nothing skipped)")
    elif not entries:
        lines.append(f"({counts['ignore']} ignored message(s) hidden; use --show-ignored)")
    else:
        lines.append("")
        group_keys: list[str] = []
        notice_senders: list[str] = []
        for e in entries:
            # Model-decided entries are rare and informative: always listed in full.
            key = None if e.model_decided else automated_group_key(e.sender, e.subject)
            if key is not None:
                group_keys.append(key)
                continue
            if e.label == "notify" and e.rule in _NOTICE_RULES and not e.gated:
                notice_senders.append(normalize_email(e.sender) or "unknown sender")
                continue
            lines.extend(_format_entry(e))
        if notice_senders:
            lines.append(_notices_line(notice_senders))
        if group_keys:
            lines.append(_group_line(group_keys))

    lines.extend(_misses_section(conn, account_id, since))
    return "\n".join(lines)


def _misses_section(conn: psycopg.Connection, account_id, since: datetime) -> list[str]:
    rows = conn.execute(
        f"""
        select x.created_at, x.detected_via, m.sent_at, m.from_email, t.subject,
               d.label, d.model, d.reason
        from triage_misses x
        join messages m on m.id = x.message_id
        join threads t on t.id = m.thread_id
        left join ({_LATEST_DECISION}) d on d.message_id = x.message_id
        where m.account_id = %(account)s and m.sent_at >= %(since)s
        order by m.sent_at desc nulls last, x.id
        """,
        {"account": account_id, "since": since},
    ).fetchall()
    lines = ["", f"Caught misses: {len(rows)}"]
    if not rows:
        lines.append("(none)")
    for _caught, via, sent_at, sender, subject, label, model, reason in rows:
        when = sent_at.strftime("%Y-%m-%d %H:%M") if sent_at else "unknown date"
        lines.append(f"[miss: {via}] {when}  {sender or 'unknown sender'}")
        lines.append(f"    {subject or '(no subject)'}")
        lines.append(
            f"    wrongly labelled {label or 'unknown'} by {model or 'unknown'}: "
            f"{reason or '(no reason recorded)'}"
        )
    return lines


def detect_misses(conn: psycopg.Connection, account_email: str) -> int:
    """Log a `manual_reply` miss for each skipped message the user then replied to by hand.

    A message M whose latest decision is ignore or notify is a miss only when M is
    the latest inbound message before some outbound message O in the same thread
    and O was sent within 14 days after M. So a later question that O answers
    takes the blame, not the earlier messages it buried. Drafts are not sent mail
    and reactions (an emoji, "reacted via Gmail") are not replies, so neither
    ever counts as O. Idempotent: a message that already has a miss row is
    left alone. Returns the number of new misses.
    """
    account_id = account_id_for(conn, account_email)
    rows = conn.execute(
        f"""
        select d.message_id
        from ({_LATEST_DECISION}) d
        join messages m on m.id = d.message_id
        where d.label in ('ignore', 'notify')
          and m.direction = 'inbound'
          and exists (
              select 1 from messages o
              where o.thread_id = m.thread_id
                and o.direction = 'outbound'
                and {not_draft_sql("o")}
                and {not_reaction_sql("o")}
                and o.sent_at > m.sent_at
                and o.sent_at <= m.sent_at + make_interval(days => %(window)s)
                and not exists (
                    select 1 from messages i
                    where i.thread_id = m.thread_id
                      and i.direction = 'inbound'
                      and i.sent_at > m.sent_at
                      and i.sent_at < o.sent_at
                )
          )
          and not exists (select 1 from triage_misses x where x.message_id = d.message_id)
        order by m.sent_at, d.message_id
        """,
        {"account": account_id, "window": MISS_WINDOW_DAYS},
    ).fetchall()
    logged = 0
    for (message_id,) in rows:
        try:
            # Savepoint: a concurrent run may log the same miss first (unique index
            # on triage_misses.message_id); that is "already exists", not an error.
            with conn.transaction():
                repo.insert_triage_miss(
                    conn, TriageMiss(message_id=message_id, detected_via="manual_reply")
                )
        except psycopg.errors.UniqueViolation:
            continue
        logged += 1
    return logged
