"""Make room in the database by removing stored mail that no decision depends on.

Two kinds of removal, both only on inbound messages outside *kept threads* (threads with a
draft, an outcome, or a message in `triage_misses`), and never on the user's own outbound
mail (it is the style corpus and the backfill pairs):

- delete: the message has no `triage_decisions` row pointing at it;
- strip: a triage row references it (that table is append-only, so the row must stay):
  the body and the raw Gmail envelope are blanked, the headers, labels, snippet and
  sent time stay.

Passes: Gmail categories (promotions and social by default), per-account retention
(`accounts.retention_days`), and the `raw` envelope on old inbound mail (read only at
triage time and for outcome linking in kept threads). Threads left empty are deleted.

`prune` is dry-run unless told otherwise: it reports what it would remove and how many
bytes that is. It is never run automatically; the CLI command needs an explicit flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import psycopg

DEFAULT_CATEGORIES: tuple[str, ...] = ("CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL")
DEFAULT_STRIP_RAW_DAYS = 90

KEPT_THREADS_SQL = """
    select thread_id from drafts
    union select thread_id from outcomes
    union select m.thread_id from triage_misses x join messages m on m.id = x.message_id
"""
_HAS_TRIAGE_SQL = "exists (select 1 from triage_decisions t where t.message_id = m.id)"
_BYTES_SQL = (
    "coalesce(sum(coalesce(octet_length(m.raw::text), 0)"
    " + octet_length(coalesce(m.body_text, ''))), 0)"
)


@dataclass
class PassResult:
    name: str
    deleted: int = 0
    stripped: int = 0
    bytes: int = 0


@dataclass
class PruneReport:
    account_email: str | None
    categories: tuple[str, ...]
    strip_raw_days: int
    dry_run: bool
    passes: list[PassResult] = field(default_factory=list)
    threads_deleted: int = 0

    @property
    def deleted(self) -> int:
        return sum(p.deleted for p in self.passes)

    @property
    def stripped(self) -> int:
        return sum(p.stripped for p in self.passes)

    @property
    def bytes(self) -> int:
        return sum(p.bytes for p in self.passes)

    def as_text(self) -> str:
        head = "Prune (dry run: nothing changed)" if self.dry_run else "Prune"
        scope = self.account_email or "all accounts"
        lines = [f"{head} for {scope}"]
        for p in self.passes:
            lines.append(
                f"  {p.name}: delete {p.deleted}, strip {p.stripped}, ~{p.bytes / 1e6:.1f} MB"
            )
        if self.dry_run:
            lines.append("  threads left empty are removed when applied")
        else:
            lines.append(f"  empty threads removed: {self.threads_deleted}")
        lines.append(
            f"  total: delete {self.deleted}, strip {self.stripped}, ~{self.bytes / 1e6:.1f} MB"
        )
        return "\n".join(lines)


def _scope_sql(account_email: str | None) -> tuple[str, dict]:
    if account_email is None:
        return "true", {}
    return "a.email = %(email)s", {"email": account_email.lower()}


def _candidates_sql(cond: str) -> str:
    """Inbound messages matching `cond`, outside kept threads."""
    return f"""
        from messages m join accounts a on a.id = m.account_id
        where m.direction = 'inbound' and {cond}
          and m.thread_id not in ({KEPT_THREADS_SQL})
    """


def _run_pass(
    conn: psycopg.Connection, name: str, cond: str, params: dict, *, dry_run: bool
) -> PassResult:
    body = _candidates_sql(cond)
    result = PassResult(name)
    with conn.transaction():
        row = conn.execute(
            f"select count(*) filter (where not {_HAS_TRIAGE_SQL}),"
            f" count(*) filter (where {_HAS_TRIAGE_SQL}), {_BYTES_SQL} {body}",
            params,
        ).fetchone()
        result.deleted, result.stripped, result.bytes = int(row[0]), int(row[1]), int(row[2])
        if dry_run or (result.deleted == 0 and result.stripped == 0):
            return result
        conn.execute(
            f"update messages set body_text = '', raw = null where id in"
            f" (select m.id {body} and {_HAS_TRIAGE_SQL})",
            params,
        )
        conn.execute(
            f"delete from messages where id in (select m.id {body} and not {_HAS_TRIAGE_SQL})",
            params,
        )
    return result


def _strip_raw_pass(
    conn: psycopg.Connection, days: int, scope: str, params: dict, *, now: datetime, dry_run: bool
) -> PassResult:
    cond = f"{scope} and m.raw is not null and m.sent_at < %(raw_before)s"
    params = {**params, "raw_before": now - _days(days)}
    body = _candidates_sql(cond)
    result = PassResult(f"raw envelope older than {days}d")
    with conn.transaction():
        row = conn.execute(
            f"select count(*), coalesce(sum(octet_length(m.raw::text)), 0) {body}", params
        ).fetchone()
        result.stripped, result.bytes = int(row[0]), int(row[1])
        if not dry_run and result.stripped:
            conn.execute(f"update messages set raw = null where id in (select m.id {body})", params)
    return result


def _days(n: int):
    from datetime import timedelta

    return timedelta(days=n)


def prune(
    conn: psycopg.Connection,
    *,
    account_email: str | None = None,
    categories: tuple[str, ...] = DEFAULT_CATEGORIES,
    strip_raw_days: int = DEFAULT_STRIP_RAW_DAYS,
    dry_run: bool = True,
    now: datetime | None = None,
) -> PruneReport:
    now = now or datetime.now(UTC)
    scope, params = _scope_sql(account_email)
    report = PruneReport(account_email, tuple(categories), strip_raw_days, dry_run)

    if categories:
        report.passes.append(
            _run_pass(
                conn,
                "categories " + ", ".join(categories),
                f"{scope} and m.labels && %(labels)s::text[]",
                {**params, "labels": list(categories)},
                dry_run=dry_run,
            )
        )

    rows = conn.execute(
        f"select a.email, a.retention_days from accounts a"
        f" where a.retention_days is not null and {scope}",
        params,
    ).fetchall()
    for email, days in rows:
        report.passes.append(
            _run_pass(
                conn,
                f"retention {days}d for {email}",
                "a.email = %(acct)s and m.sent_at < %(before)s",
                {"acct": email, "before": now - _days(int(days))},
                dry_run=dry_run,
            )
        )

    if strip_raw_days > 0:
        report.passes.append(
            _strip_raw_pass(conn, strip_raw_days, scope, params, now=now, dry_run=dry_run)
        )

    with conn.transaction():
        empty = f"""
            from threads t
            where not exists (select 1 from messages m where m.thread_id = t.id)
              and t.id not in ({KEPT_THREADS_SQL})
        """
        report.threads_deleted = int(conn.execute(f"select count(*) {empty}").fetchone()[0])
        if not dry_run and report.threads_deleted:
            conn.execute(f"delete from threads where id in (select t.id {empty})")
    return report


def vacuum(conn: psycopg.Connection, *, full: bool = False) -> None:
    """Return the freed space to the operating system (`full`) or mark it reusable.

    VACUUM cannot run inside a transaction, so `conn` must be in autocommit mode.
    """
    if not conn.autocommit:
        raise ValueError("vacuum needs an autocommit connection")
    conn.execute("vacuum full messages, threads" if full else "vacuum (analyze) messages, threads")


def set_retention(conn: psycopg.Connection, account_email: str, days: int | None) -> int | None:
    with conn.transaction():
        row = conn.execute(
            "update accounts set retention_days = %s where email = %s returning retention_days",
            (days if days else None, account_email.lower()),
        ).fetchone()
    if row is None:
        raise LookupError(f"no account {account_email}")
    return row[0]
