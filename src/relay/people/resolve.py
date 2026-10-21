"""Resolve addresses into people.

`resolve_people` scans every message (from, to, cc, across all accounts) and every meeting
participant list, and builds or extends `people` / `person_emails`. It is idempotent: a
second run over the same data creates nothing. Two addresses become one person only when
their normalised full name is identical AND there is a second signal (see `_should_merge`),
because merging two different people corrupts every page written about them.

A person record is created only for an address the user has written to (to or cc of an
outbound message, any account) or that is in a meeting's participant list; cold inbound-only
senders and cc-only addresses get none.

`resolve_person` and `person_addresses` are the lookups the drafting context uses.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from email.header import decode_header, make_header
from email.utils import getaddresses
from itertools import combinations
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from relay import repo
from relay.models import Person
from relay.triage.context import is_reaction_body, normalize_email
from relay.triage.rules import is_automated_sender

WEBMAIL_DOMAINS = frozenset(
    """
    gmail.com googlemail.com outlook.com hotmail.com live.com msn.com yahoo.com ymail.com
    icloud.com me.com mac.com aol.com proton.me protonmail.com pm.me gmx.com gmx.net
    fastmail.com hey.com mail.com zoho.com yandex.com
    """.split()
)

# A bulk-looking local part. Only applied to an address that never carried a display name:
# a person who signs "Newsletter Bot" is still skipped by `is_automated_sender` if it is
# no-reply, but a named human at an address like news@ is kept.
_BULK_LOCAL = re.compile(
    r"^(no[-_.]?reply|do[-_.]?not[-_.]?reply|notifications?|newsletters?|news|mailer|mailer-daemon"
    r"|bounces?|updates?|digest|alerts?|marketing|promo(tion)?s?|announce(ments)?)([+._-].*)?$"
)
_SECOND_LEVEL = frozenset({"co", "com", "org", "net", "ac", "gov", "edu"})


def _domain(addr: str) -> str:
    return addr.rsplit("@", 1)[-1] if "@" in addr else ""


def is_webmail(addr: str) -> bool:
    return _domain(addr) in WEBMAIL_DOMAINS


def normalize_name(name: str | None) -> str | None:
    """Lowercased, punctuation-stripped full name; None unless it has at least two tokens."""
    tokens = re.sub(r"[^\w\s]", " ", (name or "").lower().replace("_", " ")).split()
    return " ".join(tokens) if len(tokens) >= 2 else None


def company_from_domain(addr: str) -> str | None:
    """'Acme' from alice@acme.com or alice@mail.acme.co.uk; None for webmail."""
    domain = _domain(addr)
    if not domain or domain in WEBMAIL_DOMAINS:
        return None
    labels = domain.split(".")
    if len(labels) == 1:
        return labels[0].capitalize()
    pick = labels[-3] if len(labels) >= 3 and labels[-2] in _SECOND_LEVEL else labels[-2]
    return pick.capitalize()


def _decode(value: str) -> str:
    try:
        return str(make_header(decode_header(value)))
    except Exception:  # noqa: BLE001 - malformed encoded words: keep the raw header value
        return value


def _clean_name(name: str | None, addr: str) -> str | None:
    flat = " ".join((name or "").split()).strip("\"' ")
    if not flat or "@" in flat or flat.lower() == addr or flat.lower() == addr.split("@")[0]:
        return None
    return flat


def _pairs(values: list[str]) -> list[tuple[str | None, str]]:
    """(display name, lowercased address) for each address in header-style values."""
    out = []
    for name, raw in getaddresses(values):
        addr = raw.strip().lower()
        if "@" in addr:
            out.append((_clean_name(_decode(name), addr), addr))
    return out


@dataclass
class _Seen:
    """Everything observed about one address."""

    names: Counter[str] = field(default_factory=Counter)
    companies: Counter[str] = field(default_factory=Counter)
    inbound: set[Any] = field(default_factory=set)  # ids of messages they sent
    outbound: set[Any] = field(default_factory=set)  # ids of the user's messages to them
    meetings: set[Any] = field(default_factory=set)
    gatherings: set[Any] = field(default_factory=set)  # threads and meetings they appear in
    meeting_names: set[str] = field(default_factory=set)  # normalised names in meeting lists

    @property
    def usage(self) -> int:
        return len(self.inbound) + len(self.outbound) + len(self.meetings)

    @property
    def best_name(self) -> str | None:
        if not self.names:
            return None
        return max(self.names, key=lambda n: (self.names[n], len(n), n))


@dataclass
class ResolveReport:
    addresses: int = 0  # distinct non-owner addresses seen
    people_created: int = 0
    emails_linked: int = 0
    merges: int = 0  # addresses attached to a person that already had another address
    skipped_automated: int = 0
    skipped_cold: int = 0  # never written to and in no meeting: no person record
    people_updated: int = 0  # existing people whose derived fields changed
    dry_run: bool = False

    def as_text(self) -> str:
        text = (
            f"addresses={self.addresses} people_created={self.people_created} "
            f"emails_linked={self.emails_linked} merges={self.merges} "
            f"skipped_automated={self.skipped_automated} skipped_cold={self.skipped_cold} "
            f"people_updated={self.people_updated}"
        )
        return text + (" (dry run, nothing written)" if self.dry_run else "")


# --- scanning -----------------------------------------------------------------


def _scan(conn: psycopg.Connection) -> dict[str, _Seen]:
    """Per-address observations across every message and meeting."""
    owners = {r[0].lower() for r in conn.execute("select email from accounts").fetchall()}
    seen: dict[str, _Seen] = defaultdict(_Seen)

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select id, thread_id, direction, from_email, to_emails, cc_emails,
                   raw -> 'headers' as headers, body_text
            from messages
            where not ('DRAFT' = any(coalesce(labels, '{}')))
            """
        )
        for m in cur:
            from_pairs = _pairs([m["from_email"]] if m["from_email"] else [])
            to_pairs = _pairs((m["to_emails"] or []) + (m["cc_emails"] or []))
            names: dict[str, str] = {}
            for header in m["headers"] if isinstance(m["headers"], list) else []:
                if isinstance(header, dict) and str(header.get("name", "")).lower() in (
                    "from", "to", "cc",
                ):  # fmt: skip
                    for name, addr in _pairs([str(header.get("value") or "")]):
                        if name:
                            names.setdefault(addr, name)
            for name, addr in from_pairs + to_pairs:
                if name:
                    names.setdefault(addr, name)

            sender = from_pairs[0][1] if from_pairs else None
            outbound = (
                m["direction"] == "outbound"
                if m["direction"]
                else (sender in owners if sender else False)
            )
            recipients = [a for _, a in to_pairs]
            involved = ([sender] if sender else []) + recipients
            for addr in involved:
                if addr in owners:
                    continue
                s = seen[addr]
                s.gatherings.add(("t", m["thread_id"]))
                if addr in names:
                    s.names[names[addr]] += 1
            if outbound and not is_reaction_body(m["body_text"]):
                for addr in set(recipients) - owners:
                    seen[addr].outbound.add(m["id"])
            elif not outbound and sender and sender not in owners:
                seen[sender].inbound.add(m["id"])

        cur.execute("select id, participant_emails, raw from meetings")
        for mt in cur:
            participants = (mt["raw"] or {}).get("participants")
            entries: list[dict[str, Any]] = [
                p for p in participants or [] if isinstance(p, dict) and p.get("email")
            ]
            listed = {str(p["email"]).strip().lower() for p in entries}
            for e in mt["participant_emails"] or []:
                if e.strip().lower() not in listed:
                    entries.append({"email": e})
            for p in entries:
                addr = str(p["email"]).strip().lower()
                if "@" not in addr or addr in owners:
                    continue
                s = seen[addr]
                s.meetings.add(mt["id"])
                s.gatherings.add(("m", mt["id"]))
                name = _clean_name(p.get("name"), addr)
                if name:
                    s.names[name] += 1
                    if normalize_name(name):
                        s.meeting_names.add(normalize_name(name))
                company = " ".join(str(p.get("company") or "").split())
                if company:
                    s.companies[company] += 1

    return dict(seen)


# --- merge rules --------------------------------------------------------------


def _should_merge(a: str, b: str, seen: dict[str, _Seen], key: str) -> bool:
    """Same normalised full name `key` (checked by the caller) plus one more signal."""
    da, db_ = _domain(a), _domain(b)
    if da == db_ and da not in WEBMAIL_DOMAINS:
        return True  # the same work domain
    if seen[a].gatherings & seen[b].gatherings:
        return True  # both addresses sit in one thread's or one meeting's participants
    # one webmail, one work address, and the name is listed in a meeting
    return is_webmail(a) != is_webmail(b) and (
        key in seen[a].meeting_names or key in seen[b].meeting_names
    )


def _cluster(seen: dict[str, _Seen]) -> list[list[str]]:
    """Group addresses into prospective people (union-find over the merge rules)."""
    parent = {a: a for a in seen}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_name: dict[str, list[str]] = defaultdict(list)
    for addr, s in seen.items():
        key = normalize_name(s.best_name)
        if key:
            by_name[key].append(addr)
    for key, addrs in by_name.items():
        for a, b in combinations(sorted(addrs), 2):
            if _should_merge(a, b, seen, key):
                parent[find(a)] = find(b)

    clusters: dict[str, list[str]] = defaultdict(list)
    for addr in sorted(seen):
        clusters[find(addr)].append(addr)
    return list(clusters.values())


# --- resolving ----------------------------------------------------------------


def _derive(group: list[str], seen: dict[str, _Seen]) -> dict[str, Any]:
    """name, company, primary_email and raw counts for the addresses of one person."""
    names: Counter[str] = Counter()
    companies: Counter[str] = Counter()
    for a in group:
        names.update(seen[a].names)
        companies.update(seen[a].companies)
    primary = max(group, key=lambda a: (seen[a].usage, -len(a), a))
    name = max(names, key=lambda n: (names[n], len(n), n)) if names else None
    company = max(companies, key=lambda c: (companies[c], c)) if companies else None
    if company is None:
        work = [a for a in sorted(group, key=lambda a: -seen[a].usage) if not is_webmail(a)]
        company = company_from_domain(work[0]) if work else None
    return {
        "name": name,
        "company": company,
        "primary_email": primary,
        "raw": {
            "messages_in": len(set().union(*(seen[a].inbound for a in group))),
            "messages_out": len(set().union(*(seen[a].outbound for a in group))),
            "meetings": len(set().union(*(seen[a].meetings for a in group))),
        },
    }


def _skip_as_automated(addr: str, s: _Seen) -> bool:
    if is_automated_sender(addr):
        return True
    local = addr.split("@", 1)[0]
    return not s.names and bool(_BULK_LOCAL.match(local))


def resolve_people(conn: psycopg.Connection, *, dry_run: bool = False) -> ResolveReport:
    report = ResolveReport(dry_run=dry_run)
    seen = _scan(conn)
    mapped: dict[str, Any] = {
        r[0]: r[1] for r in conn.execute("select email, person_id from person_emails").fetchall()
    }
    candidates: dict[str, _Seen] = {}
    for addr, s in seen.items():
        if addr in mapped:
            candidates[addr] = s
        elif _skip_as_automated(addr, s):
            report.skipped_automated += 1
        elif not (s.outbound or s.meetings):
            report.skipped_cold += 1  # only ever wrote to us, or was cc'd: not a person yet
        else:
            candidates[addr] = s
    report.addresses = len(candidates)

    existing = {
        r[0]: r
        for r in conn.execute(
            "select id, name, company, primary_email, raw, created_at from people"
        ).fetchall()
    }

    # Assign every address to a person: its existing one, else the existing person of a
    # cluster-mate (the oldest), else a new person per cluster. Two existing people are
    # never merged: that would orphan one of their pages.
    assigned: dict[Any, list[str]] = defaultdict(list)
    for i, group in enumerate(_cluster(candidates)):
        owners = sorted({mapped[a] for a in group if a in mapped}, key=lambda p: existing[p][5])
        for addr in group:
            assigned[mapped.get(addr) or (owners[0] if owners else ("new", i))].append(addr)

    def apply() -> None:
        for key, addrs in assigned.items():
            new = [a for a in addrs if a not in mapped]
            derived = _derive(addrs, candidates)
            if isinstance(key, tuple):  # a person that does not exist yet
                report.people_created += 1
                report.merges += len(new) - 1
                report.emails_linked += len(new)
                if not dry_run:
                    person_id = repo.insert_person(conn, Person(**derived)).id
                    for addr in new:
                        repo.link_person_email(conn, person_id, addr)
                continue
            report.merges += len(new)
            report.emails_linked += len(new)
            if not dry_run:
                for addr in new:
                    repo.link_person_email(conn, key, addr)
            _, name, company, primary, raw, _created = existing[key]
            changed = {
                "name": name or derived["name"],  # a curated name or company is kept
                "company": company or derived["company"],
                "primary_email": derived["primary_email"],
                "raw": derived["raw"],
            }
            if (name, company, primary, raw) != tuple(changed.values()):
                report.people_updated += 1
                if not dry_run:
                    conn.execute(
                        "update people set name = %s, company = %s, primary_email = %s, "
                        "raw = %s where id = %s",
                        (*list(changed.values())[:3], Jsonb(changed["raw"]), key),
                    )

    if dry_run:
        apply()
    else:
        with conn.transaction():
            apply()
    return report


# --- lookups used by the drafting context ---------------------------------------


def resolve_person(conn: psycopg.Connection, email: str | None) -> Person | None:
    """The person an address belongs to, or None."""
    addr = normalize_email(email)
    if not addr:
        return None
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select p.* from person_emails pe join people p on p.id = pe.person_id
            where pe.email = %s
            """,
            (addr,),
        )
        row = cur.fetchone()
    return Person(**row) if row else None


def person_addresses(conn: psycopg.Connection, email: str | None) -> list[str]:
    """Every address of the person `email` belongs to, sorted. An address with no person
    record maps to itself; an empty address to an empty list."""
    addr = normalize_email(email)
    if not addr:
        return []
    person = resolve_person(conn, addr)
    if person is None:
        return [addr]
    rows = conn.execute(
        "select email from person_emails where person_id = %s", (person.id,)
    ).fetchall()
    return sorted({addr, *(r[0] for r in rows)})
