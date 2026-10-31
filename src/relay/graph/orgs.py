"""Which organization is a thread with?

Deterministic first, no model. Every message on the counterpart's side votes for an
organization and the thread takes the majority (ties go to the newest message):

- a hiring or calendar mailer (greenhouse, ashby, teamtailor, calendly ...) says nothing
  about the company by its domain, so the company comes from a non-generic subdomain
  (`firmable.au.teamtailor-mail.com` is Firmable), else the From display name
  ("Stuut via Ashby"), else a company named in the subject;
- a free-mail address says nothing either: the company is on the counterpart's person page
  ("Who they are"), else `people.company`, else named in the subject;
- any other domain names the company by its registrable domain (`mail.stuut.co` is Stuut).

An organization found by name and one found by domain are the same node when their keys
match: "Stuut" and stuut.co are both key `stuut`; "Abaka AI" and abaka.ai are both `abaka`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from email.utils import parseaddr
from uuid import UUID

import psycopg

from relay.drafting.style import is_freemail, is_mailer_domain
from relay.people.resolve import company_from_domain, is_webmail
from relay.triage.context import is_reaction_body, normalize_email
from relay.triage.rules import RULE_PROMO_LABEL

MAILER_DOMAINS = frozenset(
    """
    greenhouse.io greenhouse-mail.io lever.co ashbyhq.com workable.com teamtailor-mail.com
    smartrecruiters.com myworkday.com bamboohr.com rippling.com gem.com recruitee.com
    jobvite.com icims.com calendly.com read.ai zoom.us google.com
    """.split()
)
# Mailers whose From display name is a person (the host, the attendee), not the company.
PERSON_NAMED_MAILERS = frozenset({"calendly.com", "read.ai", "zoom.us", "google.com"})
# Subdomain labels that name a mail system or a region, never a company.
GENERIC_LABELS = frozenset(
    """
    mail e jobs app us au eu notifications hire em email send mg www noreply no-reply hiring
    careers talent recruiting uk ca apac emea notify mailer bounce bounces reply updates
    support team hello info smtp go click links
    """.split()
)
# Words dropped from a From display name before it is read as a company.
_NAME_NOISE = re.compile(
    r"\b(hiring team|recruiting team|talent team|talent acquisition|recruitment|recruiting"
    r"|careers|hiring|jobs|team|notifications?|no-?reply)\b",
    re.IGNORECASE,
)
_EXTRA_BRANDS = frozenset(
    ["google calendar", "google meet", "read ai"]
    + """
    google calendar invitation read zoom ashby greenhouse lever workable teamtailor
    smartrecruiters workday myworkday bamboohr rippling gem recruitee jobvite icims calendly
    """.split()
)
LEGAL_SUFFIXES = frozenset(
    "inc incorporated llc ltd limited ai corp corporation co gmbh pty plc ag sa".split()
)
MULTI_PART_SUFFIXES = frozenset({"co.uk", "com.au", "co.in", "com.br", "co.jp", "com.sg", "co.nz"})


# --- names and keys --------------------------------------------------------------------


def org_key(name: str) -> str:
    """Lowercase alphanumerics and single spaces, trailing legal suffixes (inc, llc, ltd,
    ai ...) removed: the label keeps them, the key does not."""
    words = re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).split()
    while len(words) > 1 and words[-1] in LEGAL_SUFFIXES:
        words.pop()
    return " ".join(words)


def role_key(role: str | None) -> str:
    """Lowercase alphanumeric words of a role, parentheticals dropped; 'general' when empty."""
    flat = re.sub(r"\([^)]*\)", " ", role or "")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", flat.lower()).split()) or "general"


def opportunity_key(org: str, kind: str, role: str | None) -> str:
    return f"{org}|{kind}|{role_key(role)}"


def registrable_domain(domain: str) -> str:
    """The domain a company owns: subdomains stripped, with a small list of two-part suffixes
    (co.uk, com.au ...)."""
    labels = [p for p in (domain or "").strip().lower().split(".") if p]
    if len(labels) >= 3 and ".".join(labels[-2:]) in MULTI_PART_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else ".".join(labels)


def mailer_base(domain: str) -> str | None:
    """The MAILER_DOMAINS entry `domain` belongs to, else the registrable domain when
    `rule_group` already treats it as a mailer, else None."""
    d = (domain or "").strip().lower()
    for m in MAILER_DOMAINS:
        if d == m or d.endswith("." + m):
            return m
    return registrable_domain(d) if is_mailer_domain(d) else None


def is_mailer(domain: str) -> bool:
    return mailer_base(domain) is not None


# --- company names in free text ----------------------------------------------------------

_CAP = r"((?:[A-Z0-9][\w&'’.\-]*)(?:\s+[A-Z0-9][\w&'’.\-]*){0,3})"
_PREFIX = r"^(?:(?:re|fwd?)\s*:\s*)*"
_SUBJECT_PATTERNS = tuple(
    re.compile(p)
    for p in (
        rf"@\s*{_CAP}",
        rf"{_PREFIX}{_CAP}\s+[-–—]\s",
        rf"{_PREFIX}{_CAP}\s+(?:Application|Interview)\b",
        rf"\bat\s+{_CAP}",
        rf"\bwith\s+{_CAP}",
        rf"\bto\s+{_CAP}",
        rf"\|\s*{_CAP}",
    )
)
_NOT_A_COMPANY = frozenset(
    """
    your you the a an my our new application applications interview update updates re fw fwd
    meeting call thanks thank hello hi next first time confirmed reminder invitation calendar
    request offer follow following quick intro introduction role position job jobs team welcome
    congratulations important action required final updated scheduled schedule rescheduled
    canceled cancelled accepted declined tomorrow today monday tuesday wednesday thursday
    friday saturday sunday mon tue wed thu fri sat sun this that it us me them our
    """.split()
)


def _tidy(name: str) -> str:
    return name.strip(" .,;:-–—|'\"")


def _plausible(name: str) -> bool:
    first = re.split(r"\s+", name.strip().lower())[0] if name.strip() else ""
    if re.fullmatch(r"\d[\d:.,]*(am|pm|st|nd|rd|th)?", first):  # a time or a date, not a name
        return False
    return bool(name) and first not in _NOT_A_COMPANY and len(org_key(name)) >= 2


def subject_companies(subject: str | None) -> list[str]:
    """Company names a subject mentions, most specific pattern first."""
    out: list[str] = []
    for pattern in _SUBJECT_PATTERNS:
        found = pattern.search(subject or "")
        if found:
            name = _tidy(found.group(1))
            if _plausible(name) and name not in out:
                out.append(name)
    return out


def subject_org(subject: str | None, known: dict[str, str]) -> tuple[str, str] | None:
    """(key, label) of the company a subject names: an existing organization whose label
    appears in the subject wins; otherwise the first pattern that yields a plausible name."""
    text = subject or ""
    for key, label in sorted(known.items(), key=lambda kv: -len(kv[1])):
        if len(label) >= 3 and re.search(rf"(?<!\w){re.escape(label)}(?!\w)", text, re.IGNORECASE):
            return key, label
    for name in subject_companies(text):
        key = org_key(name)
        return key, known.get(key, name)
    return None


def company_from_page(page_md: str | None) -> str | None:
    """The company named in the "Who they are" section of a person page, or None."""
    if not page_md:
        return None
    section = re.search(r"##\s*Who they are\s*\n(.*?)(?=\n##\s|\Z)", page_md, re.S | re.I)
    if not section:
        return None
    text = section.group(1).replace("*", "").replace("_", " ")[:400]
    found = re.search(rf"\b(?:at|for|with|of|from|joined)\s+{_CAP}", text)
    if not found:
        return None
    name = _tidy(found.group(1))
    return name if _plausible(name) else None


# --- resolving ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrgRef:
    """An organization found for a message or a thread; it becomes a node on `ensure_org`."""

    key: str
    label: str
    domains: tuple[str, ...] = field(default=())


def _ref(name: str, known: dict[str, str], domains: tuple[str, ...] = ()) -> OrgRef | None:
    key = org_key(name)
    if not key:
        return None
    return OrgRef(key=key, label=known.get(key, name), domains=domains)


def clean_display_name(name: str | None, domain: str) -> str | None:
    """A company name out of a mailer's From display name ("Stuut via Ashby" -> "Stuut",
    "Abaka AI Hiring Team" -> "Abaka AI"), or None when nothing company-like is left."""
    flat = re.sub(r"\s+via\s+.*$", "", name or "", flags=re.IGNORECASE)
    flat = " ".join(_NAME_NOISE.sub(" ", flat).split())
    flat = _tidy(flat)
    if not flat or "@" in flat or not _plausible(flat):
        return None
    base = (mailer_base(domain) or domain).split(".")[0]
    brands = {org_key(base), *(org_key(p) for p in base.split("-")), *_EXTRA_BRANDS}
    return None if org_key(flat) in brands or flat.lower() in brands else flat


def _mailer_org(
    domain: str, display_name: str | None, subject: str | None, known: dict[str, str]
) -> OrgRef | None:
    base = mailer_base(domain) or registrable_domain(domain)
    registrable = registrable_domain(domain)
    sub = domain[: -len(registrable)].rstrip(".").split(".") if domain != registrable else []
    for label in sub:
        if label and label not in GENERIC_LABELS:
            return _ref(label.capitalize(), known)
    if base not in PERSON_NAMED_MAILERS:
        cleaned = clean_display_name(display_name, domain)
        if cleaned:
            return _ref(cleaned, known)
    named = subject_org(subject, known)
    return _ref(named[1], known) if named else None


def _freemail_org(
    directory: Directory, addr: str, subject: str | None, known: dict[str, str]
) -> OrgRef | None:
    person = directory.people.get(addr)
    if person is not None:
        company = company_from_page(person.page_md)
        if company:
            return _ref(company, known)
        if person.company:
            return _ref(person.company, known)
    named = subject_org(subject, known)
    return _ref(named[1], known) if named else None


def _domain_org(domain: str, subject: str | None, known: dict[str, str]) -> OrgRef | None:
    registrable = registrable_domain(domain)
    label = company_from_domain(f"x@{registrable}")
    if not label:
        return None
    key = org_key(label)
    mentioned = subject_org(subject, {})
    if mentioned and org_key(mentioned[1]) == key:
        label = mentioned[1]  # "Abaka AI" in the subject beats the bare "Abaka"
    return OrgRef(key=key, label=known.get(key, label), domains=(registrable,))


def org_for_address(
    directory: Directory,
    addr: str,
    display_name: str | None,
    subject: str | None,
    known: dict[str, str],
) -> OrgRef | None:
    """The organization one counterpart address stands for in a thread with this subject."""
    domain = addr.rpartition("@")[2].lower()
    if not domain:
        return None
    if is_mailer(domain):
        return _mailer_org(domain, display_name, subject, known)
    if is_freemail(domain) or is_webmail(addr):
        return _freemail_org(directory, addr, subject, known)
    return _domain_org(domain, subject, known)


def known_orgs(conn: psycopg.Connection) -> dict[str, str]:
    """{key: label} of every organization node."""
    return {
        r[0]: r[1]
        for r in conn.execute(
            "select key, label from graph_nodes where kind = 'organization' order by created_at"
        ).fetchall()
    }


@dataclass
class PersonInfo:
    """What organization resolution reads about a known person."""

    id: UUID
    name: str | None
    company: str | None
    page_md: str | None  # the newest memory page, if any


@dataclass
class Directory:
    """Everything resolution looks up, loaded up front so a whole build needs a constant
    number of queries: the user's own addresses, the organizations known so far (key -> label,
    kept current by the caller) and the people behind the counterpart addresses."""

    own: set[str] = field(default_factory=set)
    known: dict[str, str] = field(default_factory=dict)
    people: dict[str, PersonInfo] = field(default_factory=dict)
    # addresses that only ever forward mail to the user's accounts (the user's own other
    # mailbox): they are never an organization and never a person at one
    forwarders: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, conn: psycopg.Connection, addresses: Iterable[str]) -> Directory:
        addresses = list(addresses)
        return cls(
            own=user_addresses(conn),
            known=known_orgs(conn),
            people=load_people(conn, addresses),
            forwarders=load_forwarders(conn, addresses),
        )


def load_forwarders(conn: psycopg.Connection, addresses: Iterable[str]) -> set[str]:
    """The addresses among `addresses` whose every message to the user's accounts is a forward
    (subject "Fwd:" / "FW:" or a forwarded-message marker in the body). One query."""
    wanted = sorted({a for a in addresses if a})
    if not wanted:
        return set()
    rows = conn.execute(
        r"""
        select m.from_email
        from messages m join threads t on t.id = m.thread_id
        where m.from_email = any(%s) and m.direction = 'inbound'
          and not ('DRAFT' = any(coalesce(m.labels, '{}')))
        group by m.from_email
        having bool_and(
                   t.subject ~* '^\s*((re|fwd?|fw)\s*:\s*)*(fwd?|fw)\s*:'
                   or left(m.body_text, 4000) ~* 'forwarded message|begin forwarded message'
               )
           and bool_and(
                   coalesce(m.to_emails, '{}') <@ (select array_agg(lower(email)) from accounts)
               )
        """,
        (wanted,),
    ).fetchall()
    return {r[0] for r in rows}


def load_people(conn: psycopg.Connection, addresses: Iterable[str]) -> dict[str, PersonInfo]:
    """{address: PersonInfo} for the addresses that belong to a person (one query)."""
    wanted = sorted({a for a in addresses if a})
    if not wanted:
        return {}
    rows = conn.execute(
        """
        select pe.email, p.id, p.name, p.company, pm.page_md
        from person_emails pe
        join people p on p.id = pe.person_id
        left join lateral (
            select page_md from person_memory where person_id = p.id order by version desc limit 1
        ) pm on true
        where pe.email = any(%s)
        """,
        (wanted,),
    ).fetchall()
    return {r[0]: PersonInfo(*r[1:]) for r in rows}


@dataclass
class ThreadMail:
    """The slice of a message that organization resolution needs."""

    id: UUID
    direction: str | None
    from_email: str | None
    to_emails: list[str]
    sent_at: datetime | None
    body_text: str | None
    labels: list[str]
    from_name: str | None
    promo: bool = False  # triaged `ignore` by the promo-label rule


def load_mail(
    conn: psycopg.Connection, thread_ids: Sequence[UUID], body_chars: int | None = None
) -> dict[UUID, list[ThreadMail]]:
    """The real messages (no drafts, no outbound reactions) of every thread in one query,
    oldest first. `body_chars` cuts bodies in the database (None: whole body). The From
    display name comes from the raw headers without shipping the payload."""
    rows = conn.execute(
        """
        select m.thread_id, m.id, m.direction, m.from_email, coalesce(m.to_emails, '{}'),
               m.sent_at,
               case when %(n)s::int is null then m.body_text else left(m.body_text, %(n)s::int) end,
               coalesce(m.labels, '{}'),
               (
                   select h ->> 'value'
                   from jsonb_array_elements(
                       case when jsonb_typeof(m.raw -> 'headers') = 'array'
                            then m.raw -> 'headers' else '[]'::jsonb end
                   ) h
                   where lower(h ->> 'name') = 'from'
                   limit 1
               ),
               exists (
                   select 1 from triage_decisions td
                   where td.message_id = m.id and td.label = 'ignore' and td.model = %(promo)s
               )
        from messages m
        where m.thread_id = any(%(ids)s) and not ('DRAFT' = any(coalesce(m.labels, '{}')))
        order by m.thread_id, m.sent_at nulls last, m.id
        """,
        {"ids": list(thread_ids), "n": body_chars, "promo": RULE_PROMO_LABEL},
    ).fetchall()
    out: dict[UUID, list[ThreadMail]] = {t: [] for t in thread_ids}
    for tid, mid, direction, sender, to, sent_at, body, labels, header, promo in rows:
        if direction == "outbound" and is_reaction_body(body):
            continue
        name = parseaddr(sender or "")[0] or (parseaddr(header or "")[0] or None)
        out[tid].append(
            ThreadMail(mid, direction, sender, list(to), sent_at, body, list(labels), name, promo)
        )
    return out


def thread_mail(conn: psycopg.Connection, thread_id: UUID) -> list[ThreadMail]:
    """The thread's real messages (no drafts, no outbound reactions), oldest first."""
    return load_mail(conn, [thread_id])[thread_id]


def user_addresses(conn: psycopg.Connection) -> set[str]:
    return {r[0].lower() for r in conn.execute("select email from accounts").fetchall()}


def counterpart_addresses(mail: Iterable[ThreadMail]) -> set[str]:
    """Every address the thread's mail was exchanged with (senders and recipients)."""
    found: set[str] = set()
    for m in mail:
        found.add(normalize_email(m.from_email))
        found.update(normalize_email(a) for a in m.to_emails)
    return {a for a in found if a}


# --- forwarded mail ------------------------------------------------------------------------

_FWD_SUBJECT = re.compile(r"^\s*(?:(?:re)\s*:\s*)*(?:fwd?|fw)\s*:", re.IGNORECASE)
_FWD_MARKER = re.compile(r"-{3,}\s*forwarded message\s*-{3,}|begin forwarded message\s*:", re.I)
_FROM_LINE = re.compile(r"^[\s*>_]*from\s*:\s*[*_]*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
FORWARD_SEARCH_CHARS = 1_500


@dataclass(frozen=True)
class Forward:
    """A forwarded message: who wrote the original, when the header block names them."""

    address: str | None
    name: str | None


def forward_of(subject: str | None, m: ThreadMail, *, first: bool) -> Forward | None:
    """Whether `m` is a forward and, if so, the original sender from the forwarded header block
    (the first `From:` line after the marker). A body marker is decisive; a "Fwd:" subject only
    counts for the thread's first message or one that has a header block."""
    body = m.body_text or ""
    marker = _FWD_MARKER.search(body)
    subject_fwd = bool(_FWD_SUBJECT.match(subject or ""))
    if marker is None and not (subject_fwd and first):
        return None
    start = marker.end() if marker else 0
    line = _FROM_LINE.search(body, start, start + FORWARD_SEARCH_CHARS)
    if line is None:
        return Forward(None, None)
    name, addr = parseaddr(line.group(1).replace("*", "").replace("_", " ").strip())
    addr = addr.strip().lower()
    return Forward(addr if "@" in addr else None, (name or "").strip() or None)


def resolve_org_in(
    directory: Directory, subject: str | None, mail: Sequence[ThreadMail]
) -> OrgRef | None:
    """The organization a thread is with, or None. Inbound senders vote first; a thread with
    no usable inbound side falls back to the recipients of the user's own mail. The majority
    wins and a tie goes to the organization seen in the newest message."""
    own, known = directory.own, directory.known
    skip = own | directory.forwarders

    def vote(addresses: list[tuple[str, str | None]]) -> list[OrgRef]:
        refs = []
        for addr, name in addresses:
            if addr and addr not in skip:
                ref = org_for_address(directory, addr, name, subject, known)
                if ref is not None:
                    refs.append(ref)
        return refs

    def forwarded_vote(fwd: Forward) -> list[OrgRef]:
        """A forward speaks for its original sender, else for the company in its subject."""
        if fwd.address and fwd.address not in skip:
            found = vote([(fwd.address, fwd.name)])
            if found:
                return found
        named = subject_org(_FWD_SUBJECT.sub("", subject or "", count=1), known)
        ref = _ref(named[1], known) if named else None
        return [ref] if ref else []

    forwards = {
        m.id: forward_of(subject, m, first=i == 0) for i, m in enumerate(mail)
    }  # message id -> Forward | None
    votes: list[OrgRef] = []
    for m in mail:
        if m.direction != "inbound":
            continue
        if forwards[m.id] is not None:
            votes += forwarded_vote(forwards[m.id])
        else:
            votes += vote([(normalize_email(m.from_email), m.from_name)])
    if not votes:
        for m in mail:
            if m.direction != "outbound":
                continue
            if forwards[m.id] is not None:
                votes += forwarded_vote(forwards[m.id])
            else:
                votes += vote([(normalize_email(a), None) for a in m.to_emails])
    if not votes:
        return None
    counts = Counter(v.key for v in votes)
    newest = {v.key: i for i, v in enumerate(votes)}
    best = max(counts, key=lambda k: (counts[k], newest[k]))
    chosen = [v for v in votes if v.key == best]
    domains = tuple(sorted({d for v in chosen for d in v.domains}))
    label = known.get(best) or max((v.label for v in chosen), key=lambda x: (len(x), x))
    return OrgRef(key=best, label=label, domains=domains)


def resolve_org(
    conn: psycopg.Connection, thread_id: UUID, *, mail: list[ThreadMail] | None = None
) -> OrgRef | None:
    """`resolve_org_in` for one thread, loading what it needs from the database."""
    subject = (conn.execute("select subject from threads where id = %s", (thread_id,)).fetchone()
               or (None,))[0]  # fmt: skip
    mail = thread_mail(conn, thread_id) if mail is None else mail
    return resolve_org_in(Directory.load(conn, counterpart_addresses(mail)), subject, mail)
