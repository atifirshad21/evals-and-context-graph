"""Relationship context for a draft.

`gather` collects everything the drafting agent may use and remembers the ids of
what it read, so the draft's trajectory says exactly which messages, threads,
meetings and past human decisions shaped it.

Every query honors `as_of`: nothing newer than that instant is returned, so a
replay of history (the backfill eval) cannot see the future. Drafts and
reactions are never context: neither is mail the user actually wrote.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from pydantic import TypeAdapter

from relay import preferences as prefs_mod
from relay import repo
from relay.drafting.quoting import strip_quoted
from relay.models import DraftKind, Message
from relay.people.resolve import person_addresses, resolve_person
from relay.triage.context import is_reaction_body, normalize_email, not_draft_sql, not_reaction_sql

RELATED_THREADS = 5
MEETINGS = 3
TOPIC_MEETINGS = 2  # extra meetings with no shared participant but a similar topic
TOPIC_MIN_OVERLAP = 0.15
RECENCY_FLOOR = 0.2
RECENCY_DAYS = 90
KEYWORD_WEIGHT = 2.0
MIN_TOKEN_CHARS = 4
TOPIC_CANDIDATES = 300  # newest meetings scanned for topic-only matches
PRIOR_DECISIONS = 5
STYLE_SAMPLES = 5
SUMMARY_CHARS = 1_500
STYLE_CHARS = 400
RELATED_MESSAGES = 3  # messages shown per related thread
RELATED_MESSAGE_CHARS = 600
SNIPPET_CHARS = 160


def one_line(text: str | None, limit: int = SNIPPET_CHARS) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _date(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%d") if value else "????-??-??"


@dataclass
class Counterpart:
    email: str | None
    person_id: UUID | None = None
    name: str | None = None
    company: str | None = None


@dataclass
class RelatedMessage:
    direction: str | None
    sent_at: datetime | None
    text: str  # the author's own words (quoted history stripped), RELATED_MESSAGE_CHARS at most


@dataclass
class RelatedThread:
    thread_id: UUID
    subject: str | None
    last_message_at: datetime | None
    last_direction: str | None
    snippet: str
    messages: list[RelatedMessage] = field(default_factory=list)  # oldest first, last 3


@dataclass
class MeetingFactContext:
    kind: str
    text: str
    attributed_to: str | None = None


@dataclass
class MeetingContext:
    meeting_id: UUID
    title: str | None
    meeting_at: datetime | None
    summary: str  # first SUMMARY_CHARS of the notes; empty when the meeting has facts
    facts: list[MeetingFactContext] = field(default_factory=list)
    via: str = "counterpart"  # "counterpart" (shared participant) or "topic" (keywords only)


@dataclass
class PriorDecision:
    decision_id: UUID
    draft_id: UUID
    thread_id: UUID
    subject: str | None
    label: str
    edit_category: str | None
    feedback: str | None
    created_at: datetime | None


@dataclass
class StyleSample:
    message_id: UUID
    sent_at: datetime | None
    text: str


@dataclass
class ContextBundle:
    thread_id: UUID
    provider_thread_id: str
    subject: str | None
    account_id: UUID
    account_email: str
    user_name: str
    user_emails: list[str]
    messages: list[Message]
    counterpart: Counterpart
    related_threads: list[RelatedThread] = field(default_factory=list)
    meetings: list[MeetingContext] = field(default_factory=list)
    decisions: list[PriorDecision] = field(default_factory=list)
    style_samples: list[StyleSample] = field(default_factory=list)
    preferences: list[prefs_mod.Preference] = field(default_factory=list)
    as_of: datetime | None = None
    person_page: str | None = None  # the counterpart's memory page as of `as_of`
    person_memory_version: int | None = None

    # --- graph state (plain JSON-able data, so any checkpointer can store it) --

    def to_state(self) -> dict:
        return _ADAPTER.dump_python(self, mode="json")

    @classmethod
    def from_state(cls, data: dict) -> ContextBundle:
        return _ADAPTER.validate_python(data)

    # --- ids for the trajectory -------------------------------------------

    def trajectory(self) -> dict[str, Any]:
        """Ids read; `meeting_facts` lists "meeting id:fact count" for each meeting;
        `person_memory_version` is the counterpart's page version used (None: no page)."""
        return {
            "messages_read": [str(m.id) for m in self.messages],
            "related_threads": [str(t.thread_id) for t in self.related_threads],
            "meetings": [str(m.meeting_id) for m in self.meetings],
            "meeting_facts": [f"{m.meeting_id}:{len(m.facts)}" for m in self.meetings],
            "decisions": [str(d.decision_id) for d in self.decisions],
            "style_samples": [str(s.message_id) for s in self.style_samples],
            "preferences": [str(p.decision_id) for p in self.preferences],
            "person_memory_version": self.person_memory_version,
        }

    # --- reply plumbing ----------------------------------------------------

    def last_inbound(self) -> Message | None:
        return next((m for m in reversed(self.messages) if m.direction == "inbound"), None)

    def last_outbound(self) -> Message | None:
        return next((m for m in reversed(self.messages) if m.direction == "outbound"), None)

    def trigger_message(self, kind: DraftKind) -> Message | None:
        """The message a reply answers, or the user's last message for a follow-up."""
        if kind == "reply":
            return self.last_inbound() or (self.messages[-1] if self.messages else None)
        return self.last_outbound() or (self.messages[-1] if self.messages else None)

    def reply_to(self, kind: DraftKind) -> list[str]:
        """Recipients of the draft: who wrote last for a reply, else the counterpart."""
        if kind == "reply":
            sender = normalize_email(
                self.last_inbound().from_email if self.last_inbound() else None
            )
            if sender and sender not in self.user_emails:
                return [sender]
        return [self.counterpart.email] if self.counterpart.email else []

    def reply_subject(self) -> str:
        subject = (self.subject or "").strip()
        if not subject:
            return "Re:"
        return subject if subject.lower().startswith("re:") else f"Re: {subject}"

    # --- the tagged items the model and the judge both see -----------------

    def items(self) -> list[tuple[str, str]]:
        """(tag, one-line description) for every context item, in prompt order."""
        out: list[tuple[str, str]] = []
        if self.person_page:
            out.append(
                ("person-1", f"memory page about {self.counterpart.name or 'the counterpart'}")
            )
        for i, m in enumerate(self.messages, 1):
            who = "user" if m.direction == "outbound" else (m.from_email or "unknown")
            text = one_line(m.snippet or m.body_text, 80)
            out.append((f"msg-{i}", f"{_date(m.sent_at)} {who}: {text}"))
        for i, t in enumerate(self.related_threads, 1):
            out.append((f"thread-{i}", f"{_date(t.last_message_at)} {t.subject or '(no subject)'}"))
        for i, mt in enumerate(self.meetings, 1):
            out.append((f"meeting-{i}", f"{_date(mt.meeting_at)} {mt.title or '(untitled)'}"))
        for i, d in enumerate(self.decisions, 1):
            out.append((f"decision-{i}", f"{d.label} on '{d.subject or '(no subject)'}'"))
        for i, s in enumerate(self.style_samples, 1):
            out.append((f"style-{i}", f"user's sent mail {_date(s.sent_at)}"))
        return out

    def context_items(self) -> list[str]:
        return [f"{tag}: {desc}" for tag, desc in self.items()]


_ADAPTER: TypeAdapter[ContextBundle] = TypeAdapter(ContextBundle)


# --- SQL ----------------------------------------------------------------------


def _addr_expr(column: str) -> str:
    """Bare lowercased address from a column that may hold 'Name <a@b.c>'."""
    return f"lower(trim(coalesce(substring({column} from '<([^>]*)>'), {column})))"


def _involves_sql(alias: str) -> str:
    """Predicate: the message is from, to or cc the address bound as %(addr)s."""
    return (
        f"({_addr_expr(alias + '.from_email')} = %(addr)s or exists ("
        f"select 1 from unnest(coalesce({alias}.to_emails, '{{}}') "
        f"|| coalesce({alias}.cc_emails, '{{}}')) as t(raw_addr) "
        f"where {_addr_expr('t.raw_addr')} = %(addr)s))"
    )


def _involves_any_sql(alias: str) -> str:
    """Predicate: the message is from, to or cc any address in the list bound as %(addrs)s."""
    return (
        f"({_addr_expr(alias + '.from_email')} = any(%(addrs)s) or exists ("
        f"select 1 from unnest(coalesce({alias}.to_emails, '{{}}') "
        f"|| coalesce({alias}.cc_emails, '{{}}')) as t(raw_addr) "
        f"where {_addr_expr('t.raw_addr')} = any(%(addrs)s)))"
    )


def _real_mail_sql(alias: str) -> str:
    """Not a draft, not a reaction, and not after %(as_of)s."""
    return (
        f"{not_draft_sql(alias)} and {not_reaction_sql(alias)} "
        f"and (%(as_of)s::timestamptz is null or {alias}.sent_at <= %(as_of)s::timestamptz)"
    )


def _thread_messages(
    conn: psycopg.Connection, thread_id: UUID, as_of: datetime | None
) -> list[Message]:
    out: list[Message] = []
    for m in repo.fetch_thread_messages(conn, thread_id):
        if "DRAFT" in (m.labels or []):
            continue
        if m.direction == "outbound" and is_reaction_body(m.body_text):
            continue
        if as_of is not None and (m.sent_at is None or m.sent_at > as_of):
            continue
        # `raw` (the Gmail payload) is large and never used for drafting.
        out.append(m.model_copy(update={"raw": None}))
    return out


def _pick_counterpart(messages: list[Message], user_emails: set[str]) -> str | None:
    """The non-user address that appears most in the thread (latest wins ties)."""
    counts: Counter[str] = Counter()
    last_seen: dict[str, int] = {}
    for i, m in enumerate(messages):
        if m.direction == "outbound":
            addrs = [normalize_email(a) for a in (m.to_emails or [])]
        else:
            addrs = [normalize_email(m.from_email)]
        for a in addrs:
            if a and a not in user_emails:
                counts[a] += 1
                last_seen[a] = i
    if not counts:
        return None
    return max(counts, key=lambda a: (counts[a], last_seen[a]))


def _resolve_counterpart(conn: psycopg.Connection, email: str | None) -> Counterpart:
    if not email:
        return Counterpart(email=None)
    person = resolve_person(conn, email)
    if person is None:
        return Counterpart(email=email)
    return Counterpart(email=email, person_id=person.id, name=person.name, company=person.company)


def _related_threads(
    conn: psycopg.Connection, thread_id: UUID, addr: str | list[str], as_of: datetime | None
) -> list[RelatedThread]:
    """Up to RELATED_THREADS other threads involving the counterpart (any of their addresses),
    newest first, each with its last RELATED_MESSAGES real messages."""
    addrs = [addr] if isinstance(addr, str) else list(addr)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select t.id, t.subject, lm.sent_at, lm.direction, lm.snippet, lm.body_text
            from threads t
            cross join lateral (
                select m.sent_at, m.direction, m.snippet, m.body_text
                from messages m
                where m.thread_id = t.id and {_real_mail_sql("m")}
                order by m.sent_at desc nulls last, m.id
                limit 1
            ) lm
            where t.id <> %(thread)s
              and exists (
                  select 1 from messages m2
                  where m2.thread_id = t.id and {_real_mail_sql("m2")}
                    and {_involves_any_sql("m2")}
              )
            order by lm.sent_at desc nulls last, t.id
            limit {RELATED_THREADS}
            """,
            {"thread": thread_id, "addrs": addrs, "as_of": as_of},
        )
        found = cur.fetchall()
        out: list[RelatedThread] = []
        for r in found:
            cur.execute(
                f"""
                select m.direction, m.sent_at, m.body_text, m.snippet
                from messages m
                where m.thread_id = %(thread)s and {_real_mail_sql("m")}
                order by m.sent_at desc nulls last, m.id desc
                limit {RELATED_MESSAGES}
                """,
                {"thread": r["id"], "as_of": as_of},
            )
            recent = [
                RelatedMessage(
                    direction=m["direction"],
                    sent_at=m["sent_at"],
                    text=strip_quoted(m["body_text"] or m["snippet"] or "")[:RELATED_MESSAGE_CHARS],
                )
                for m in reversed(cur.fetchall())
            ]
            out.append(
                RelatedThread(
                    thread_id=r["id"],
                    subject=r["subject"],
                    last_message_at=r["sent_at"],
                    last_direction=r["direction"],
                    snippet=one_line(r["snippet"] or r["body_text"]),
                    messages=recent,
                )
            )
        return out


_STOPWORDS = frozenset(
    """
    about above after again also another because been before being between both call could
    does doing done down during each email from further have having here hello hope into just
    like make more most much need only other over please same should since some such than
    thank thanks that their them then there these they this those through under until very
    want week well were what when where which while will with would your yours
    """.split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def keyword_tokens(text: str | None) -> set[str]:
    """Lowercased alphanumeric tokens of at least MIN_TOKEN_CHARS chars, stopwords removed."""
    return {
        t
        for t in _TOKEN_RE.findall((text or "").lower())
        if len(t) >= MIN_TOKEN_CHARS and t not in _STOPWORDS
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _recency_score(meeting_at: datetime | None, now: datetime) -> float:
    """1.0 for today, falling linearly to RECENCY_FLOOR at RECENCY_DAYS days (and staying there)."""
    if meeting_at is None:
        return RECENCY_FLOOR
    age_days = max((now - meeting_at).total_seconds() / 86_400, 0.0)
    return max(1.0 - (1.0 - RECENCY_FLOOR) * age_days / RECENCY_DAYS, RECENCY_FLOOR)


def relevant_meetings(
    conn: psycopg.Connection,
    *,
    counterpart_emails: list[str],
    subject: str | None,
    latest_inbound_text: str | None,
    as_of: datetime | None,
    limit: int = MEETINGS,
) -> list[MeetingContext]:
    """The meetings most relevant to this thread, each with its extracted facts.

    Candidates are meetings no later than `as_of` that include one of the counterpart's
    addresses. Score = recency (1.0 today down to 0.2 at 90 days) + 2 x keyword overlap
    (Jaccard of tokens in title + notes vs. subject + latest inbound); the top `limit` win.
    Up to TOPIC_MEETINGS more meetings with no shared participant but keyword overlap of at
    least TOPIC_MIN_OVERLAP (a prep call about the same company) follow, flagged via="topic".
    """
    addrs = sorted({a.strip().lower() for a in counterpart_emails if a and a.strip()})
    now = as_of or datetime.now(UTC)
    query_tokens = keyword_tokens(f"{subject or ''} {latest_inbound_text or ''}")
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select id, title, meeting_at, summary_md,
                   exists (
                       select 1 from unnest(coalesce(participant_emails, '{}')) p
                       where lower(trim(p)) = any(%(addrs)s)
                   ) as with_counterpart
            from meetings
            where (%(as_of)s::timestamptz is null or meeting_at <= %(as_of)s::timestamptz)
            order by meeting_at desc nulls last, id
            """,
            {"addrs": addrs, "as_of": as_of},
        )
        rows = cur.fetchall()

    scored: list[tuple[float, dict]] = []
    topical: list[tuple[float, dict]] = []
    scanned_topic = 0
    for row in rows:
        overlap = _jaccard(
            keyword_tokens(f"{row['title'] or ''} {row['summary_md'] or ''}"), query_tokens
        )
        if row["with_counterpart"]:
            score = _recency_score(row["meeting_at"], now) + KEYWORD_WEIGHT * overlap
            scored.append((score, row))
        elif scanned_topic < TOPIC_CANDIDATES:
            scanned_topic += 1
            if overlap >= TOPIC_MIN_OVERLAP:
                topical.append((overlap, row))
    # rows arrive newest first, so a stable sort keeps recency as the tie-break
    scored.sort(key=lambda pair: -pair[0])
    topical.sort(key=lambda pair: -pair[0])
    picked = [(r, "counterpart") for _, r in scored[:limit]]
    picked += [(r, "topic") for _, r in topical[:TOPIC_MEETINGS]]
    facts = _meeting_facts(conn, [r["id"] for r, _ in picked])
    return [
        MeetingContext(
            meeting_id=r["id"],
            title=r["title"],
            meeting_at=r["meeting_at"],
            summary="" if facts.get(r["id"]) else (r["summary_md"] or "")[:SUMMARY_CHARS],
            facts=facts.get(r["id"], []),
            via=via,
        )
        for r, via in picked
    ]


def _meeting_facts(
    conn: psycopg.Connection, meeting_ids: list[UUID]
) -> dict[UUID, list[MeetingFactContext]]:
    """Every fact of each meeting's newest extraction (a re-extraction adds a newer batch)."""
    if not meeting_ids:
        return {}
    out: dict[UUID, list[MeetingFactContext]] = {}
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select f.meeting_id, f.kind, f.text, f.attributed_to
            from meeting_facts f
            where f.meeting_id = any(%s)
              and f.created_at = (
                  select max(f2.created_at) from meeting_facts f2 where f2.meeting_id = f.meeting_id
              )
            order by f.created_at, f.ctid  -- insertion order: the table is append-only
            """,
            (meeting_ids,),
        )
        for r in cur.fetchall():
            out.setdefault(r["meeting_id"], []).append(
                MeetingFactContext(kind=r["kind"], text=r["text"], attributed_to=r["attributed_to"])
            )
    return out


def _counterpart_addresses(conn: psycopg.Connection, counterpart: Counterpart) -> list[str]:
    """The counterpart's address plus any other addresses of the same person."""
    return person_addresses(conn, counterpart.email)


def _prior_decisions(
    conn: psycopg.Connection, addr: str | list[str], as_of: datetime | None
) -> list[PriorDecision]:
    """The agent's memory: the human's last decisions on drafts in threads with this address."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select d.id, d.draft_id, dr.thread_id, t.subject, d.label, d.edit_category,
                   d.feedback, d.created_at
            from decisions d
            join drafts dr on dr.id = d.draft_id
            join threads t on t.id = dr.thread_id
            where (%(as_of)s::timestamptz is null or d.created_at <= %(as_of)s::timestamptz)
              and exists (
                  select 1 from messages m
                  where m.thread_id = t.id and {_real_mail_sql("m")} and {_involves_any_sql("m")}
              )
            order by d.created_at desc, d.id
            limit {PRIOR_DECISIONS}
            """,
            {"addrs": [addr] if isinstance(addr, str) else list(addr), "as_of": as_of},
        )
        return [
            PriorDecision(
                decision_id=r["id"],
                draft_id=r["draft_id"],
                thread_id=r["thread_id"],
                subject=r["subject"],
                label=r["label"],
                edit_category=r["edit_category"],
                feedback=r["feedback"],
                created_at=r["created_at"],
            )
            for r in cur.fetchall()
        ]


def _style_samples(conn: psycopg.Connection, as_of: datetime | None) -> list[StyleSample]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select m.id, m.sent_at, m.body_text
            from messages m
            where m.direction = 'outbound'
              and {_real_mail_sql("m")}
              and btrim(coalesce(m.body_text, '')) <> ''
            order by m.sent_at desc nulls last, m.id
            limit {STYLE_SAMPLES}
            """,
            {"as_of": as_of},
        )
        return [
            StyleSample(
                message_id=r["id"], sent_at=r["sent_at"], text=r["body_text"].strip()[:STYLE_CHARS]
            )
            for r in cur.fetchall()
        ]


def _latest_inbound_text(messages: list[Message]) -> str:
    last = next((m for m in reversed(messages) if m.direction == "inbound"), None)
    return (last.body_text or last.snippet or "") if last else ""


def gather(
    conn: psycopg.Connection, thread_id: UUID, *, as_of: datetime | None = None
) -> ContextBundle:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select t.id, t.provider_thread_id, t.subject, a.id as account_id, a.email,
                   a.display_name
            from threads t join accounts a on a.id = t.account_id
            where t.id = %s
            """,
            (thread_id,),
        )
        thread = cur.fetchone()
        if thread is None:
            raise ValueError(f"unknown thread: {thread_id}")
        cur.execute("select email from accounts")
        user_emails = sorted({r["email"].lower() for r in cur.fetchall()})

    messages = _thread_messages(conn, thread_id, as_of)
    counterpart = _resolve_counterpart(conn, _pick_counterpart(messages, set(user_emails)))
    addr = counterpart.email
    addresses = _counterpart_addresses(conn, counterpart)
    page = (
        repo.latest_person_memory(conn, counterpart.person_id, as_of)
        if counterpart.person_id is not None
        else None
    )
    return ContextBundle(
        thread_id=thread_id,
        provider_thread_id=thread["provider_thread_id"],
        subject=thread["subject"],
        account_id=thread["account_id"],
        account_email=thread["email"],
        user_name=thread["display_name"] or thread["email"].split("@")[0],
        user_emails=user_emails,
        messages=messages,
        counterpart=counterpart,
        related_threads=_related_threads(conn, thread_id, addresses, as_of) if addr else [],
        meetings=relevant_meetings(
            conn,
            counterpart_emails=addresses,
            subject=thread["subject"],
            latest_inbound_text=_latest_inbound_text(messages),
            as_of=as_of,
        )
        if addr
        else [],
        decisions=_prior_decisions(conn, addresses, as_of) if addr else [],
        style_samples=_style_samples(conn, as_of),
        preferences=prefs_mod.collect(conn, thread["email"], addr, as_of=as_of),
        as_of=as_of,
        person_page=page.page_md if page else None,
        person_memory_version=page.version if page else None,
    )
