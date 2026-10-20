"""Relationship context for a draft.

`gather` collects everything the drafting agent may use and remembers the ids of
what it read, so the draft's trajectory says exactly which messages, threads,
meetings and past human decisions shaped it.

Every query honors `as_of`: nothing newer than that instant is returned, so a
replay of history (the backfill eval) cannot see the future. Drafts and
reactions are never context: neither is mail the user actually wrote.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from pydantic import TypeAdapter

from relay import preferences as prefs_mod
from relay import repo
from relay.models import DraftKind, Message
from relay.triage.context import is_reaction_body, normalize_email, not_draft_sql, not_reaction_sql

RELATED_THREADS = 5
MEETINGS = 3
PRIOR_DECISIONS = 5
STYLE_SAMPLES = 5
SUMMARY_CHARS = 1_500
STYLE_CHARS = 400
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
class RelatedThread:
    thread_id: UUID
    subject: str | None
    last_message_at: datetime | None
    last_direction: str | None
    snippet: str


@dataclass
class MeetingContext:
    meeting_id: UUID
    title: str | None
    meeting_at: datetime | None
    summary: str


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

    # --- graph state (plain JSON-able data, so any checkpointer can store it) --

    def to_state(self) -> dict:
        return _ADAPTER.dump_python(self, mode="json")

    @classmethod
    def from_state(cls, data: dict) -> ContextBundle:
        return _ADAPTER.validate_python(data)

    # --- ids for the trajectory -------------------------------------------

    def trajectory(self) -> dict[str, list[str]]:
        return {
            "messages_read": [str(m.id) for m in self.messages],
            "related_threads": [str(t.thread_id) for t in self.related_threads],
            "meetings": [str(m.meeting_id) for m in self.meetings],
            "decisions": [str(d.decision_id) for d in self.decisions],
            "style_samples": [str(s.message_id) for s in self.style_samples],
            "preferences": [str(p.decision_id) for p in self.preferences],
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
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select p.id, p.name, p.company
            from person_emails pe join people p on p.id = pe.person_id
            where pe.email = %s
            """,
            (email,),
        )
        row = cur.fetchone()
    if row is None:
        return Counterpart(email=email)
    return Counterpart(email=email, person_id=row["id"], name=row["name"], company=row["company"])


def _related_threads(
    conn: psycopg.Connection, thread_id: UUID, addr: str, as_of: datetime | None
) -> list[RelatedThread]:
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
                  where m2.thread_id = t.id and {_real_mail_sql("m2")} and {_involves_sql("m2")}
              )
            order by lm.sent_at desc nulls last, t.id
            limit {RELATED_THREADS}
            """,
            {"thread": thread_id, "addr": addr, "as_of": as_of},
        )
        return [
            RelatedThread(
                thread_id=r["id"],
                subject=r["subject"],
                last_message_at=r["sent_at"],
                last_direction=r["direction"],
                snippet=one_line(r["snippet"] or r["body_text"]),
            )
            for r in cur.fetchall()
        ]


def _meetings(conn: psycopg.Connection, addr: str, as_of: datetime | None) -> list[MeetingContext]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select id, title, meeting_at, left(coalesce(summary_md, ''), {SUMMARY_CHARS}) as summary
            from meetings
            where exists (
                      select 1 from unnest(coalesce(participant_emails, '{{}}')) p
                      where lower(trim(p)) = %(addr)s
                  )
              and (%(as_of)s::timestamptz is null or meeting_at <= %(as_of)s::timestamptz)
            order by meeting_at desc nulls last, id
            limit {MEETINGS}
            """,
            {"addr": addr, "as_of": as_of},
        )
        return [
            MeetingContext(
                meeting_id=r["id"],
                title=r["title"],
                meeting_at=r["meeting_at"],
                summary=r["summary"],
            )
            for r in cur.fetchall()
        ]


def _prior_decisions(
    conn: psycopg.Connection, addr: str, as_of: datetime | None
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
                  where m.thread_id = t.id and {_real_mail_sql("m")} and {_involves_sql("m")}
              )
            order by d.created_at desc, d.id
            limit {PRIOR_DECISIONS}
            """,
            {"addr": addr, "as_of": as_of},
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
        related_threads=_related_threads(conn, thread_id, addr, as_of) if addr else [],
        meetings=_meetings(conn, addr, as_of) if addr else [],
        decisions=_prior_decisions(conn, addr, as_of) if addr else [],
        style_samples=_style_samples(conn, as_of),
        preferences=prefs_mod.collect(conn, thread["email"], addr, as_of=as_of),
        as_of=as_of,
    )
