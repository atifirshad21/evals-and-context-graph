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
from relay.drafting import style as style_mod
from relay.drafting.facts import Fact, current_facts
from relay.drafting.precedents import Precedent, precedents_for
from relay.drafting.quoting import strip_quoted
from relay.models import DraftKind, Message
from relay.people.resolve import person_addresses, resolve_person
from relay.triage.closed import Closure, closure_in, mail_of, nudges_sent, tail_outbound_in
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
SUMMARY_CHARS = 1_500
EXEMPLARS = 6
EXEMPLAR_CHARS = 700
EXEMPLAR_SNIPPET_CHARS = 200
EXEMPLAR_PAIR_CHARS = 300
TO_COUNTERPART_MAX = 3
SIMILAR_INBOUND_MAX = 2
BEFORE_AFTER_MAX = 1
SIMILAR_REPLY_DAYS = 14
SIMILAR_CANDIDATES = 40
TRIGGER_TEXT_CHARS = 300
RELATED_MESSAGES = 3  # messages shown per related thread
RELATED_MESSAGE_CHARS = 600
SNIPPET_CHARS = 160
ALREADY_SAID_MAX = 3  # the user's own earlier messages in the thread shown as "already said"
ALREADY_SAID_CHARS = 900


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
class Exemplar:
    """One piece of the user's own writing shown to the drafter as a voice reference.

    kind: `to_counterpart` (mail to this person), `similar_inbound` (the user's reply to
    earlier mail like the trigger; `prompt_snippet` is that mail) or `before_after` (an
    agent draft and what the user sent instead; `draft` and `final`; `text` = `final`).
    `source_id` is the user's message id, or the draft id for `before_after`.
    """

    kind: str
    text: str
    counterpart: str | None
    sent_at: datetime | None
    source_id: UUID
    prompt_snippet: str | None = None
    draft: str | None = None
    final: str | None = None

    def __getitem__(self, key: str) -> Any:  # dict-style access: exemplar["kind"]
        return getattr(self, key)


@dataclass
class AlreadySaid:
    """One of the user's own earlier messages in this thread: it has reached the counterpart,
    so the draft must not restate it. `tag` is `said-1` for the newest."""

    tag: str
    message_id: UUID | None
    sent_at: datetime | None
    text: str  # the user's own words (quoted history stripped), ALREADY_SAID_CHARS at most


@dataclass
class FollowupContext:
    """What a follow-up nudge needs to know about the silence: the user's own message that
    nobody answered, how long ago it was sent, how many nudges already went out after the
    original, and the counterpart's rejection when the thread holds one."""

    unanswered_tag: str  # msg-K, K the message's 1-based position in the bundle's messages
    unanswered_id: UUID | None
    unanswered_at: datetime | None
    days_silent: int
    nudges_sent: int
    closure: Closure | None = None


@dataclass
class SiblingContext:
    """Another thread about the same opportunity (see `OpportunityContext`)."""

    thread_id: UUID
    subject: str | None
    account_email: str
    last_message_at: datetime | None
    last_direction: str | None


@dataclass
class OpportunityContext:
    """The opportunity the thread belongs to: every thread about the same application or
    relationship, across both mailboxes, and whether a rejection has closed it."""

    opportunity_id: UUID
    label: str  # the role, or "General application" / "General conversation"
    org: str
    kind: str  # "application" or "conversation"
    role: str | None = None
    closed: bool = False
    closed_at: datetime | None = None
    closed_phrase: str | None = None
    closed_in_subject: str | None = None  # the thread the rejection came in
    closed_via_thread_id: UUID | None = None
    siblings: list[SiblingContext] = field(default_factory=list)  # this thread excluded

    def status_text(self) -> str:
        if not self.closed:
            return "open"
        return f'closed on {_date(self.closed_at)}: "{self.closed_phrase or ""}"'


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
    style_samples: list[Exemplar] = field(default_factory=list)  # the exemplars (kept name)
    preferences: list[prefs_mod.Preference] = field(default_factory=list)
    as_of: datetime | None = None
    person_page: str | None = None  # the counterpart's memory page as of `as_of`
    person_memory_version: int | None = None
    style_profile: str | None = None  # the mailbox's style profile as of `as_of`; None: default
    style_profile_version: int | None = None
    style_group: str | None = None  # relationship group of the counterpart (None: unknown)
    # what the user has told us about themselves, in force as of `as_of` (drafting.facts)
    user_facts: list[Fact] = field(default_factory=list)
    # the user's own earlier messages in this thread, newest first (see `already_said_from`)
    already_said: list[AlreadySaid] = field(default_factory=list)
    # only for kind followup: the unanswered message and the nudges already sent
    followup: FollowupContext | None = None
    # the graph's opportunity this thread is about, with its sibling threads (None: not linked)
    opportunity: OpportunityContext | None = None
    # past decisions in a similar situation, best first, with what happened next
    # (drafting.precedents); empty when none are related or the lookup was off
    precedents: list[Precedent] = field(default_factory=list)

    # --- graph state (plain JSON-able data, so any checkpointer can store it) --

    def to_state(self) -> dict:
        return _ADAPTER.dump_python(self, mode="json")

    @classmethod
    def from_state(cls, data: dict) -> ContextBundle:
        return _ADAPTER.validate_python(data)

    # --- ids for the trajectory -------------------------------------------

    def trajectory(self) -> dict[str, Any]:
        """Ids read; `meeting_facts` lists "meeting id:fact count" for each meeting;
        `person_memory_version` is the counterpart's page version used (None: no page);
        `exemplars` are the source ids of the voice exemplars; `style_profile_version` is the
        stored style profile used (None: the built-in default); `precedents` are the decision
        ids shown as precedents."""
        return {
            "messages_read": [str(m.id) for m in self.messages],
            "related_threads": [str(t.thread_id) for t in self.related_threads],
            "meetings": [str(m.meeting_id) for m in self.meetings],
            "meeting_facts": [f"{m.meeting_id}:{len(m.facts)}" for m in self.meetings],
            "decisions": [str(d.decision_id) for d in self.decisions],
            "exemplars": [str(s.source_id) for s in self.style_samples],
            "preferences": [str(p.decision_id) for p in self.preferences],
            "person_memory_version": self.person_memory_version,
            "style_profile_version": self.style_profile_version,
            "user_facts": [str(f.id) for f in self.user_facts],
            "already_said": [str(a.message_id) for a in self.already_said if a.message_id],
            "precedents": [str(p.decision_id) for p in self.precedents],
            # the opportunity id, then the ids of its other threads (empty: not linked)
            "opportunity": (
                [
                    str(self.opportunity.opportunity_id),
                    *(str(t.thread_id) for t in self.opportunity.siblings),
                ]
                if self.opportunity
                else []
            ),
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
        if self.opportunity:
            o = self.opportunity
            out.append(("opp-1", f"opportunity {o.label} at {o.org} ({o.status_text()})"))
        for p in self.precedents:
            out.append(
                (p.tag, f"precedent {_date(p.decided_at)}: {p.situation_text}; {p.outcome_text}")
            )
        if self.person_page:
            out.append(
                ("person-1", f"memory page about {self.counterpart.name or 'the counterpart'}")
            )
        for i, f in enumerate(self.user_facts, 1):
            out.append((f"fact-{i}", f"the user's {f.key.replace('_', ' ')}: {f.value}"))
        for i, m in enumerate(self.messages, 1):
            who = "user" if m.direction == "outbound" else (m.from_email or "unknown")
            text = one_line(m.snippet or m.body_text, 80)
            out.append((f"msg-{i}", f"{_date(m.sent_at)} {who}: {text}"))
        for a in self.already_said:
            out.append((a.tag, f"{_date(a.sent_at)} user (already sent): {one_line(a.text, 80)}"))
        for i, t in enumerate(self.related_threads, 1):
            out.append((f"thread-{i}", f"{_date(t.last_message_at)} {t.subject or '(no subject)'}"))
        for i, mt in enumerate(self.meetings, 1):
            out.append((f"meeting-{i}", f"{_date(mt.meeting_at)} {mt.title or '(untitled)'}"))
        for i, d in enumerate(self.decisions, 1):
            out.append((f"decision-{i}", f"{d.label} on '{d.subject or '(no subject)'}'"))
        for i, s in enumerate(self.style_samples, 1):
            out.append((f"style-{i}", f"user's {s.kind} exemplar {_date(s.sent_at)}"))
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


def already_said_from(messages: list[Message]) -> list[AlreadySaid]:
    """The user's own outbound messages in `messages` (reactions already excluded), quoted
    history stripped, empty ones skipped: newest first, at most ALREADY_SAID_MAX, tagged
    `said-1` (newest) onward."""
    found: list[AlreadySaid] = []
    for m in sorted(
        (m for m in messages if m.direction == "outbound"),
        key=lambda m: m.sent_at or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    ):
        if is_reaction_body(m.body_text):
            continue
        text = strip_quoted(m.body_text or "")[:ALREADY_SAID_CHARS].strip()
        if not text:
            continue
        found.append(
            AlreadySaid(tag=f"said-{len(found) + 1}", message_id=m.id, sent_at=m.sent_at, text=text)
        )
        if len(found) == ALREADY_SAID_MAX:
            break
    return found


def followup_context(messages: list[Message], now: datetime) -> FollowupContext | None:
    """The nudge framing for a thread whose last word is the user's own: None when the user
    wrote nothing. Days silent are counted from the unanswered message to `now`."""
    index = next(
        (i for i in range(len(messages), 0, -1) if messages[i - 1].direction == "outbound"), None
    )
    if index is None:
        return None
    last = messages[index - 1]
    mail = mail_of(messages)
    days = max(0, (now - last.sent_at).days) if last.sent_at else 0
    return FollowupContext(
        unanswered_tag=f"msg-{index}",
        unanswered_id=last.id,
        unanswered_at=last.sent_at,
        days_silent=days,
        nudges_sent=nudges_sent(tail_outbound_in(mail)),
        closure=closure_in(mail),
    )


def opportunity_context(
    conn: psycopg.Connection, thread_id: UUID, as_of: datetime | None
) -> OpportunityContext | None:
    """The thread's opportunity from the graph as of `as_of`, with its status and sibling
    threads; None when the thread is not linked."""
    # imported here: the graph package imports this module's dependencies
    from relay.graph.link import opportunity_for_thread, opportunity_status, sibling_threads

    opp = opportunity_for_thread(conn, thread_id, as_of=as_of)
    if opp is None:
        return None
    status = opportunity_status(conn, opp.id, as_of=as_of)
    closure = status.closed_by
    subject = None
    if status.closed_via_thread_id is not None:
        row = conn.execute(
            "select subject from threads where id = %s", (status.closed_via_thread_id,)
        ).fetchone()
        subject = row[0] if row else None
    return OpportunityContext(
        opportunity_id=opp.id,
        label=opp.label,
        org=opp.org_label or "unknown",
        kind=opp.kind,
        role=opp.role,
        closed=closure is not None,
        closed_at=closure.sent_at if closure else None,
        closed_phrase=closure.matched if closure else None,
        closed_in_subject=subject,
        closed_via_thread_id=status.closed_via_thread_id if closure else None,
        siblings=[
            SiblingContext(
                s.thread_id, s.subject, s.account_email, s.last_message_at, s.last_direction
            )  # fmt: skip
            for s in sibling_threads(conn, thread_id, as_of=as_of)
        ],
    )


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


def _top_keywords(text: str | None, n: int = 3) -> list[str]:
    """The n most frequent keyword tokens (longer wins ties), for the ILIKE fallback."""
    keep = keyword_tokens(text)
    counts = Counter(t for t in _TOKEN_RE.findall((text or "").lower()) if t in keep)
    return sorted(counts, key=lambda t: (-counts[t], -len(t), t))[:n]


def _first_reply_sql(trigger: str, reply: str) -> str:
    """Lateral subquery: the user's first real outbound reply to message `trigger` in its
    thread within SIMILAR_REPLY_DAYS, no inbound in between and not after %(as_of)s."""
    return f"""
        join lateral (
            select o2.id, o2.sent_at, o2.body_text
            from messages o2
            where o2.thread_id = {trigger}.thread_id
              and o2.direction = 'outbound'
              and {not_draft_sql("o2")} and {not_reaction_sql("o2")}
              and o2.sent_at > {trigger}.sent_at
              and o2.sent_at <= {trigger}.sent_at + make_interval(days => {SIMILAR_REPLY_DAYS})
              and (%(as_of)s::timestamptz is null or o2.sent_at <= %(as_of)s::timestamptz)
              and not exists (
                  select 1 from messages i2
                  where i2.thread_id = {trigger}.thread_id and i2.direction = 'inbound'
                    and i2.sent_at > {trigger}.sent_at and i2.sent_at < o2.sent_at
              )
            order by o2.sent_at, o2.id
            limit 1
        ) {reply} on true"""


_NOT_THREAD_SQL = "(%(thread)s::uuid is null or {alias}.thread_id <> %(thread)s::uuid)"


def _similar_cases(
    conn: psycopg.Connection,
    *,
    select_sql: str,
    from_sql: str,
    where_sql: str,
    order_sql: str,
    params: dict[str, Any],
    query: str,
) -> list[dict]:
    """Rows from the query ranked by similarity to `query`: Postgres full-text search over
    subject + body first; when nothing matches, ILIKE on the top three keywords of `query`
    (rows containing the most of them first). `order_sql` breaks ties, newest first."""
    body = params["_body"]
    params = {k: v for k, v in params.items() if k != "_body"}
    # The candidates are gathered first, by their cheap joins and filters, and only then
    # vectorised: without the materialised CTE the planner computed to_tsvector over every
    # stored body (up to 20K chars each) before applying the join, 15 s per call on a
    # 7K-message table and a dropped pooler connection under load.
    cand = f"""
        with cand as materialized (
            select {select_sql},
                   coalesce(t.subject, '') as _subj, coalesce({body}, '') as _body,
                   row_number() over (order by {order_sql}) as _ord
            {from_sql}
            where {where_sql}
        )
    """
    doc = "to_tsvector('english', cand._subj || ' ' || cand._body)"
    with conn.cursor(row_factory=dict_row) as cur:
        if query.strip():
            cur.execute(
                f"""
                {cand}
                select cand.*, ts_rank({doc}, q.q) as score
                from cand, plainto_tsquery('english', %(query)s) as q(q)
                where {doc} @@ q.q
                order by score desc, cand._ord
                limit {SIMILAR_CANDIDATES}
                """,
                {**params, "query": query},
            )
            rows = cur.fetchall()
            if rows:
                return rows
        words = _top_keywords(query)
        if not words:
            return []
        cur.execute(
            f"""
            select {select_sql}, 0::float as score
            {from_sql}
            where {where_sql}
              and (coalesce(t.subject, '') || ' ' || coalesce({body}, '')) ilike any(%(pats)s)
            order by {order_sql}
            limit {SIMILAR_CANDIDATES}
            """,
            {**params, "pats": [f"%{w}%" for w in words]},
        )
        rows = cur.fetchall()
    for r in rows:
        hay = f"{r.get('subject') or ''} {r.get('match_body') or ''}".lower()
        r["score"] = float(sum(w in hay for w in words))
    rows.sort(key=lambda r: -r["score"])  # stable: newest first among equals
    return rows


def _to_counterpart(
    conn: psycopg.Connection,
    addrs: list[str],
    as_of: datetime | None,
    exclude_thread_id: UUID | None,
    limit: int,
) -> list[Exemplar]:
    if not addrs:
        return []
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select m.id, m.sent_at, m.body_text, m.to_emails, m.cc_emails
            from messages m
            where m.direction = 'outbound' and {_real_mail_sql("m")}
              and {_involves_any_sql("m")}
              and {_NOT_THREAD_SQL.format(alias="m")}
              and btrim(coalesce(m.body_text, '')) <> ''
            order by m.sent_at desc nulls last, m.id
            limit {limit * 5}
            """,
            {"addrs": addrs, "as_of": as_of, "thread": exclude_thread_id},
        )
        rows = cur.fetchall()
    out: list[Exemplar] = []
    for r in rows:
        text = strip_quoted(r["body_text"])[:EXEMPLAR_CHARS]
        if not text:
            continue
        recipients = [normalize_email(a) for a in (r["to_emails"] or []) + (r["cc_emails"] or [])]
        out.append(
            Exemplar(
                kind="to_counterpart",
                text=text,
                counterpart=next((a for a in recipients if a in addrs), addrs[0]),
                sent_at=r["sent_at"],
                source_id=r["id"],
            )
        )
        if len(out) == limit:
            break
    return out


def _similar_inbound(
    conn: psycopg.Connection,
    query: str,
    as_of: datetime | None,
    exclude_thread_id: UUID | None,
    skip: set[UUID],
    limit: int,
) -> list[Exemplar]:
    rows = _similar_cases(
        conn,
        select_sql=(
            "i.from_email, i.snippet, i.body_text as match_body, t.subject, "
            "o.id as reply_id, o.sent_at as reply_at, o.body_text as reply_body"
        ),
        from_sql=(
            "from messages i join threads t on t.id = i.thread_id " + _first_reply_sql("i", "o")
        ),
        where_sql=(
            f"i.direction = 'inbound' and {_real_mail_sql('i')} "
            f"and {_NOT_THREAD_SQL.format(alias='i')}"
        ),
        order_sql="o.sent_at desc, o.id",
        params={"as_of": as_of, "thread": exclude_thread_id, "_body": "i.body_text"},
        query=query,
    )
    out: list[Exemplar] = []
    for r in rows:
        if r["reply_id"] in skip:
            continue
        text = strip_quoted(r["reply_body"] or "")[:EXEMPLAR_CHARS]
        if not text:
            continue
        skip.add(r["reply_id"])
        out.append(
            Exemplar(
                kind="similar_inbound",
                text=text,
                counterpart=normalize_email(r["from_email"]),
                sent_at=r["reply_at"],
                source_id=r["reply_id"],
                prompt_snippet=one_line(
                    strip_quoted(r["match_body"] or r["snippet"] or ""), EXEMPLAR_SNIPPET_CHARS
                ),
            )
        )
        if len(out) == limit:
            break
    return out


def _before_after(
    conn: psycopg.Connection,
    addrs: list[str],
    query: str,
    as_of: datetime | None,
    exclude_thread_id: UUID | None,
    limit: int,
) -> list[Exemplar]:
    """Backfill triples where the user changed the agent's draft: same counterpart first,
    else the most similar trigger. Only triples whose real reply predates `as_of`, so a
    replay never sees the answer to the case it is replaying."""
    select_sql = (
        "dr.id as draft_id, dr.body as draft_body, d.final_body, t.subject, m.from_email, "
        "m.body_text as match_body, o.sent_at as reply_at"
    )
    from_sql = (
        "from decisions d join drafts dr on dr.id = d.draft_id "
        "join messages m on m.id = dr.trigger_message_id "
        "join threads t on t.id = dr.thread_id " + _first_reply_sql("m", "o")
    )
    where_sql = (
        "d.source = 'backfill' and d.label = 'edit' and btrim(coalesce(d.final_body, '')) <> '' "
        f"and d.final_body <> dr.body and {_real_mail_sql('m')} "
        f"and {_NOT_THREAD_SQL.format(alias='m')}"
    )
    params: dict[str, Any] = {"as_of": as_of, "thread": exclude_thread_id}
    rows: list[dict] = []
    if addrs:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"""
                select {select_sql} {from_sql}
                where {where_sql} and {_addr_expr("m.from_email")} = any(%(addrs)s)
                order by o.sent_at desc, dr.id
                limit {limit}
                """,
                {**params, "addrs": addrs},
            )
            rows = cur.fetchall()
    if len(rows) < limit:
        rows += _similar_cases(
            conn,
            select_sql=select_sql,
            from_sql=from_sql,
            where_sql=where_sql,
            order_sql="o.sent_at desc, dr.id",
            params={**params, "_body": "m.body_text"},
            query=query,
        )
    out: list[Exemplar] = []
    seen: set[UUID] = set()
    for r in rows:
        if r["draft_id"] in seen:
            continue
        seen.add(r["draft_id"])
        final = (r["final_body"] or "").strip()[:EXEMPLAR_PAIR_CHARS]
        out.append(
            Exemplar(
                kind="before_after",
                text=final,
                counterpart=normalize_email(r["from_email"]),
                sent_at=r["reply_at"],
                source_id=r["draft_id"],
                draft=(r["draft_body"] or "").strip()[:EXEMPLAR_PAIR_CHARS],
                final=final,
            )
        )
        if len(out) == limit:
            break
    return out


def exemplars(
    conn: psycopg.Connection,
    *,
    account_email: str,
    counterpart_addresses: list[str],
    trigger_text: str,
    as_of: datetime | None,
    limit: int = EXEMPLARS,
    exclude_thread_id: UUID | None = None,
) -> list[Exemplar]:
    """Up to `limit` examples of how the user writes, in priority order, deduplicated, none
    after `as_of`:

    1. `to_counterpart`: the user's past mail to any address of the counterpart (up to 3).
    2. `similar_inbound`: the user's replies to earlier inbound mail similar to the trigger
       (full-text search over subject + body, ILIKE on the top keywords when nothing
       matches; replied to within 14 days) with the inbound snippet attached (up to 2).
    3. `before_after`: a backfill case where the user edited the agent's draft (up to 1).

    Texts are the user's own words with quoted history stripped. `exclude_thread_id` leaves
    out the thread being drafted (already in the prompt). `account_email` is accepted for
    the caller's symmetry with the style profile but is not a filter: the user's voice is
    shared across both mailboxes.
    """
    addrs = sorted({a for a in (normalize_email(x) for x in counterpart_addresses) if a})
    query = " ".join((trigger_text or "").split())
    out: list[Exemplar] = []
    seen: set[UUID] = set()

    def add(found: list[Exemplar]) -> None:
        for e in found:
            if e.source_id not in seen and len(out) < limit:
                seen.add(e.source_id)
                out.append(e)

    add(_to_counterpart(conn, addrs, as_of, exclude_thread_id, TO_COUNTERPART_MAX))
    add(_similar_inbound(conn, query, as_of, exclude_thread_id, set(seen), SIMILAR_INBOUND_MAX))
    add(_before_after(conn, addrs, query, as_of, exclude_thread_id, BEFORE_AFTER_MAX))
    return out


def _latest_inbound_text(messages: list[Message]) -> str:
    last = next((m for m in reversed(messages) if m.direction == "inbound"), None)
    return (last.body_text or last.snippet or "") if last else ""


def gather(
    conn: psycopg.Connection,
    thread_id: UUID,
    *,
    as_of: datetime | None = None,
    kind: DraftKind = "reply",
    precedents: bool = True,
) -> ContextBundle:
    """Everything the drafter may use for `thread_id` as known at `as_of`. `precedents=False`
    leaves the precedent lookup out (the A/B switch of the replay)."""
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
    trigger = (
        f"{thread['subject'] or ''}\n"
        f"{strip_quoted(_latest_inbound_text(messages))[:TRIGGER_TEXT_CHARS]}"
    )
    style_version, style_md = style_mod.latest_style_profile(
        conn, thread["email"], as_of=as_of
    ) or (None, None)
    style_group = style_mod.counterpart_group(
        conn, thread["email"], [addr, *(a for a in addresses if a != addr)] if addr else []
    )
    opportunity = opportunity_context(conn, thread_id, as_of)
    followup = (
        followup_context(messages, as_of or datetime.now(UTC)) if kind == "followup" else None
    )
    if (
        followup is not None
        and followup.closure is None
        and opportunity is not None
        and opportunity.closed
        and opportunity.closed_via_thread_id not in (None, thread_id)
    ):
        # a rejection in a sibling thread closes this follow-up too
        followup.closure = Closure(
            message_id=None,
            sent_at=opportunity.closed_at,
            matched=opportunity.closed_phrase or "",
            via_thread_id=opportunity.closed_via_thread_id,
        )
    found = (
        precedents_for(
            conn,
            thread_id,
            as_of=as_of,
            kind=kind,
            counterpart_group=style_group,
            opportunity_id=opportunity.opportunity_id if opportunity else None,
            org_label=(opportunity.org if opportunity and opportunity.org != "unknown" else None),
            opportunity_open=(not opportunity.closed) if opportunity else None,
            trigger_text=trigger,
        )
        if precedents
        else []
    )
    shown = {p.draft_id for p in found}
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
        # a before/after pair is a draft; one shown as a precedent is not shown twice
        style_samples=[
            e
            for e in exemplars(
                conn,
                account_email=thread["email"],
                counterpart_addresses=addresses,
                trigger_text=trigger,
                as_of=as_of,
                exclude_thread_id=thread_id,
            )
            if not (e.kind == "before_after" and e.source_id in shown)
        ],
        preferences=prefs_mod.collect(conn, thread["email"], addr, as_of=as_of),
        as_of=as_of,
        person_page=page.page_md if page else None,
        person_memory_version=page.version if page else None,
        style_profile=style_md,
        style_profile_version=style_version,
        style_group=style_group,
        user_facts=current_facts(conn, thread["email"], as_of=as_of),
        already_said=already_said_from(messages),
        followup=followup,
        opportunity=opportunity,
        precedents=found,
    )
