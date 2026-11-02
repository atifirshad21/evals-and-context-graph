"""Decisions as nodes of the context graph, derived read-only from the existing tables.

Nothing here writes. A decision node joins what the decision log knows (the draft, what the
human did with it, the trajectory) to what the entity graph knows (the opportunity the thread
was about) and to what happened afterwards (the outcome rows), and gives it a situation:

    decision -ON->          thread
    decision -ABOUT->       opportunity   (the thread's opportunity as of the decision)
    decision -USED->        thread, meeting, decision, user_fact   (from the trajectory)
    decision -RESULTED_IN-> outcome       (replied, rejected, meeting_booked, no_reply)

Everything is computed "as of" a time, so a later step can rank these nodes as precedents for
a draft without seeing the future:

- `decided_at` is when the decision really happened. For an inbox decision that is the
  decision's `created_at`; for a backfill decision it is the send time of the real reply
  (`decisions.created_at` only says when the backfill ran). It is the same moment outcomes are
  measured from (`relay.evals.outcomes._anchor_time`).
- The situation (counterpart group, opportunity, nudges, quiet days) reads only mail and graph
  edges at or before the decision. A backfill decision is read one second before its reply, as
  the replay does, so the reply being judged is not part of its own situation.
- With `as_of`, a backfill decision whose real reply cannot be found is left out (its time is
  unknown); without `as_of` it is anchored on the trigger message.
- With `as_of`, decisions after it are left out and only outcomes observed at or before it
  count; the 14-day rejection window never reaches past it.

The graph state is loaded in a fixed number of queries and read in Python with the same rules
as `relay.graph.link` (`opportunity_for_thread`, `opportunity_status`); a test pins the two
together. Per-node calls cost a round trip each over the Supabase pooler.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from relay.drafting.style import counterpart_group
from relay.evals.outcomes import _anchor_time, _counterparts, _user_addresses
from relay.graph import link
from relay.graph.store import Edge, Node
from relay.triage.closed import Closure, Mail, tail_outbound_in
from relay.triage.context import is_reaction_sql, normalize_email, not_draft_sql

REJECTION_WINDOW = timedelta(days=14)
NO_REPLY_KINDS = ("no_reply_7d", "no_reply_14d")


@dataclass(frozen=True)
class Situation:
    counterpart_group: str | None
    opportunity_open: bool | None  # None: the thread is not linked to an opportunity
    nudge_count: int  # the user's consecutive outbound messages at the tail, as of then
    quiet_days: float | None  # from the latest inbound message to the decision; None: none


@dataclass(frozen=True)
class Used:
    threads: tuple[UUID, ...] = ()
    meetings: tuple[UUID, ...] = ()
    decisions: tuple[UUID, ...] = ()
    user_facts: tuple[UUID, ...] = ()
    opportunity_id: UUID | None = None


@dataclass(frozen=True)
class Outcome:
    kind: str  # replied | rejected | meeting_booked | no_reply
    observed_at: datetime | None
    message_id: UUID | None = None
    # how a "rejected" was reached: "reply" (the counterpart's reply is a CLOSES message) or
    # "window" (the opportunity was closed within 14 days of the decision); None otherwise
    via: str | None = None


@dataclass(frozen=True)
class DecisionNode:
    decision_id: UUID
    draft_id: UUID
    thread_id: UUID
    account_email: str
    label: str
    source: str
    kind: str
    decided_at: datetime
    agent_draft: str
    final_body: str | None
    edit_category: str | None
    feedback: str | None
    opportunity_id: UUID | None
    opportunity_label: str | None
    org_label: str | None
    situation: Situation
    used: Used
    outcome: Outcome | None


def decision_edges(node: DecisionNode) -> list[tuple[str, str, str]]:
    """The node's edges as (rel, dst_kind, dst_id)."""
    edges = [("ON", "thread", str(node.thread_id))]
    if node.opportunity_id is not None:
        edges.append(("ABOUT", "opportunity", str(node.opportunity_id)))
    edges += [("USED", "thread", str(i)) for i in node.used.threads]
    edges += [("USED", "meeting", str(i)) for i in node.used.meetings]
    edges += [("USED", "decision", str(i)) for i in node.used.decisions]
    edges += [("USED", "user_fact", str(i)) for i in node.used.user_facts]
    if node.outcome is not None:
        edges.append(("RESULTED_IN", "outcome", node.outcome.kind))
    return edges


# --- trajectory ----------------------------------------------------------------------------


def _uuid(value: Any) -> UUID | None:
    try:
        return UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _uuids(value: Any) -> tuple[UUID, ...]:
    if not isinstance(value, list):
        return ()
    seen: dict[UUID, None] = {}
    for item in value:
        parsed = _uuid(item)
        if parsed is not None:
            seen[parsed] = None
    return tuple(seen)


def parse_used(trajectory: Any) -> Used:
    """The ids a draft used, from its trajectory. Older rows lack later keys and a value can
    be junk: what does not parse as an id is skipped."""
    if not isinstance(trajectory, dict):
        return Used()
    opportunity = trajectory.get("opportunity")
    return Used(
        threads=_uuids(trajectory.get("related_threads")),
        meetings=_uuids(trajectory.get("meetings")),
        # the decisions the draft read: its prior decisions with the counterpart, and the
        # ones it was shown as precedents
        decisions=_uuids(
            _as_list(trajectory.get("decisions")) + _as_list(trajectory.get("precedents"))
        ),
        user_facts=_uuids(trajectory.get("user_facts")),
        opportunity_id=(
            _uuid(opportunity[0]) if isinstance(opportunity, list) and opportunity else None
        ),
    )


# --- the graph, loaded once ------------------------------------------------------------------


def _latest_active(rows: list[Edge], as_of: datetime | None) -> list[Edge]:
    """`store.current_edges` over rows already in memory: edges that became valid after
    `as_of` are ignored, the latest row per edge wins, a retraction removes it."""
    best: dict[tuple, Edge] = {}
    for e in rows:
        if as_of is not None and e.valid_from > as_of:
            continue
        key = (e.src_kind, e.src_id, e.rel, e.dst_kind, e.dst_id)
        if key not in best or (e.created_at, e.id) > (best[key].created_at, best[key].id):
            best[key] = e
    return sorted(
        (e for e in best.values() if e.active), key=lambda e: (e.valid_from, e.created_at, e.id)
    )


@dataclass
class _OppRef:
    id: UUID
    label: str
    org_label: str | None


@dataclass
class _Graph:
    """ABOUT and CLOSES edges, nodes and the mail of every linked thread, read from the
    database in a handful of queries and answered as of any time without more."""

    nodes: dict[UUID, Node] = field(default_factory=dict)
    about_by_src: dict[UUID, list[Edge]] = field(default_factory=dict)
    about_by_dst: dict[UUID, list[Edge]] = field(default_factory=dict)
    closes_by_dst: dict[UUID, list[Edge]] = field(default_factory=dict)
    closes_by_src: dict[UUID, list[Edge]] = field(default_factory=dict)
    close_thread: dict[UUID, UUID] = field(default_factory=dict)  # CLOSES message -> thread
    mail: dict[UUID, list[dict[str, Any]]] = field(default_factory=dict)  # per thread

    @classmethod
    def load(cls, conn: psycopg.Connection, decided_threads: set[UUID]) -> _Graph:
        g = cls()
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("select id, kind, key, label, attrs from graph_nodes")
            g.nodes = {r["id"]: Node(**r) for r in cur.fetchall()}
            cur.execute(
                "select * from graph_edges where dst_kind = 'opportunity' and "
                "((rel = 'ABOUT' and src_kind = 'thread') "
                "or (rel = 'CLOSES' and src_kind = 'message'))"
            )
            edges = [Edge(**r) for r in cur.fetchall()]
        for e in edges:
            if e.rel == "ABOUT":
                g.about_by_src.setdefault(e.src_id, []).append(e)
                g.about_by_dst.setdefault(e.dst_id, []).append(e)
            else:
                g.closes_by_dst.setdefault(e.dst_id, []).append(e)
                g.closes_by_src.setdefault(e.src_id, []).append(e)
        if g.closes_by_src:
            g.close_thread = dict(
                conn.execute(
                    "select id, thread_id from messages where id = any(%s)",
                    (list(g.closes_by_src),),
                ).fetchall()
            )
        thread_ids = decided_threads | set(g.about_by_src)
        g.mail = _load_mail(conn, thread_ids)
        return g

    # -- the link.py reads, from memory --

    def opportunity_for_thread(self, thread_id: UUID, as_of: datetime | None) -> _OppRef | None:
        edges = _latest_active(self.about_by_src.get(thread_id, []), as_of)
        if not edges:
            return None
        node = self.nodes.get(max(edges, key=lambda e: (e.created_at, e.id)).dst_id)
        if node is None:
            return None
        org_id = _uuid((node.attrs or {}).get("org_id"))
        org = self.nodes.get(org_id) if org_id else None
        return _OppRef(node.id, node.label, org.label if org else None)

    def _threads(self, opportunity_id: UUID, as_of: datetime | None) -> list[UUID]:
        edges = _latest_active(self.about_by_dst.get(opportunity_id, []), as_of)
        return [e.src_id for e in edges]

    def _own_status(self, opportunity_id: UUID, as_of: datetime | None) -> link.OppStatus:
        closing = _latest_active(self.closes_by_dst.get(opportunity_id, []), as_of)
        if not closing:
            return link.OppStatus(open=True)
        last = max(closing, key=lambda e: (e.valid_from, e.created_at, e.id))
        reopened = any(
            m["direction"] == "inbound"
            and m["sent_at"] is not None
            and m["sent_at"] > last.valid_from
            and (as_of is None or m["sent_at"] <= as_of)
            for t in self._threads(opportunity_id, as_of)
            for m in self.mail.get(t, [])
        )
        if reopened:
            return link.OppStatus(open=True, reopened=True)
        via = self.close_thread.get(last.src_id)
        closure = Closure(
            message_id=last.src_id, sent_at=last.valid_from, matched=last.evidence or "",
            via_thread_id=via,
        )  # fmt: skip
        return link.OppStatus(open=False, closed_by=closure, closed_via_thread_id=via)

    def status(self, opportunity_id: UUID, as_of: datetime | None) -> link.OppStatus:
        own = self._own_status(opportunity_id, as_of)
        if own.closed_by is not None:
            return own
        node = self.nodes.get(opportunity_id)
        general_key = link.general_application_key(node.key) if node else None
        general = next(
            (n for n in self.nodes.values() if n.kind == "opportunity" and n.key == general_key),
            None,
        )
        if general is None:
            return own
        umbrella = self._own_status(general.id, as_of)
        if umbrella.closed_by is None:
            return own
        sent = [
            m["sent_at"]
            for t in self._threads(opportunity_id, as_of)
            for m in self.mail.get(t, [])
            if m["sent_at"] is not None and (as_of is None or m["sent_at"] <= as_of)
        ]
        if sent and max(sent) > umbrella.closed_by.sent_at:
            return own
        return umbrella

    def closing_messages(self, as_of: datetime | None) -> set[UUID]:
        """Messages that are the source of an active CLOSES edge as of `as_of`."""
        return {src for src, rows in self.closes_by_src.items() if _latest_active(rows, as_of)}


def _load_mail(conn: psycopg.Connection, thread_ids: set[UUID]) -> dict[UUID, list[dict[str, Any]]]:
    """Every real (non-draft) message of the threads, oldest first; reactions are flagged."""
    if not thread_ids:
        return {}
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select m.id, m.thread_id, m.direction, m.from_email, m.to_emails, m.cc_emails,
                   m.sent_at, {is_reaction_sql("m")} as is_reaction
            from messages m
            where m.thread_id = any(%s) and {not_draft_sql("m")}
            order by m.sent_at asc nulls last, m.id
            """,
            (list(thread_ids),),
        )
        out: dict[UUID, list[dict[str, Any]]] = {}
        for row in cur.fetchall():
            out.setdefault(row["thread_id"], []).append(row)
    return out


# --- situation and outcome -------------------------------------------------------------------


def _pick_counterpart(messages: list[dict[str, Any]], user_addrs: set[str]) -> list[str]:
    """Counterpart addresses, the one that appears most in the thread first."""
    counts: Counter[str] = Counter()
    last_seen: dict[str, int] = {}
    for i, m in enumerate(messages):
        if m["direction"] == "outbound":
            addrs = [normalize_email(a) for a in (m["to_emails"] or [])]
        else:
            addrs = [normalize_email(m["from_email"])]
        for a in addrs:
            if a and a not in user_addrs:
                counts[a] += 1
                last_seen[a] = i
    first = sorted(counts, key=lambda a: (counts[a], last_seen[a]), reverse=True)
    rest = sorted(_counterparts(messages, user_addrs) - set(first))
    return first + rest


def _situation(
    conn: psycopg.Connection,
    graph: _Graph,
    row: dict[str, Any],
    decided_at: datetime,
    cutoff: datetime,
    user_addrs: set[str],
    group_cache: dict[tuple, str | None],
) -> tuple[Situation, _OppRef | None]:
    real = [
        m
        for m in graph.mail.get(row["thread_id"], [])
        if not m["is_reaction"] and m["sent_at"] is not None and m["sent_at"] <= cutoff
    ]
    emails = tuple(_pick_counterpart(real, user_addrs))
    key = (row["account_email"], emails)
    if key not in group_cache:
        group_cache[key] = counterpart_group(conn, row["account_email"], list(emails))
    inbound = [m["sent_at"] for m in real if m["direction"] == "inbound"]
    opportunity = graph.opportunity_for_thread(row["thread_id"], cutoff)
    return (
        Situation(
            counterpart_group=group_cache[key],
            opportunity_open=(
                graph.status(opportunity.id, cutoff).open if opportunity is not None else None
            ),
            nudge_count=tail_outbound_in(
                Mail(m["id"], m["direction"], m["sent_at"], None) for m in real
            ),
            quiet_days=((decided_at - max(inbound)).total_seconds() / 86400 if inbound else None),
        ),
        opportunity,
    )


def _resolve_outcome(
    rows: list[dict[str, Any]],
    *,
    label: str,
    decided_at: datetime,
    opportunity: _OppRef | None,
    opportunity_open: bool | None,
    graph: _Graph,
    closing: set[UUID],
    as_of: datetime | None,
    now: datetime,
) -> Outcome | None:
    """meeting_booked > rejected > replied > no_reply, from outcome rows observed by `as_of`."""
    known = [
        r
        for r in rows
        if r["observed_at"] is not None and (as_of is None or r["observed_at"] <= as_of)
    ]
    rows = sorted(known, key=lambda r: (r["observed_at"], str(r["id"])))

    def of_kind(*kinds: str) -> list[dict[str, Any]]:
        return [r for r in rows if r["kind"] in kinds]

    def message_id(r: dict[str, Any]) -> UUID | None:
        evidence = r["evidence"]
        return _uuid(evidence.get("message_id")) if isinstance(evidence, dict) else None

    if booked := of_kind("meeting_booked"):
        return Outcome("meeting_booked", booked[0]["observed_at"], message_id(booked[0]))
    for r in of_kind("replied"):
        mid = message_id(r)
        if mid is not None and mid in closing:
            return Outcome("rejected", r["observed_at"], mid, via="reply")
    if label != "ignore" and opportunity is not None and opportunity_open:
        end = min(decided_at + REJECTION_WINDOW, as_of or now)
        status = graph.status(opportunity.id, end)
        if status.closed_by is not None:
            return Outcome(
                "rejected", status.closed_by.sent_at, status.closed_by.message_id, via="window"
            )
    if replied := of_kind("replied"):
        return Outcome("replied", replied[0]["observed_at"], message_id(replied[0]))
    if silent := of_kind(*NO_REPLY_KINDS):
        return Outcome("no_reply", silent[0]["observed_at"])
    return None


# --- the entry point -------------------------------------------------------------------------


def decision_nodes(
    conn: psycopg.Connection,
    *,
    as_of: datetime | None = None,
    account_email: str | None = None,
    limit: int | None = None,
    now: datetime | None = None,
) -> list[DecisionNode]:
    """Every decision (newest first) as a node. With `as_of`, only decisions made at or before
    it, and only outcomes observed by it. Reads only; a constant number of queries plus one
    per distinct counterpart group lookup."""
    now = now or datetime.now(UTC)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select d.id as decision_id, d.draft_id, d.label, d.source, d.final_body,
                   d.edit_category, d.feedback, d.created_at as decision_created_at,
                   dr.thread_id, dr.trigger_message_id, dr.kind, dr.body as draft_body,
                   dr.trajectory, a.email as account_email, tm.sent_at as trigger_sent_at
            from decisions d
            join drafts dr on dr.id = d.draft_id
            join threads t on t.id = dr.thread_id
            join accounts a on a.id = t.account_id
            left join messages tm on tm.id = dr.trigger_message_id
            where (%(account)s::text is null or lower(a.email) = lower(%(account)s::text))
            order by d.created_at, d.id
            """,
            {"account": account_email},
        )
        rows = cur.fetchall()
    if not rows:
        return []

    user_addrs = _user_addresses(conn)
    graph = _Graph.load(conn, {r["thread_id"] for r in rows})

    # when each decision really happened, then which ones are in view
    dated: list[tuple[dict[str, Any], datetime]] = []
    for row in rows:
        messages = [m for m in graph.mail.get(row["thread_id"], []) if not m["is_reaction"]]
        decided_at = _anchor_time(conn, row, messages, user_addrs)
        if decided_at is None:
            if as_of is not None:
                # backfill without a findable reply: when it happened is unknown, so it cannot
                # be shown to be before `as_of`
                continue
            # no cut-off to respect: the trigger is a safe anchor
            decided_at = row["trigger_sent_at"] or row["decision_created_at"]
        if as_of is None or decided_at <= as_of:
            dated.append((row, decided_at))
    dated.sort(key=lambda p: (p[1], str(p[0]["decision_id"])), reverse=True)
    if limit is not None:
        dated = dated[:limit]

    outcome_rows: dict[UUID, list[dict[str, Any]]] = {}
    if dated:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "select id, draft_id, kind, observed_at, evidence from outcomes "
                "where draft_id = any(%s)",
                ([r["draft_id"] for r, _ in dated],),
            )
            for o in cur.fetchall():
                outcome_rows.setdefault(o["draft_id"], []).append(o)
    closing = graph.closing_messages(as_of)

    group_cache: dict[tuple, str | None] = {}
    nodes: list[DecisionNode] = []
    for row, decided_at in dated:
        # a backfill decision is read just before its real reply (the replay's cut-off)
        cutoff = decided_at - timedelta(seconds=1) if row["source"] == "backfill" else decided_at
        situation, opportunity = _situation(
            conn, graph, row, decided_at, cutoff, user_addrs, group_cache
        )
        outcome = _resolve_outcome(
            outcome_rows.get(row["draft_id"], []),
            label=row["label"],
            decided_at=decided_at,
            opportunity=opportunity,
            opportunity_open=situation.opportunity_open,
            graph=graph,
            closing=closing,
            as_of=as_of,
            now=now,
        )
        nodes.append(
            DecisionNode(
                decision_id=row["decision_id"],
                draft_id=row["draft_id"],
                thread_id=row["thread_id"],
                account_email=row["account_email"],
                label=row["label"],
                source=row["source"],
                kind=row["kind"],
                decided_at=decided_at,
                agent_draft=row["draft_body"],
                final_body=row["final_body"],
                edit_category=row["edit_category"],
                feedback=row["feedback"],
                opportunity_id=opportunity.id if opportunity else None,
                opportunity_label=opportunity.label if opportunity else None,
                org_label=opportunity.org_label if opportunity else None,
                situation=situation,
                used=parse_used(row["trajectory"]),
                outcome=outcome,
            )
        )
    return nodes


def timed_decision_nodes(
    conn: psycopg.Connection, **kwargs: Any
) -> tuple[list[DecisionNode], float]:
    """`decision_nodes` and the seconds it took."""
    start = time.perf_counter()
    nodes = decision_nodes(conn, **kwargs)
    return nodes, time.perf_counter() - start
