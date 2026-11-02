"""Precedents: past decisions in a situation like this one, for the drafter.

A precedent is one decision the user already made (accept, edit or respond) on a thread about
the same opportunity, the same company, or a similar situation, with what the agent drafted
there, what the user sent instead, why, and what happened next. The drafter sees up to three
in a `<precedents>` block (draft-v11). They are other threads' email: the drafter may learn
from how the user handled the situation and how it went, never copy the words or the facts.

Everything is derived read-only from `relay.graph.decisions.decision_nodes`. Nothing here
writes.

No peeking at the future: `precedents_for` asks `decision_nodes` for the state as of the same
instant the draft's context is gathered. A decision made after it never appears, and an
outcome observed after it reads as "not known yet". The thread being drafted is excluded: its
own history is already in the prompt.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from relay.drafting.quoting import strip_quoted

if TYPE_CHECKING:  # the graph package imports the drafting package; keep this one light
    from relay.graph.decisions import DecisionNode

PRECEDENTS = 3
LABELS = ("accept", "edit", "respond")  # an ignore is not a way of writing to someone
THEY_WROTE_CHARS = 400
DRAFT_CHARS = 500
SENT_CHARS = 500

# score weights
W_OPPORTUNITY = 4.0
W_ORG = 2.0
W_GROUP = 1.0
W_KIND = 1.0
W_OPEN = 0.5
W_OUTCOME = 0.5
# text overlap only breaks ties: its largest value stays below the smallest weight step
W_TEXT = 0.25

BACKFILL_NOTE = "backfill similarity="
NOT_SENT = "(not sent: the user sent the draft back with a note)"

_WORD = re.compile(r"[a-z0-9]{3,}")


@dataclass(frozen=True)
class Precedent:
    """One past decision, written for the prompt. Texts are already trimmed."""

    tag: str  # prec-1, prec-2 ...
    decision_id: UUID
    decided_at: datetime
    org_label: str | None
    opportunity_label: str | None
    situation_text: str  # "recruiter, follow-up, application open, 9 days quiet"
    they_wrote: str  # the message the draft answered (a follow-up's: the user's own)
    agent_draft: str
    atif_sent: str  # what the user sent; the draft itself for an accept
    change: str  # edit category and/or feedback, or "sent as drafted"
    outcome_text: str
    worked: bool | None  # True: replied / meeting booked; False: rejected / no reply
    draft_id: UUID | None = None  # the draft the decision was on (exemplar dedupe)
    kind: str = "reply"  # reply | followup


# --- selection (pure) -------------------------------------------------------------------------


def _words(text: str | None) -> set[str]:
    return set(_WORD.findall((text or "").lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _same(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and a.strip().lower() == b.strip().lower()


def _note(node: DecisionNode) -> str:
    """The user's note on the decision. A backfill decision's `feedback` is only the
    similarity number the backfill computed ("backfill similarity=0.41"): not a note."""
    text = (node.feedback or "").strip()
    return "" if text.startswith(BACKFILL_NOTE) else text


def _usable(node: DecisionNode) -> bool:
    """A decision with something to learn from: the text the user sent, or a note."""
    if node.label == "accept":
        return bool((node.final_body or node.agent_draft or "").strip())
    return bool((node.final_body or "").strip() or _note(node))


def _related(
    nodes: Sequence[DecisionNode],
    *,
    thread_id: UUID,
    kind: str,
    counterpart_group: str | None,
    opportunity_id: UUID | None,
    org_label: str | None,
) -> list[tuple[DecisionNode, bool, bool, bool, bool]]:
    """The nodes that pass the gate, each with (same opportunity, same company, same group,
    same kind)."""
    out = []
    for n in nodes:
        if n.thread_id == thread_id or n.label not in LABELS or not _usable(n):
            continue
        same_opp = opportunity_id is not None and n.opportunity_id == opportunity_id
        same_org = _same(n.org_label, org_label)
        same_group = counterpart_group is not None and (
            n.situation.counterpart_group == counterpart_group
        )
        same_kind = n.kind == kind
        if same_opp or same_org or (same_group and same_kind):
            out.append((n, same_opp, same_org, same_group, same_kind))
    return out


def related_nodes(nodes: Sequence[DecisionNode], **situation: Any) -> list[DecisionNode]:
    """The decisions that could be precedents (everything `select_precedents` ranks)."""
    return [r[0] for r in _related(nodes, **situation)]


def select_precedents(
    nodes: Sequence[DecisionNode],
    *,
    thread_id: UUID,
    kind: str,
    counterpart_group: str | None,
    opportunity_id: UUID | None,
    org_label: str | None,
    opportunity_open: bool | None,
    trigger_text: str = "",
    k: int = PRECEDENTS,
    node_texts: Mapping[UUID, str] | None = None,
) -> list[DecisionNode]:
    """The up-to-`k` decisions most like this situation, best first. Pure: no database.

    Left out: decisions on `thread_id`, any label but accept, edit and respond, and anything
    unrelated. Related means the same opportunity, or the same company, or the same
    counterpart group in the same kind of draft (reply or follow-up).

    Score: same opportunity 4, same company 2, same counterpart group 1, same kind 1, same
    opportunity status 0.5, a known outcome 0.5, and the word overlap between the trigger
    texts (`node_texts`: decision id to the text its draft answered) times 0.25, which only
    breaks ties. At most one precedent per thread (its best decision); ties go to the more
    recent decision.
    """
    query_words = _words(trigger_text)
    best: dict[UUID, tuple[tuple[float, datetime, str], DecisionNode]] = {}
    for n, same_opp, same_org, same_group, same_kind in _related(
        nodes,
        thread_id=thread_id,
        kind=kind,
        counterpart_group=counterpart_group,
        opportunity_id=opportunity_id,
        org_label=org_label,
    ):
        score = (
            (W_OPPORTUNITY if same_opp else 0.0)
            + (W_ORG if same_org else 0.0)
            + (W_GROUP if same_group else 0.0)
            + (W_KIND if same_kind else 0.0)
            + (
                W_OPEN
                if opportunity_open is not None and n.situation.opportunity_open == opportunity_open
                else 0.0
            )
            + (W_OUTCOME if n.outcome is not None else 0.0)
            + W_TEXT * _jaccard(query_words, _words((node_texts or {}).get(n.decision_id)))
        )
        key = (score, n.decided_at, str(n.decision_id))
        if n.thread_id not in best or key > best[n.thread_id][0]:
            best[n.thread_id] = (key, n)
    ranked = sorted(best.values(), key=lambda pair: pair[0], reverse=True)
    return [n for _, n in ranked[: max(k, 0)]]


# --- wording ----------------------------------------------------------------------------------


def _trim(text: str | None, limit: int) -> str:
    body = (text or "").strip()
    return body if len(body) <= limit else body[:limit].rstrip() + " [truncated]"


def situation_text(node: DecisionNode) -> str:
    """One short line: "recruiter, follow-up, opportunity open, 9 days quiet"."""
    s = node.situation
    parts = [
        s.counterpart_group or "unknown contact",
        "follow-up" if node.kind == "followup" else "reply",
    ]
    if s.opportunity_open is not None:
        parts.append("opportunity open" if s.opportunity_open else "opportunity closed")
    if s.nudge_count:
        parts.append(f"{s.nudge_count} nudge{'s' if s.nudge_count != 1 else ''} already sent")
    if s.quiet_days is not None:
        days = max(0, round(s.quiet_days))
        parts.append(f"{days} day{'s' if days != 1 else ''} quiet")
    return ", ".join(parts)


def outcome_text(node: DecisionNode) -> str:
    o = node.outcome
    if o is None:
        return "outcome not known yet"
    if o.kind == "replied":
        if o.observed_at is None:
            return "they replied"
        days = max(0, (o.observed_at - node.decided_at).days)
        return "they replied the same day" if days == 0 else f"they replied after {days} days"
    if o.kind == "rejected":
        return "rejected: they closed it"
    if o.kind == "meeting_booked":
        return "meeting booked"
    if o.kind == "no_reply":
        return "no reply"
    return o.kind.replace("_", " ")


def worked(node: DecisionNode) -> bool | None:
    """True when it led to a reply or a meeting, False for a rejection or silence."""
    if node.outcome is None:
        return None
    if node.outcome.kind in ("replied", "meeting_booked"):
        return True
    if node.outcome.kind in ("rejected", "no_reply"):
        return False
    return None


def change_text(node: DecisionNode) -> str:
    """Why the user changed the draft: the edit category and the note, if any."""
    if node.label == "accept":
        return "sent as drafted"
    parts = []
    if node.edit_category:
        parts.append(node.edit_category.replace("_", " "))
    if note := _note(node):
        parts.append(f'note: "{_trim(note, 240)}"')
    if not parts:
        return "edited" if node.label == "edit" else "sent back with a note"
    return "; ".join(parts)


def sent_text(node: DecisionNode) -> str:
    if node.label == "accept":
        return node.final_body or node.agent_draft
    return node.final_body or ""


def precedent_from(node: DecisionNode, tag: str, they_wrote: str) -> Precedent:
    return Precedent(
        tag=tag,
        decision_id=node.decision_id,
        decided_at=node.decided_at,
        org_label=node.org_label,
        opportunity_label=node.opportunity_label,
        situation_text=situation_text(node),
        they_wrote=_trim(they_wrote, THEY_WROTE_CHARS),
        agent_draft=_trim(node.agent_draft, DRAFT_CHARS),
        atif_sent=_trim(sent_text(node), SENT_CHARS),
        change=change_text(node),
        outcome_text=outcome_text(node),
        worked=worked(node),
        draft_id=node.draft_id,
        kind=node.kind,
    )


# --- from the database ------------------------------------------------------------------------


def trigger_texts(conn: psycopg.Connection, draft_ids: Sequence[UUID]) -> dict[UUID, str]:
    """draft id -> the text of the message that draft answered (quoted history stripped);
    one query. A draft without a trigger message has no entry."""
    if not draft_ids:
        return {}
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select dr.id as draft_id, m.body_text, m.snippet
            from drafts dr join messages m on m.id = dr.trigger_message_id
            where dr.id = any(%s)
            """,
            (list(draft_ids),),
        )
        return {
            r["draft_id"]: strip_quoted(r["body_text"] or r["snippet"] or "")
            for r in cur.fetchall()
        }


def precedents_for(
    conn: psycopg.Connection,
    thread_id: UUID,
    *,
    as_of: datetime | None,
    kind: str,
    counterpart_group: str | None,
    opportunity_id: UUID | None,
    org_label: str | None,
    opportunity_open: bool | None,
    trigger_text: str = "",
    k: int = PRECEDENTS,
) -> list[Precedent]:
    """Up to `k` precedents for a draft on `thread_id`, as known at `as_of` (pass the cutoff
    the draft's context was gathered at; None: now). Decisions of both mailboxes count: they
    are the same person's. Reads only."""
    # imported here: the graph package imports the drafting package
    from relay.graph.decisions import decision_nodes

    nodes = decision_nodes(conn, as_of=as_of)
    situation = {
        "thread_id": thread_id,
        "kind": kind,
        "counterpart_group": counterpart_group,
        "opportunity_id": opportunity_id,
        "org_label": org_label,
    }
    related = related_nodes(nodes, **situation)
    if not related:
        return []
    texts = trigger_texts(conn, [n.draft_id for n in related])
    top = select_precedents(
        related,
        **situation,
        opportunity_open=opportunity_open,
        trigger_text=trigger_text,
        k=k,
        node_texts={n.decision_id: texts.get(n.draft_id, "") for n in related},
    )
    return [precedent_from(n, f"prec-{i}", texts.get(n.draft_id, "")) for i, n in enumerate(top, 1)]
