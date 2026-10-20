"""LangGraph triage workflow: gather_context -> apply_rules -> (classify) -> record.

Every run produces one `TriageDecision`. Unless `dry_run` is set it is appended
to `triage_decisions` with its reason and a trajectory of what was read.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, TypedDict
from uuid import UUID

import anthropic
import psycopg
from langgraph.graph import END, START, StateGraph
from psycopg.rows import dict_row

from relay import preferences as prefs_mod
from relay import repo
from relay.models import Message, TriageDecision
from relay.triage.context import (
    account_id_for,
    is_known_sender,
    is_reaction_body,
    normalize_email,
)
from relay.triage.model import AnthropicTriageModel, TriageModelError
from relay.triage.prompts import PROMPT_VERSION, PromptPayload, TriageOutput, build_payload
from relay.triage.rules import (
    RULES_VERSION,
    RuleResult,
    TriageContext,
    action_gate,
    apply_rules,
    known_sender_override,
)

log = logging.getLogger(__name__)

# A model `notify` at or below this confidence for a known sender becomes `draft_reply`:
# people the user has written to are the ones whose mail gets answered by hand.
KNOWN_SENDER_DRAFT_THRESHOLD = 0.7
POLICY_KNOWN_SENDER_LOW_CONFIDENCE_NOTIFY = "known_sender_low_confidence_notify"
POLICY_REASON_PREFIX = "Policy: low-confidence notify from a known sender, drafting instead. "


class TriageModel(Protocol):
    """Anything with `invoke(payload) -> TriageOutput` can classify."""

    def invoke(self, payload: PromptPayload) -> TriageOutput: ...


class TriageState(TypedDict, total=False):
    message_id: UUID
    dry_run: bool
    message: Message
    thread_context: list[Message]
    messages_read: list[UUID]
    ctx: TriageContext
    rule: RuleResult | None
    gate: str | None
    output: TriageOutput | None
    decision: TriageDecision


def model_name(model: Any) -> str:
    """Name logged in `triage_decisions.model` for a model object."""
    return str(getattr(model, "model_name", None) or type(model).__name__)


def _load_message(conn: psycopg.Connection, message_id: UUID) -> tuple[Message, str | None]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("select * from messages where id = %s", (message_id,))
        row = cur.fetchone()
        if row is None:
            raise ValueError(f"unknown message: {message_id}")
        cur.execute("select subject from threads where id = %s", (row["thread_id"],))
        thread = cur.fetchone()
    return Message(**row), (thread["subject"] if thread else None)


def build_graph(
    conn: psycopg.Connection,
    model: TriageModel | None = None,
    known_sender_draft_threshold: float | None = None,
):
    """Compile the triage graph. `model` defaults to Claude Haiku, built lazily.

    `known_sender_draft_threshold` overrides `KNOWN_SENDER_DRAFT_THRESHOLD` (for sweeps).
    """
    threshold = (
        KNOWN_SENDER_DRAFT_THRESHOLD
        if known_sender_draft_threshold is None
        else known_sender_draft_threshold
    )
    classifier: TriageModel = model if model is not None else AnthropicTriageModel()

    def gather_context(state: TriageState) -> TriageState:
        msg, subject = _load_message(conn, state["message_id"])
        if msg.direction == "outbound":
            raise ValueError(f"outbound messages are never triaged: {msg.id}")

        # Only what existed when the message arrived. Later messages in the thread
        # are not read, so replaying history cannot see the user's eventual reply.
        # Drafts are not sent mail: they are neither context nor "prior user messages".
        thread = [
            m
            for m in repo.fetch_thread_messages(conn, msg.thread_id)
            if m.id == msg.id or "DRAFT" not in (m.labels or [])
        ]
        idx = next((i for i, m in enumerate(thread) if m.id == msg.id), len(thread))
        earlier = thread[:idx]

        known: dict[str, bool] = {}

        def known_sender(m: Message) -> bool:
            key = (m.from_email or "").lower()
            if key not in known:
                known[key] = is_known_sender(conn, m.from_email, m.sent_at)
            return known[key]

        sender_known = known_sender(msg)
        ctx = TriageContext(
            sender_known=sender_known,
            prior_outbound_in_thread=sum(
                1
                for m in earlier
                if m.direction == "outbound" and not is_reaction_body(m.body_text)
            ),
            thread_has_known_inbound=sender_known
            or any(m.direction == "inbound" and known_sender(m) for m in earlier),
            subject=subject,
        )
        return {
            "message": msg,
            "thread_context": earlier,
            "messages_read": [m.id for m in earlier if m.id] + [msg.id],  # type: ignore[misc]
            "ctx": ctx,
        }

    def run_rules(state: TriageState) -> TriageState:
        msg, ctx = state["message"], state["ctx"]
        gate = action_gate(msg, ctx)
        override = known_sender_override(msg, ctx)
        if override:
            gate = f"{override}; action phrase {gate!r}" if gate else override
        return {"rule": apply_rules(msg, ctx), "gate": gate}

    def route(state: TriageState) -> str:
        return "record" if state["rule"] is not None else "classify"

    def classify(state: TriageState) -> TriageState:
        msg = state["message"]
        account = conn.execute(
            "select email from accounts where id = %s", (msg.account_id,)
        ).fetchone()
        prefs = prefs_mod.collect(
            conn,
            account[0] if account else None,
            normalize_email(msg.from_email) or None,
        )
        payload = build_payload(msg, state["ctx"], state["thread_context"], prefs)
        return {"output": classifier.invoke(payload)}

    def record(state: TriageState) -> TriageState:
        msg = state["message"]
        rule = state.get("rule")
        trajectory = {
            "messages_read": [str(i) for i in state["messages_read"]],
            "rule": rule.rule_id if rule else None,
            "ctx": state["ctx"].flags(),
            # Why the automated/bulk rules stood down and the model decided: the action
            # phrase that opened the gate, or "known sender overrides bulk label", or None.
            "gate": state.get("gate"),
        }
        if rule is not None:
            event = TriageDecision(
                message_id=msg.id,  # type: ignore[arg-type]
                account_id=msg.account_id,
                label=rule.label,
                reason=rule.reason,
                confidence=1.0,
                model=rule.rule_id,
                prompt_version=RULES_VERSION,
                trajectory=trajectory,
            )
        else:
            out = state["output"]
            assert out is not None
            confidence = min(1.0, max(0.0, out.confidence))
            label, reason = out.label, out.reason
            if state["ctx"].sender_known and label == "notify" and confidence <= threshold:
                trajectory["policy"] = {
                    "rule": POLICY_KNOWN_SENDER_LOW_CONFIDENCE_NOTIFY,
                    "model_label": label,
                    "model_confidence": confidence,
                    "threshold": threshold,
                }
                label, reason = "draft_reply", POLICY_REASON_PREFIX + out.reason
            event = TriageDecision(
                message_id=msg.id,  # type: ignore[arg-type]
                account_id=msg.account_id,
                label=label,
                reason=reason,
                confidence=confidence,
                model=model_name(classifier),
                prompt_version=PROMPT_VERSION,
                trajectory=trajectory,
            )
        if not state.get("dry_run"):
            event = repo.insert_triage_decision(conn, event)
        return {"decision": event}

    graph = StateGraph(TriageState)
    graph.add_node("gather_context", gather_context)
    graph.add_node("apply_rules", run_rules)
    graph.add_node("classify", classify)
    graph.add_node("record", record)
    graph.add_edge(START, "gather_context")
    graph.add_edge("gather_context", "apply_rules")
    graph.add_conditional_edges("apply_rules", route, {"classify": "classify", "record": "record"})
    graph.add_edge("classify", "record")
    graph.add_edge("record", END)
    return graph.compile()


def run_graph(graph, message_id: UUID, dry_run: bool = False) -> TriageDecision:
    result = graph.invoke({"message_id": message_id, "dry_run": dry_run})
    return result["decision"]


def triage_message(
    conn: psycopg.Connection,
    message_id: UUID,
    model: TriageModel | None = None,
    dry_run: bool = False,
) -> TriageDecision:
    """Triage one inbound message. With `dry_run=True` nothing is inserted."""
    return run_graph(build_graph(conn, model), message_id, dry_run=dry_run)


def pending_message_ids(
    conn: psycopg.Connection,
    account_email: str,
    since_days: int = 7,
    now: datetime | None = None,
) -> list[UUID]:
    """Inbound messages of the account from the last `since_days` with no triage decision.

    Messages with no `sent_at` cannot be placed in the window, so they are always
    eligible (and come last) rather than being silently never triaged.
    """
    account_id = account_id_for(conn, account_email)
    cutoff = (now or datetime.now(UTC)) - timedelta(days=since_days)
    rows = conn.execute(
        """
        select m.id
        from messages m
        where m.account_id = %s
          and m.direction = 'inbound'
          and (m.sent_at is null or m.sent_at >= %s)
          and not exists (select 1 from triage_decisions td where td.message_id = m.id)
        order by m.sent_at nulls last, m.id
        """,
        (account_id, cutoff),
    ).fetchall()
    return [r[0] for r in rows]


def triage_pending(
    conn: psycopg.Connection,
    account_email: str,
    since_days: int = 7,
    dry_run: bool = False,
    model: TriageModel | None = None,
    now: datetime | None = None,
) -> list[TriageDecision]:
    """Triage every untriaged inbound message from the last `since_days`.

    A message whose model call fails (refusal, API error) is logged and skipped,
    so it stays pending for the next run.
    """
    ids = pending_message_ids(conn, account_email, since_days, now)
    graph = build_graph(conn, model)
    decisions: list[TriageDecision] = []
    for message_id in ids:
        try:
            decisions.append(run_graph(graph, message_id, dry_run=dry_run))
        except (TriageModelError, anthropic.APIError) as exc:
            log.warning("triage failed for message %s: %s", message_id, exc)
    return decisions
