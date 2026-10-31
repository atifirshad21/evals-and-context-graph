"""LangGraph drafting workflow with a human in the loop.

    gather -> draft -> record_draft -> gmail_draft -> review (interrupt) -> apply_decision
                ^                                                               |
                +---------------- respond (max 3 rounds) -----------------------+
                                  accept / edit / ignore -> gmail_apply -> END

Every draft and every human decision is appended to the event log. The only Gmail
actions are creating, replacing and deleting a DRAFT in the user's mailbox; nothing here
sends mail. The Gmail draft is saved right after the draft is recorded, so it is in the
thread before the human has looked at the card; later decisions keep it in step:
accept leaves it, edit replaces it, a respond re-draft replaces it, ignore deletes it.
Each Gmail change is logged in `gmail_drafts`.

Ask-first (the default, `RELAY_ASK_FIRST=off` turns it off): while a draft has questions
for the user the Gmail draft is held back (a 'held' row in `gmail_drafts`) and the card
puts the questions first. The Gmail draft is written when a redraft has no questions left,
on accept / edit of the held draft, or on the last round whatever is still open.

Human-in-the-loop follows the Agent Inbox schema (HumanInterrupt out, a list with
one HumanResponse back), so the same graph runs in Agent Inbox via `langgraph dev`
and in the terminal via `relay draft run`.

LangGraph re-runs an interrupted node from its first line on resume, so `review`
does nothing but ask; every side effect lives in the nodes after it.
"""

from __future__ import annotations

import functools
import logging
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import getaddresses
from typing import Any, Protocol, TypedDict
from uuid import UUID

import psycopg
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from relay import preferences as prefs_mod
from relay import repo
from relay.db import close_quietly
from relay.drafting import context as ctx
from relay.drafting.calibration import compute_base_rates
from relay.drafting.facts import FactsModel, try_extract
from relay.drafting.gmail_sync import (
    current_gmail_draft_id,
    delete_tolerating_404,
    log_gmail_draft,
)
from relay.drafting.judge import (
    EditVerdict,
    JudgeModel,
    classify_edit,
    compute_diff,
    judge_record,
)
from relay.drafting.model import AnthropicDraftModel, AnthropicJudgeModel
from relay.drafting.prompts import (
    DRAFT_PROMPT_VERSION,
    DraftOutput,
    DraftPayload,
    build_payload,
    normalize_output,
)
from relay.drafting.quoting import strip_quoted
from relay.drafting.rubric import RubricModel, band_for, trigger_text
from relay.drafting.selfcheck import check_and_revise, profile_for
from relay.models import Decision, Draft, DraftKind
from relay.triage.context import normalize_email

log = logging.getLogger(__name__)

MAX_ROUNDS = 3


def ask_first_enabled() -> bool:
    """Ask-first drafting is on unless RELAY_ASK_FIRST is off (also 0, false, no)."""
    return os.environ.get("RELAY_ASK_FIRST", "on").strip().lower() not in (
        "off",
        "0",
        "false",
        "no",
    )


# Default for `build_graph(ask_first=None)`; the environment is re-read at build time.
ASK_FIRST = ask_first_enabled()
ACTION_NAME = "send_email_draft"
HUMAN_RESPONSE_TYPES = ("accept", "edit", "response", "ignore")
QUESTIONS_HEADER = "The agent needs from you:"
HELD_HEADER = "Questions first: answer these and the draft is written to Gmail"
HELD_BODY_LABEL = "Draft so far (not in Gmail)"
GMAIL_HELD = "Nothing is saved in your Gmail yet, and nothing is sent."
GMAIL_SAVED = (
    "A draft of this reply is already saved in your Gmail thread. Send it from Gmail, "
    "or edit here to update it. Ignore removes it from Gmail."
)
GMAIL_FAILED = (
    "Saving a draft in your Gmail thread failed just now. Accept or edit here and it "
    "will be saved then. Nothing is sent."
)
GMAIL_OFF = "Gmail drafts are off for this run. Nothing is sent."
IGNORE_HINT = (
    "Respond with answers to re-draft, or tell the agent why to drop this "
    "(e.g. already handled) and it will close the card."
)


class DraftModel(Protocol):
    """Anything with `invoke(payload) -> DraftOutput` can draft."""

    def invoke(self, payload: DraftPayload) -> DraftOutput: ...


GmailDraftFn = Callable[..., str]
GmailDeleteFn = Callable[..., Any]


class DraftState(TypedDict, total=False):
    thread_id: UUID
    kind: DraftKind
    skip_gmail: bool  # run without touching Gmail (decisions are still logged)
    # bundle and draft are stored as plain dicts (ContextBundle.to_state / DraftOutput
    # model_dump) so the checkpointer never has to deserialize our own classes.
    bundle: dict[str, Any]
    draft: dict[str, Any]
    base_rates: dict[str, Any]  # the calibration shares the last draft was given
    self_check: dict[str, Any]  # selfcheck.SelfCheckRecord of the last draft
    rubric: dict[str, Any] | None  # rubric record of the final body; None when off or errored
    draft_id: UUID
    feedback: str | None  # the user's last "respond" note, fed into the next draft
    round: int  # drafts produced so far in this run
    response: dict[str, Any]  # the normalized HumanResponse
    final: dict[str, Any]  # {"to": [...], "subject": ..., "body": ...} for Gmail
    decision: dict[str, Any]  # the stored decisions row (JSON mode)
    gmail_draft_id: str | None  # the live Gmail draft for this run, None when there is none
    gmail_owner_id: UUID | None  # the draft row `gmail_draft_id` is logged against
    gmail_held: bool  # ask-first: the current draft has questions and is not in Gmail yet


def model_name(model: Any) -> str:
    """Name logged in `drafts.model` for a model object."""
    return str(getattr(model, "model_name", None) or type(model).__name__)


# --- Agent Inbox payloads -------------------------------------------------------


def split_questions(description: str, body: str | None = None) -> tuple[list[str], str]:
    """Split the questions block `build_interrupt` puts first in a description from the
    rest of it. Returns ([], description) when the description does not start with one.
    A held (ask-first) description repeats the draft body under `HELD_BODY_LABEL`; pass the
    body to drop that repeat from the rest for a caller that shows the body itself."""
    head, _, rest = description.partition("\n\n")
    lines = head.splitlines()
    if lines and lines[0] == HELD_HEADER:
        questions = [line.partition(". ")[2] or line for line in lines[1:]]
        if body is not None:
            block = f"**{HELD_BODY_LABEL}**\n\n{body.strip()}\n\n"
            rest = rest.replace(block, "", 1)
        return questions, rest
    if not lines or lines[0] != QUESTIONS_HEADER:
        return [], description
    return [line.removeprefix("- ") for line in lines[1:]], rest


CARD_QUOTE_CHARS = 400


_TAG = re.compile(r"\b(msg|said|fact|thread|meeting|decision|person|style)-(\d+)\b")
PREDICTION_WORDS = {"accept": "send this as is", "edit": "edit this", "rewrite": "rewrite this"}
MAX_NAMED = 3  # meetings or other threads named in the "Also read" line


def _day(value: datetime | None) -> str:
    """'Oct 26' for the card; the year only when it is not this year."""
    if value is None:
        return "date unknown"
    if value.year != datetime.now(UTC).year:
        return f"{value:%b} {value.day}, {value.year}"
    return f"{value:%b} {value.day}"


def _first_name(bundle: ctx.ContextBundle) -> str:
    c = bundle.counterpart
    if c.name:
        return c.name.split()[0]
    return c.email or "them"


def _sender_label(bundle: ctx.ContextBundle, m: Any) -> str:
    """Whose email a message is, for the card: "your", "Kal's", or the address."""
    if m.direction == "outbound":
        return "your"
    sender = normalize_email(m.from_email)
    if sender and sender == normalize_email(bundle.counterpart.email):
        return f"{_first_name(bundle)}'s"
    return f"{sender or 'unknown'}'s"


def source_label(tag: str, bundle: ctx.ContextBundle) -> str:
    """A context tag the drafter cites (msg-3, fact-1, said-2 ...) as the card shows it:
    whose email and when, which saved fact, which meeting. Unknown tags come back as is."""
    m = _TAG.fullmatch(tag.strip())
    if not m:
        return tag
    kind, i = m.group(1), int(m.group(2))
    try:
        if kind == "msg":
            msg = bundle.messages[i - 1]
            return f"{_sender_label(bundle, msg)} email, {_day(msg.sent_at)}"
        if kind == "said":
            said = next(a for a in bundle.already_said if a.tag == tag.strip())
            return f"your email, {_day(said.sent_at)}"
        if kind == "fact":
            f = bundle.user_facts[i - 1]
            saved = f" (saved {_day(f.valid_from)})" if f.valid_from else ""
            return f"saved fact: {f.key.replace('_', ' ')} = {f.value}{saved}"
        if kind == "thread":
            t = bundle.related_threads[i - 1]
            return f'other thread "{t.subject or "(no subject)"}", {_day(t.last_message_at)}'
        if kind == "meeting":
            mt = bundle.meetings[i - 1]
            return f'meeting "{mt.title or "(untitled)"}", {_day(mt.meeting_at)}'
        if kind == "decision":
            d = bundle.decisions[i - 1]
            return f'your earlier {d.label} on "{d.subject or "(no subject)"}"'
        if kind == "person":
            return f"memory page about {bundle.counterpart.name or _first_name(bundle)}"
        if kind == "style":
            return "one of your past emails (style sample)"
    except (IndexError, StopIteration):
        return tag
    return tag


def _plain(text: str | None, limit: int = CARD_QUOTE_CHARS) -> list[str]:
    """`text` without quoted history, cut to `limit` characters, as plain lines. Agent Inbox
    does not style markdown quotes, so a bold label above sets the email apart instead."""
    body = strip_quoted(text or "").strip()
    if len(body) > limit:
        body = body[:limit].rstrip() + "..."
    return [line.rstrip() for line in (body or "(empty body)").splitlines()]


def _message_blocks(bundle: ctx.ContextBundle, kind: str) -> list[str]:
    """The card lines showing the email the draft is about. A follow-up shows the user's
    own unanswered email and the nudges already sent; a reply shows the email it answers,
    labelled with whose it is, when, and the subject. Empty when there is none."""
    subject = f' · "{bundle.subject}"' if bundle.subject else ""
    if kind == "followup":
        info = bundle.followup or ctx.followup_context(
            bundle.messages, bundle.as_of or datetime.now(UTC)
        )
        if info is None:
            return []
        sent = next((m for m in bundle.messages if m.id == info.unanswered_id), None)
        return [
            f"**Your unanswered email** · {_day(info.unanswered_at)} · no reply for "
            f"{info.days_silent} days{subject}",
            "",
            *_plain(sent.body_text or sent.snippet if sent else None),
            "",
            f"Nudges already sent: {info.nudges_sent}",
            "",
        ]
    latest = bundle.last_inbound()
    if latest is None:
        return []
    who = _sender_label(bundle, latest)
    return [
        f"**{who[0].upper() + who[1:]} email** · {_day(latest.sent_at)}{subject}",
        "",
        *_plain(latest.body_text or latest.snippet),
        "",
    ]


def _source_blocks(draft: DraftOutput, bundle: ctx.ContextBundle) -> list[str]:
    """Where each claim in the draft comes from and what was left out because the user
    already said it, from the drafter's own pre-writing check. When the draft makes no
    claim about the user, its note stands in, with every tag spelled out."""
    lines: list[str] = []
    claims = draft.checks.user_claims
    if claims:
        lines.append("**Where each line of the draft comes from**")
        for c in claims:
            src = (
                source_label(c.source_tag, bundle)
                if c.source_tag
                else "nothing in the context backs this"
            )
            lines.append(f'- "{c.sentence.strip()}" ← {src}')
        lines.append("")
    else:
        note = _TAG.sub(lambda m: source_label(m.group(0), bundle), draft.rationale.strip())
        if note:
            lines += ["**Agent's note**", note, ""]
    skipped = []
    for item in draft.checks.already_said_avoided:
        tag, sep, what = item.partition(":")
        if sep and _TAG.fullmatch(tag.strip()):
            text, src = what.strip(), f" ({source_label(tag.strip(), bundle)})"
        else:
            text, src = item.strip(), ""
        if text:
            skipped.append(f"- {text[0].upper()}{text[1:]}{src}")
    if skipped:
        lines += ["**Left out, you already said it**", *skipped, ""]
    return lines


def _check_blocks(rubric: dict[str, Any] | None, draft: DraftOutput) -> list[str]:
    """What the rubric judge flagged on the final draft; empty when it flagged nothing."""
    if not rubric:
        return []
    items: list[str] = []
    voice = rubric.get("voice_match")
    if isinstance(voice, int) and voice <= 3:
        signs = rubric.get("voice_signs") or (
            [rubric["voice_mismatch"]] if rubric.get("voice_mismatch") else []
        )
        items.append(f"Voice {voice}/5" + (": " + "; ".join(signs) if signs else ""))
    for claim in rubric.get("unsupported_claims") or []:
        items.append(f"Not backed by anything the agent read: {claim}")
    for promise in rubric.get("unsupported_commitments") or []:
        items.append(f"Commits you to something unconfirmed: {promise}")
    if not draft.questions:  # an asking draft lists its questions at the top already
        for q in rubric.get("unanswered_questions") or []:
            items.append(f"Not answered: {q}")
    for issue in rubric.get("prose_issues") or []:
        items.append(f"Wording: {issue}")
    if not items:
        return []
    return ["**Check before sending**", *(f"- {i}" for i in items), ""]


def _also_read(bundle: ctx.ContextBundle) -> str:
    parts = [f"{len(bundle.messages)} email(s) in this thread"]
    named = (
        ("meeting", [f'"{ctx.one_line(m.title or "(untitled)", 60)}"' for m in bundle.meetings]),
        (
            "other thread",
            [f'"{ctx.one_line(t.subject or "(no subject)", 60)}"' for t in bundle.related_threads],
        ),
    )
    for label, things in named:
        if things:
            more = f" and {len(things) - MAX_NAMED} more" if len(things) > MAX_NAMED else ""
            plural = "s" if len(things) > 1 else ""
            parts.append(f"{label}{plural} {', '.join(things[:MAX_NAMED])}{more}")
    if bundle.decisions:
        parts.append(f"{len(bundle.decisions)} past decision(s)")
    if bundle.person_page:
        parts.append(f"the memory page about {bundle.counterpart.name or _first_name(bundle)}")
    return "Also read: " + ", ".join(parts) + "."


def _opportunity_lines(bundle: ctx.ContextBundle) -> list[str]:
    """One card line naming the opportunity (the graph's group of threads), its status and the
    other threads about it; nothing when the thread is not linked."""
    o = bundle.opportunity
    if o is None:
        return []
    count = len(o.siblings)
    return [
        "",
        f"Opportunity: {o.label} ({o.org}), {o.status_text()}, "
        f"{count} other thread{'' if count == 1 else 's'}",
    ]


def build_interrupt(state: DraftState) -> dict[str, Any]:
    """The HumanInterrupt: action_request, config, description.

    The description reads top to bottom: any questions first, then the email the draft is
    about, where each line of the draft comes from, what was left out because the user
    already said it, what the judge flagged, the agent's guess, what else it read, and the
    Gmail status. Context tags never reach the card unexplained."""
    bundle = ctx.ContextBundle.from_state(state["bundle"])
    draft = DraftOutput.model_validate(state["draft"])
    kind, round_ = state["kind"], state.get("round", 1)
    c = bundle.counterpart

    who = c.name or c.email or "unknown"
    lines: list[str] = []
    held = bool(state.get("gmail_held")) and bool(draft.questions)
    if held:
        lines += [HELD_HEADER, *(f"{i}. {q}" for i, q in enumerate(draft.questions, 1)), ""]
        how = "Or edit the placeholders yourself and the edited draft is written to Gmail."
        if round_ < MAX_ROUNDS:
            how = (
                "Choose respond and answer them: your note feeds a re-draft, and the Gmail "
                "draft is written once nothing is left to ask. " + how
            )
        lines += [how, "", f"**{HELD_BODY_LABEL}**", "", draft.body.strip(), ""]
    elif draft.questions:
        lines += [QUESTIONS_HEADER, *(f"- {q}" for q in draft.questions), ""]
        how = "Edit the placeholders yourself."
        if round_ < MAX_ROUNDS:
            how = (
                "Choose respond and answer them: your note feeds a re-draft with the "
                "placeholders filled in. Or edit the placeholders yourself."
            )
        lines += [how, ""]
    guess = PREDICTION_WORDS.get(draft.predicted_decision, draft.predicted_decision)
    lines += [
        f"**{kind.capitalize()} draft to {who}, round {round_} of {MAX_ROUNDS}**",
        *_opportunity_lines(bundle),
        "",
        *_message_blocks(bundle, kind),
        *_source_blocks(draft, bundle),
        *_check_blocks(state.get("rubric"), draft),
        f"Agent's guess: you'll {guess} ({round(draft.prediction_confidence * 100)}% sure).",
        _also_read(bundle),
    ]
    if state.get("feedback"):
        lines += ["", f"Your last note: {state['feedback']}"]
    if state.get("skip_gmail"):
        gmail_line = GMAIL_OFF
    elif held:
        gmail_line = GMAIL_HELD
    elif state.get("gmail_draft_id"):
        gmail_line = GMAIL_SAVED
    else:
        gmail_line = GMAIL_FAILED
    lines += ["", gmail_line, IGNORE_HINT]

    return {
        "action_request": {
            "action": ACTION_NAME,
            "args": {
                "to": ", ".join(bundle.reply_to(kind)),
                "subject": bundle.reply_subject(),
                "body": draft.body,
            },
        },
        "config": {
            "allow_ignore": True,
            # A respond on the last round would have no draft left to produce.
            "allow_respond": round_ < MAX_ROUNDS,
            "allow_edit": True,
            "allow_accept": True,
        },
        "description": "\n".join(lines),
    }


def _addresses(value: Any) -> list[str]:
    raw = [value] if isinstance(value, str) else [str(v) for v in (value or [])]
    return [addr.strip().lower() for _name, addr in getaddresses(raw) if addr.strip()]


def parse_response(raw: Any) -> dict[str, Any]:
    """Normalize what Agent Inbox (or the CLI) resumed with.

    Accepts the list-with-one-HumanResponse Agent Inbox sends, or the bare object.
    Returns {"type": "accept"|"ignore"}, {"type": "response", "text"} or
    {"type": "edit", "body", "to", "subject"} (to/subject None when not given).
    """
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if not isinstance(raw, dict) or raw.get("type") not in HUMAN_RESPONSE_TYPES:
        raise ValueError(f"expected a HumanResponse of type {HUMAN_RESPONSE_TYPES}, got: {raw!r}")
    kind, args = raw["type"], raw.get("args")
    if kind in ("accept", "ignore"):
        return {"type": kind}
    if kind == "response":
        if not isinstance(args, str) or not args.strip():
            raise ValueError("a response needs a non-empty text in args")
        return {"type": "response", "text": args.strip()}
    # edit: args is an ActionRequest {"action", "args": {...}} (or just the fields, or the body)
    fields = args.get("args", args) if isinstance(args, dict) else {"body": args}
    body = fields.get("body") if isinstance(fields, dict) else None
    if not isinstance(body, str) or not body.strip():
        raise ValueError("an edit needs a non-empty body")
    subject = fields.get("subject")
    return {
        "type": "edit",
        "body": body,
        "to": _addresses(fields.get("to")) or None,
        "subject": subject.strip() if isinstance(subject, str) and subject.strip() else None,
    }


# --- the graph --------------------------------------------------------------------


def build_graph(
    conn: psycopg.Connection,
    draft_model: DraftModel | None = None,
    judge_model: JudgeModel | None = None,
    create_gmail_draft: GmailDraftFn | None = None,
    checkpointer: Any | None = None,
    intent_model: prefs_mod.IntentModel | None = None,
    delete_gmail_draft: GmailDeleteFn | None = None,
    rubric_model: RubricModel | None = None,
    facts_model: FactsModel | None = None,
    ask_first: bool | None = None,
    reconnect: Callable[[], psycopg.Connection] | None = None,
):
    """Compile the drafting graph. Models default to Claude (built lazily, so no API key
    is needed until a node calls one); `create_gmail_draft` and `delete_gmail_draft`
    (called with keyword arguments, see the nodes below) default to the Gmail helpers; a
    delete of a draft that is already gone must not raise.
    `intent_model` classifies respond notes the prefix rules do not recognise.
    `rubric_model` lets the draft's self-check use the rubric judge; `None` (the default
    here, so tests never call a model) runs the deterministic checks only. The `graph()`
    factory and the CLI pass the real one.
    `facts_model` extracts what the user told us about themselves from an edit or a respond
    note (drafting.facts); `None` (the default here) skips extraction, and the `graph()`
    factory and the CLI pass the real one.
    `ask_first` (default: `RELAY_ASK_FIRST`, on unless set to off) holds the Gmail draft
    while the draft has questions: the card asks first and the draft is written to Gmail
    after the answers (or an accept / edit). Off: the draft is saved to Gmail at once.
    `reconnect` (the `graph()` factory passes `db.connect`) replaces the connection when it
    has died between nodes: the server holds one connection for its whole life, and a
    laptop that sleeps mid-run wakes up to a socket the database has closed. Without it
    (tests) the connection is used as given."""
    asking_first = ask_first_enabled() if ask_first is None else ask_first
    drafter: DraftModel = draft_model if draft_model is not None else AnthropicDraftModel()
    judge: JudgeModel = judge_model if judge_model is not None else AnthropicJudgeModel()

    def live() -> psycopg.Connection:
        """The graph's connection, checked at the start of every node that uses it and
        replaced through `reconnect` when it no longer answers."""
        nonlocal conn
        if reconnect is None:
            return conn
        try:
            if conn.closed or conn.broken:
                raise psycopg.OperationalError("the connection is closed")
            conn.execute("select 1")
        except psycopg.OperationalError:
            log.warning("drafting graph: database connection lost, reconnecting")
            close_quietly(conn)
            conn = reconnect()
        return conn

    def gather(state: DraftState) -> DraftState:
        bundle = ctx.gather(live(), state["thread_id"], kind=state["kind"])
        if not bundle.messages:
            raise ValueError(f"thread {state['thread_id']} has no readable messages")
        return {
            "bundle": bundle.to_state(),
            "round": 0,
            "feedback": None,
            "gmail_draft_id": None,
            "gmail_owner_id": None,
            "gmail_held": False,
        }

    def draft(state: DraftState) -> DraftState:
        feedback = state.get("feedback")
        previous = state["draft"]["body"] if feedback and state.get("draft") else None
        bundle = ctx.ContextBundle.from_state(state["bundle"])
        previous_questions = state["draft"].get("questions") if feedback and previous else None
        cn = live()
        rates = compute_base_rates(cn, bundle.account_id)
        payload = build_payload(
            bundle,
            state["kind"],
            feedback,
            previous,
            base_rates=rates,
            previous_questions=previous_questions,
        )
        out = normalize_output(drafter.invoke(payload))
        cn = live()  # the model call can outlast the connection (a sleeping laptop)
        out, check = check_and_revise(
            payload=payload,
            output=out,
            draft_model=drafter,
            rubric_model=rubric_model,
            bundle=bundle,
            band=band_for(cn, bundle) if rubric_model is not None else None,
            trigger_text=trigger_text(bundle, state["kind"]),
            profile_md=profile_for(bundle),
            conn=cn,
        )
        return {
            "draft": out.model_dump(),
            "self_check": check.as_dict(),
            "rubric": check.rubric_after,
            "base_rates": rates.as_dict(),
            "round": state.get("round", 0) + 1,
        }

    def _exhausted(state: DraftState, out: DraftOutput) -> bool:
        """Ask-first with questions still open on the last round: no round is left to
        answer them, so the draft goes to Gmail anyway, placeholders and all."""
        return asking_first and bool(out.questions) and state["round"] >= MAX_ROUNDS

    def _holds(state: DraftState, out: DraftOutput) -> bool:
        return (
            asking_first
            and not state.get("skip_gmail")
            and bool(out.questions)
            and state["round"] < MAX_ROUNDS
        )

    def record_draft(state: DraftState) -> DraftState:
        bundle = ctx.ContextBundle.from_state(state["bundle"])
        out, kind = DraftOutput.model_validate(state["draft"]), state["kind"]
        trigger = bundle.trigger_message(kind)
        row = repo.insert_draft(
            live(),
            Draft(
                thread_id=bundle.thread_id,
                trigger_message_id=trigger.id if trigger else None,
                kind=kind,
                body=out.body,
                rationale=out.rationale,
                model=model_name(drafter),
                prompt_version=DRAFT_PROMPT_VERSION,
                trajectory={
                    **bundle.trajectory(),
                    "context_used": out.context_used,
                    "questions": out.questions,
                    "base_rates": state.get("base_rates"),
                    "round": state["round"],
                    "ask_first": asking_first,
                    **({"ask_first_exhausted": True} if _exhausted(state, out) else {}),
                    "feedback": state.get("feedback"),
                    "self_check": state.get("self_check"),
                    **({"rubric": state["rubric"]} if state.get("rubric") else {}),
                },
                predicted_decision=out.predicted_decision,
                prediction_confidence=out.prediction_confidence,
            ),
        )
        return {"draft_id": row.id}  # type: ignore[typeddict-item]

    def review(state: DraftState) -> DraftState:
        # Nothing but the question here: on resume this node runs again from the top.
        raw = interrupt(build_interrupt(state))
        return {"response": parse_response(raw)}

    def apply_decision(state: DraftState) -> DraftState:
        cn = live()
        bundle = ctx.ContextBundle.from_state(state["bundle"])
        out, resp = DraftOutput.model_validate(state["draft"]), state["response"]
        kind = state["kind"]
        final = {"to": bundle.reply_to(kind), "subject": bundle.reply_subject(), "body": out.body}
        feedback: str | None = None
        intent: prefs_mod.IntentResult | None = None

        if resp["type"] == "accept":
            event = Decision(draft_id=state["draft_id"], label="accept", final_body=out.body)
        elif resp["type"] == "edit":
            body = resp["body"]
            final = {
                "to": resp["to"] or final["to"],
                "subject": resp["subject"] or final["subject"],
                "body": body,
            }
            diff = compute_diff(out.body, body)
            category, judged = None, None
            if diff:  # unchanged body: the human only touched recipients or subject
                verdict: EditVerdict = classify_edit(out.body, body, bundle, judge)
                category = verdict.category
                judged = judge_record(verdict, model_name(judge))
            event = Decision(
                draft_id=state["draft_id"],
                label="edit",
                final_body=body,
                edit_category=category,
                diff=diff,
                judge=judged,
            )
        elif resp["type"] == "response":
            intent = prefs_mod.label_text(resp["text"], model=intent_model)
            if intent.intent == "answer":
                feedback = resp["text"]
                event = Decision(draft_id=state["draft_id"], label="respond", feedback=feedback)
            else:
                # A reason to drop the thread or a standing rule, not an answer: Agent
                # Inbox's Ignore has no text field, so this is how the user says why.
                # Logged as an ignore, never re-drafted.
                event = Decision(draft_id=state["draft_id"], label="ignore", feedback=resp["text"])
        else:
            event = Decision(draft_id=state["draft_id"], label="ignore")

        row = repo.insert_decision(cn, event)
        if intent is not None:
            prefs_mod.record_label(cn, row.id, intent)
        if row.label in ("edit", "respond"):
            try_extract(cn, row.id, facts_model)  # best effort: never fails the decision
        return {
            "decision": row.model_dump(mode="json"),
            "final": final,
            "feedback": feedback,
        }

    def route(state: DraftState) -> str:
        label = state["decision"]["label"]
        if label == "respond" and state["round"] < MAX_ROUNDS:
            return "draft"
        return "gmail_apply"

    # --- Gmail drafts ---------------------------------------------------------------

    def _create(state: DraftState, to: list[str], subject: str, body: str) -> str:
        create = create_gmail_draft
        if create is None:
            from relay.gmail.drafts import create_reply_draft as create

        bundle = ctx.ContextBundle.from_state(state["bundle"])
        trigger = bundle.trigger_message(state["kind"])
        return create(
            email=bundle.account_email,
            provider_thread_id=bundle.provider_thread_id,
            to=to,
            subject=subject,
            body=body,
            in_reply_to_provider_message_id=trigger.provider_message_id if trigger else None,
        )

    def _delete(state: DraftState, gmail_id: str) -> None:
        delete = delete_gmail_draft
        if delete is None:
            from relay.gmail.drafts import delete_draft_if_exists as delete

        bundle = ctx.ContextBundle.from_state(state["bundle"])
        delete_tolerating_404(delete, bundle.account_email, gmail_id)

    def _account(state: DraftState) -> str:
        return ctx.ContextBundle.from_state(state["bundle"]).account_email

    def gmail_draft(state: DraftState) -> DraftState:
        """Save the draft just recorded as a Gmail draft in the thread. On a re-draft the
        previous round's Gmail draft is replaced. A Gmail failure here does not stop the
        card from being shown: the run goes on without a Gmail draft and accept/edit
        saves one."""
        cn = live()
        if state.get("skip_gmail"):
            return {"gmail_draft_id": None, "gmail_owner_id": None, "gmail_held": False}
        bundle = ctx.ContextBundle.from_state(state["bundle"])
        kind, draft_id = state["kind"], state["draft_id"]
        old_id, old_owner = state.get("gmail_draft_id"), state.get("gmail_owner_id")
        if _holds(state, DraftOutput.model_validate(state["draft"])):
            # Ask-first: the questions go to the user before any Gmail draft exists. A
            # Gmail draft from an earlier round is the one the user just sent back for
            # changes, so it goes too.
            try:
                if old_id:
                    _delete(state, old_id)
                    if old_owner:
                        log_gmail_draft(cn, old_owner, bundle.account_email, old_id, "deleted")
                log_gmail_draft(cn, draft_id, bundle.account_email, None, "held")
                return {"gmail_draft_id": None, "gmail_owner_id": None, "gmail_held": True}
            except Exception:
                log.exception("could not hold the Gmail draft for draft %s", draft_id)
        removed_old = False
        try:
            if old_id:
                _delete(state, old_id)
                removed_old = True
            new_id = _create(
                state,
                bundle.reply_to(kind),
                bundle.reply_subject(),
                DraftOutput.model_validate(state["draft"]).body,
            )
        except Exception:
            log.exception("could not save the Gmail draft for draft %s", draft_id)
            if not removed_old:
                return {"gmail_held": False}  # the previous Gmail draft (if any) is still live
            if old_owner:
                log_gmail_draft(cn, old_owner, bundle.account_email, old_id, "deleted")
            return {"gmail_draft_id": None, "gmail_owner_id": None, "gmail_held": False}
        if old_id and old_owner:
            log_gmail_draft(cn, old_owner, bundle.account_email, old_id, "deleted")
            log_gmail_draft(cn, draft_id, bundle.account_email, new_id, "replaced")
        else:
            log_gmail_draft(cn, draft_id, bundle.account_email, new_id, "created")
        return {"gmail_draft_id": new_id, "gmail_owner_id": draft_id, "gmail_held": False}

    def gmail_apply(state: DraftState) -> DraftState:
        """After the decision: accept keeps the Gmail draft (saving one if the earlier save
        failed), edit replaces it with the edited text, ignore (and a respond with no
        round left) deletes it. A held draft (ask-first) has no Gmail draft yet: accept and
        edit create it from the final body, ignore has nothing to delete and logs nothing."""
        cn = live()
        if state.get("skip_gmail"):
            return {}
        label, draft_id = state["decision"]["label"], state["draft_id"]
        account = _account(state)
        old_id = state.get("gmail_draft_id") or current_gmail_draft_id(cn, draft_id)

        if label in ("ignore", "respond"):
            if old_id:
                _delete(state, old_id)
                log_gmail_draft(cn, draft_id, account, old_id, "deleted")
            return {"gmail_draft_id": None, "gmail_owner_id": None, "gmail_held": False}

        if label == "accept" and old_id:
            return {}  # the Gmail draft is already in the thread; the user sends it from there
        final = state["final"]
        if old_id:
            _delete(state, old_id)
        new_id = _create(state, final["to"], final["subject"], final["body"])
        log_gmail_draft(cn, draft_id, account, new_id, "replaced" if old_id else "created")
        return {"gmail_draft_id": new_id, "gmail_owner_id": draft_id, "gmail_held": False}

    g = StateGraph(DraftState)
    g.add_node("gather", gather)
    g.add_node("draft", draft)
    g.add_node("record_draft", record_draft)
    g.add_node("gmail_draft", gmail_draft)
    g.add_node("review", review)
    g.add_node("apply_decision", apply_decision)
    g.add_node("gmail_apply", gmail_apply)
    g.add_edge(START, "gather")
    g.add_edge("gather", "draft")
    g.add_edge("draft", "record_draft")
    g.add_edge("record_draft", "gmail_draft")
    g.add_edge("gmail_draft", "review")
    g.add_edge("review", "apply_decision")
    g.add_conditional_edges(
        "apply_decision", route, {"gmail_apply": "gmail_apply", "draft": "draft"}
    )
    g.add_edge("gmail_apply", END)
    return g.compile(checkpointer=checkpointer)


@functools.cache
def _default_graph():
    from relay import db
    from relay.drafting.model import AnthropicFactsModel
    from relay.drafting.rubric import AnthropicRubricModel

    return build_graph(
        db.connect(),
        rubric_model=AnthropicRubricModel(),
        facts_model=AnthropicFactsModel(),
        reconnect=db.connect,
    )


def graph():
    """Graph factory for `langgraph dev` (see /langgraph.json).

    The server loads this module by file path and reads the `graph` attribute from its
    namespace, so it cannot be a lazy module attribute; a factory function is the form
    it supports for graphs that need a database connection. The connection comes from
    settings on first use and the checkpointer is left to the server.
    """
    return _default_graph()
