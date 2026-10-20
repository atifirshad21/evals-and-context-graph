"""Triage prompt, structured output schema and payload builder."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from relay import preferences as prefs_mod
from relay.models import Message
from relay.triage.rules import TriageContext, arrival_labels, is_automated_sender, subject_of

PROMPT_VERSION = "triage-v4"

BODY_CHAR_LIMIT = 4_000
THREAD_CONTEXT_MESSAGES = 5
LINE_CHAR_LIMIT = 160

AUTOMATED_SENDER_NOTE = (
    "Sender is an automated address; decide whether the content needs a human reply "
    "(for example an interview scheduling request) or is only a notification."
)

SYSTEM_PROMPT = """\
You triage the inbox of one person, the mailbox owner ("the user"). For each inbound \
email you decide what the user should do about it, choosing exactly one label:

- ignore: newsletters, promotions, marketing, automated notifications, receipts-of-nothing, \
cold bulk outreach. Nothing the user needs to see.
- notify: worth knowing but no reply is needed. Examples: calendar invites and responses, \
job rejections or application updates, receipts and shipping confirmations, security or \
billing notices, FYI messages.
- draft_reply: a real person is waiting on the user. A direct question, a request, a \
scheduling ask, an introduction that expects a response, or a follow-up on a conversation \
the user is part of.

Guidance:
- The decisive question is whether someone is waiting for the user to write back. If yes, \
draft_reply, even when the message is short or polite.
- Sender familiarity matters. A known person (someone the user has emailed before) writing \
directly is much more likely to need a reply than an unknown sender.
- A thread where the user has already replied several times and the latest message is a \
simple acknowledgement ("thanks", "sounds good") usually needs no reply: notify.
- Cold sales outreach from an unknown sender is ignore unless it clearly refers to \
something specific the user did.
- Wrongly ignoring an email someone is waiting on is the costly mistake. When torn \
between ignore and notify, choose notify. When torn between notify and draft_reply, \
choose draft_reply only if there is a concrete ask.
- Only the text provided is evidence. Do not invent facts about the sender.

Respond with the three fields only:
- label: one of ignore, notify, draft_reply.
- reason: ONE sentence that names the specific evidence (a phrase from the message, the \
sender, or a thread fact) that led to the label.
- confidence: a number from 0 to 1 for how sure you are the label is right.
"""


class TriageOutput(BaseModel):
    """Structured model output. `draft_followup` is deliberately not allowed here:
    it is produced only by the silence detector."""

    label: Literal["ignore", "notify", "draft_reply"]
    reason: str
    confidence: float


@dataclass(frozen=True)
class PromptPayload:
    """Everything a model needs: `system` and `user` are ready to send."""

    system: str
    user: str
    prompt_version: str = PROMPT_VERSION


def _fmt_date(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%d %H:%M UTC") if value else "unknown date"


def _one_line(text: str | None, limit: int = LINE_CHAR_LIMIT) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _thread_line(m: Message) -> str:
    who = "user" if m.direction == "outbound" else (m.from_email or "unknown")
    arrow = "user sent" if m.direction == "outbound" else f"from {who}"
    date = m.sent_at.strftime("%Y-%m-%d") if m.sent_at else "????-??-??"
    return f"- {date} {arrow}: {_one_line(m.snippet or m.body_text)}"


PREFERENCES_NOTE = (
    "If the user has said this kind of message should not get a draft, prefer notify."
)


def build_payload(
    msg: Message,
    ctx: TriageContext,
    thread_context: list[Message],
    preferences: list[prefs_mod.Preference] | None = None,
) -> PromptPayload:
    """Render the user turn. `thread_context` is the messages that precede `msg`
    in its thread (oldest first); only the last five are shown. `preferences` is what the
    user has told the agent (account-level, this sender's items first); the block is left
    out when there are none."""
    body = (msg.body_text or msg.snippet or "").strip()
    truncated = len(body) > BODY_CHAR_LIMIT
    body = body[:BODY_CHAR_LIMIT] + ("\n[body truncated]" if truncated else "")

    recent = thread_context[-THREAD_CONTEXT_MESSAGES:]
    thread_block = "\n".join(_thread_line(m) for m in recent) if recent else "(first message)"

    automated_line = f"\n{AUTOMATED_SENDER_NOTE}" if is_automated_sender(msg.from_email) else ""

    rendered = prefs_mod.render(preferences or [])
    preferences_block = (
        f"\n\n<user_preferences>\n{rendered}\n{PREFERENCES_NOTE}\n</user_preferences>"
        if rendered
        else ""
    )

    user = f"""\
<message>
From: {msg.from_email or "unknown"}
To: {", ".join(msg.to_emails or []) or "unknown"}
Subject: {subject_of(msg, ctx) or "(no subject)"}
Date: {_fmt_date(msg.sent_at)}
Gmail labels: {", ".join(arrival_labels(msg.labels)) or "none"}

{body or "(empty body)"}
</message>

<recent_thread_messages oldest_first="true">
{thread_block}
</recent_thread_messages>

<context>
sender_is_known_person: {str(ctx.sender_known).lower()}
prior_user_messages_in_thread: {ctx.prior_outbound_in_thread}
thread_has_inbound_from_known_person: {str(ctx.thread_has_known_inbound).lower()}{automated_line}
</context>{preferences_block}"""
    return PromptPayload(system=SYSTEM_PROMPT, user=user)
