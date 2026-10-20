"""Deterministic, zero-cost triage pre-filter.

Runs before any model call. `apply_rules` returns a `RuleResult` when a rule
decides the message, or None to hand it to the model. Rules run in order and
the first match wins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from relay.models import Message, TriageLabel
from relay.triage.context import normalize_email

PROMO_LABELS = frozenset({"CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL", "CATEGORY_FORUMS"})
UPDATES_LABEL = "CATEGORY_UPDATES"

_AUTOMATED_LOCAL_PART = re.compile(
    r"^(no[-_.]?reply|do[-_.]?not[-_.]?reply|notifications?|mailer-daemon)([+._-].*)?$"
)

# Phrases that suggest a person may need to act on a message. When one appears in the
# subject or the first GATE_BODY_CHARS of the body, the automated-sender,
# List-Unsubscribe and Updates-label rules stand down and the model decides: a
# "no-reply" address still sends "Online Interview Request" mail that the user has to
# answer. Matching is
# case-insensitive with a leading word boundary (so "interviews" and "scheduled"
# match, "unrequested" does not). Over-matching only costs a model call.
ACTION_PHRASES: tuple[str, ...] = (
    "interview",
    "action required",
    "action needed",
    "please respond",
    "please reply",
    "please confirm",
    "respond by",
    "reply by",
    "schedule",
    "your application",
    "offer letter",
    "next steps",
    "requested",
    "awaiting your",
)
GATE_BODY_CHARS = 600
_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (phrase, re.compile(r"\b" + r"\s+".join(map(re.escape, phrase.split())), re.IGNORECASE))
    for phrase in ACTION_PHRASES
)

_INVITE_SUBJECT_PREFIXES = (
    "invitation:",
    "updated invitation:",
    "accepted:",
    "declined:",
    "tentatively accepted:",
)
_CALENDAR_MIME_TYPES = frozenset({"text/calendar", "application/ics"})

# Gmail refreshes `labels` on every sync, so a stored message carries today's
# IMPORTANT / STARRED / user labels, which record what the user did later. Only
# labels that exist when a message arrives may reach the rules or the model.
_ARRIVAL_LABELS = frozenset({"INBOX", "SENT", "DRAFT", "SPAM", "TRASH"})
_ARRIVAL_LABEL_PREFIX = "CATEGORY_"

RULE_PROMO_LABEL = "rule:promo_label"
RULE_AUTOMATED_SENDER = "rule:automated_sender"
RULE_LIST_UNSUBSCRIBE = "rule:list_unsubscribe"
RULE_CALENDAR = "rule:calendar"
RULE_UPDATES_UNKNOWN = "rule:updates_unknown_sender"
RULES_VERSION = "triage-rules-v5"

# Recorded in the trajectory `gate` when a known sender's bulk-looking mail (promo
# label or List-Unsubscribe header) is handed to the model instead of being ignored.
KNOWN_SENDER_OVERRIDE = "known sender overrides bulk label"


def arrival_labels(labels: list[str] | None) -> list[str]:
    """The labels Gmail applies on arrival (CATEGORY_*, INBOX, SENT, DRAFT, SPAM, TRASH).

    Everything else (IMPORTANT, STARRED, user labels, UNREAD...) can reflect later
    user behaviour, so it is dropped to keep replayed history free of future leakage.
    """
    return [
        label
        for label in labels or []
        if label.startswith(_ARRIVAL_LABEL_PREFIX) or label in _ARRIVAL_LABELS
    ]


@dataclass(frozen=True)
class TriageContext:
    """Facts about the message that the rules (and the prompt) need.

    `subject` is the thread subject. `messages` has no subject column, so the
    message's own Subject header in `raw` is preferred (see `subject_of`) and this
    is only the fallback when the header is absent.
    """

    sender_known: bool = False
    prior_outbound_in_thread: int = 0
    thread_has_known_inbound: bool = False
    subject: str | None = None

    def flags(self) -> dict[str, Any]:
        """The ctx block logged in the trajectory (no subject: it is other people's mail)."""
        return {
            "sender_known": self.sender_known,
            "prior_outbound_in_thread": self.prior_outbound_in_thread,
            "thread_has_known_inbound": self.thread_has_known_inbound,
        }


@dataclass(frozen=True)
class RuleResult:
    label: TriageLabel
    reason: str
    rule_id: str
    # The action phrase the gate matched, if any (see `has_action_phrase`).
    gate: str | None = None


def raw_headers(raw: dict[str, Any] | None) -> dict[str, str]:
    """Lowercased header map from a raw Gmail-style payload.

    Understands `raw["headers"]` and `raw["payload"]["headers"]`, each either a
    {name: value} dict or a list of {"name": ..., "value": ...}.
    """
    if not isinstance(raw, dict):
        return {}
    candidates = [raw.get("headers")]
    payload = raw.get("payload")
    if isinstance(payload, dict):
        candidates.append(payload.get("headers"))
    out: dict[str, str] = {}
    for headers in candidates:
        if isinstance(headers, dict):
            for key, value in headers.items():
                out.setdefault(str(key).lower(), str(value))
        elif isinstance(headers, list):
            for item in headers:
                if isinstance(item, dict) and "name" in item:
                    out.setdefault(str(item["name"]).lower(), str(item.get("value", "")))
    return out


def subject_of(msg: Message, ctx: TriageContext) -> str:
    """The message's own Subject header, else the thread subject.

    The thread subject is the first message's, so using it would classify a reply
    in an "Invitation:" thread as calendar traffic.
    """
    return (raw_headers(msg.raw).get("subject") or ctx.subject or "").strip()


def has_action_phrase(subject: str | None, body: str | None) -> str | None:
    """The first `ACTION_PHRASES` entry found in the subject or the first
    `GATE_BODY_CHARS` characters of the body, else None."""
    text = f"{subject or ''}\n{(body or '')[:GATE_BODY_CHARS]}"
    for phrase, pattern in _ACTION_PATTERNS:
        if pattern.search(text):
            return phrase
    return None


def is_automated_sender(from_email: str | None) -> bool:
    """True when the sender looks like a no-reply / notifications / mailer-daemon address."""
    addr = normalize_email(from_email)
    local = addr.split("@", 1)[0] if addr else ""
    return bool(local and _AUTOMATED_LOCAL_PART.match(local))


def action_gate(msg: Message, ctx: TriageContext) -> str | None:
    """The action phrase found in this message's subject / opening body, if any."""
    return has_action_phrase(subject_of(msg, ctx), msg.body_text or msg.snippet)


def _has_calendar_part(raw: dict[str, Any] | None) -> bool:
    """True when `raw["mime_types"]` (every part MIME type, from Gmail sync) has a calendar part."""
    if not isinstance(raw, dict):
        return False
    mime_types = raw.get("mime_types")
    if not isinstance(mime_types, list):
        return False
    return any(
        isinstance(item, str) and item.split(";", 1)[0].strip().lower() in _CALENDAR_MIME_TYPES
        for item in mime_types
    )


def _bulk_signal(msg: Message) -> bool:
    """True when the message carries a bulk-mail signal that would silently `ignore` it:
    a promo / social / forums label, or a List-Unsubscribe header."""
    return bool(
        set(arrival_labels(msg.labels)) & PROMO_LABELS or "list-unsubscribe" in raw_headers(msg.raw)
    )


def known_sender_override(msg: Message, ctx: TriageContext) -> str | None:
    """`KNOWN_SENDER_OVERRIDE` when a known sender's bulk-looking mail skipped the
    ignore rules and falls through to the model, else None.

    Sequencing tools (recruiters, sales outreach) send real personal mail that Gmail
    files under Promotions. A person the user has already written to must never be
    silently ignored on that evidence alone.
    """
    return KNOWN_SENDER_OVERRIDE if ctx.sender_known and _bulk_signal(msg) else None


def apply_rules(msg: Message, ctx: TriageContext) -> RuleResult | None:
    labels = set(arrival_labels(msg.labels))
    gate = action_gate(msg, ctx)
    gate_note = f' (action phrase "{gate}" seen)' if gate else ""

    # 1. Gmail already filed it as promotions / social / forums. Not for a known
    #    sender: the user has written to them before, so the model decides.
    hit = sorted(labels & PROMO_LABELS)
    if hit and not ctx.sender_known:
        return RuleResult(
            "ignore", f"Gmail labelled this {hit[0]}, so it is bulk mail.", RULE_PROMO_LABEL
        )

    # 2. Automated sender or bulk-mail header, unless a known person or the action
    #    gate is open. An automated sender is only ever a notify: `ignore` is silent,
    #    so a wrong call is invisible.
    if not ctx.sender_known and gate is None:
        if is_automated_sender(msg.from_email):
            return RuleResult(
                "notify",
                f"Sender {normalize_email(msg.from_email)} is an automated no-reply style "
                "address and the text has no action phrase.",
                RULE_AUTOMATED_SENDER,
            )
        if "list-unsubscribe" in raw_headers(msg.raw):
            return RuleResult(
                "ignore",
                "Message carries a List-Unsubscribe header, so it is mailing-list mail.",
                RULE_LIST_UNSUBSCRIBE,
            )

    # 3. Calendar traffic: worth knowing, nothing to reply to. Not gated on a known
    #    sender: an invite from a known person is still a notify.
    subject = subject_of(msg, ctx)
    lowered = subject.lower()
    if any(lowered.startswith(prefix) for prefix in _INVITE_SUBJECT_PREFIXES):
        return RuleResult(
            "notify",
            f'Subject "{subject[:60]}" is a calendar invitation or response{gate_note}.',
            RULE_CALENDAR,
            gate,
        )
    if _has_calendar_part(msg.raw):
        return RuleResult(
            "notify",
            f"Message carries a calendar (text/calendar) part{gate_note}.",
            RULE_CALENDAR,
            gate,
        )

    # 4. Gmail "Updates" from someone we do not know, unless the action gate is open:
    #    ATS mail ("Online Interview Request") lands in Updates and needs an answer.
    #    The gate phrase is still recorded by the graph.
    if UPDATES_LABEL in labels and not ctx.sender_known and gate is None:
        return RuleResult(
            "notify",
            "Gmail labelled this CATEGORY_UPDATES and the sender is not a known person "
            "and the text has no action phrase.",
            RULE_UPDATES_UNKNOWN,
        )

    return None
