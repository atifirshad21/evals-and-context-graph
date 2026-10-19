"""Deterministic, zero-cost triage pre-filter.

Runs before any model call. `apply_rules` returns a `RuleResult` when a rule
decides the message, or None to hand it to the model. Rules run in order and
the first match wins.
"""

from __future__ import annotations

import json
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
_INVITE_SUBJECT_PREFIXES = (
    "invitation:",
    "updated invitation:",
    "accepted:",
    "declined:",
    "tentatively accepted:",
)
_CALENDAR_MIME_MARKERS = ("text/calendar", "application/ics")

RULE_PROMO_LABEL = "rule:promo_label"
RULE_AUTOMATED_SENDER = "rule:automated_sender"
RULE_LIST_UNSUBSCRIBE = "rule:list_unsubscribe"
RULE_CALENDAR = "rule:calendar"
RULE_UPDATES_UNKNOWN = "rule:updates_unknown_sender"
RULES_VERSION = "triage-rules-v1"


@dataclass(frozen=True)
class TriageContext:
    """Facts about the message that the rules (and the prompt) need.

    `subject` is carried here because `messages` has no subject column: it comes
    from the thread row (falling back to the Subject header in `raw`).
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
    return (ctx.subject or raw_headers(msg.raw).get("subject") or "").strip()


def _has_calendar_hint(raw: dict[str, Any] | None) -> bool:
    if not raw:
        return False
    try:
        blob = json.dumps(raw, default=str).lower()
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return False
    return any(marker in blob for marker in _CALENDAR_MIME_MARKERS)


def apply_rules(msg: Message, ctx: TriageContext) -> RuleResult | None:
    labels = set(msg.labels or [])

    # 1. Gmail already filed it as promotions / social / forums.
    hit = sorted(labels & PROMO_LABELS)
    if hit:
        return RuleResult(
            "ignore", f"Gmail labelled this {hit[0]}, so it is bulk mail.", RULE_PROMO_LABEL
        )

    # 2. Automated sender or bulk-mail header, unless a known person.
    if not ctx.sender_known:
        addr = normalize_email(msg.from_email)
        local = addr.split("@", 1)[0] if addr else ""
        if local and _AUTOMATED_LOCAL_PART.match(local):
            return RuleResult(
                "ignore",
                f"Sender {addr} is an automated no-reply style address.",
                RULE_AUTOMATED_SENDER,
            )
        if "list-unsubscribe" in raw_headers(msg.raw):
            return RuleResult(
                "ignore",
                "Message carries a List-Unsubscribe header, so it is mailing-list mail.",
                RULE_LIST_UNSUBSCRIBE,
            )

    # 3. Calendar traffic: worth knowing, nothing to reply to.
    subject = subject_of(msg, ctx)
    lowered = subject.lower()
    if any(lowered.startswith(prefix) for prefix in _INVITE_SUBJECT_PREFIXES):
        return RuleResult(
            "notify",
            f'Subject "{subject[:60]}" is a calendar invitation or response.',
            RULE_CALENDAR,
        )
    if _has_calendar_hint(msg.raw):
        return RuleResult(
            "notify", "Message carries a calendar (text/calendar) part.", RULE_CALENDAR
        )

    # 4. Gmail "Updates" from someone we do not know.
    if UPDATES_LABEL in labels and not ctx.sender_known:
        return RuleResult(
            "notify",
            "Gmail labelled this CATEGORY_UPDATES and the sender is not a known person.",
            RULE_UPDATES_UNKNOWN,
        )

    return None
