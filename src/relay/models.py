"""Pydantic models mirroring the database rows.

Database-generated fields (`id`, `created_at`) default to None on input and are
populated on the models the repo helpers return.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel

TriageLabel = Literal["ignore", "notify", "draft_reply", "draft_followup"]
DraftKind = Literal["reply", "followup"]
Prediction = Literal["accept", "edit", "rewrite"]
DecisionLabel = Literal["accept", "edit", "respond", "ignore"]
EditCategory = Literal["style_tone", "missing_context"]
DecisionSource = Literal["inbox", "backfill"]
OutcomeKind = Literal["replied", "meeting_booked", "no_reply_7d", "no_reply_14d"]
MissDetection = Literal["manual_reply", "digest_flag"]
Direction = Literal["inbound", "outbound"]


class _Row(BaseModel):
    id: UUID | None = None


# --- reference rows -------------------------------------------------------


class Account(_Row):
    email: str
    provider: str = "gmail"
    display_name: str | None = None
    created_at: datetime | None = None


class Person(_Row):
    name: str | None = None
    company: str | None = None
    primary_email: str | None = None
    raw: dict[str, Any] | None = None  # message / meeting counts from `relay people resolve`
    created_at: datetime | None = None


class Thread(_Row):
    account_id: UUID
    provider_thread_id: str
    subject: str | None = None
    last_message_at: datetime | None = None


class Message(_Row):
    thread_id: UUID
    account_id: UUID
    provider_message_id: str
    direction: Direction | None = None
    from_email: str | None = None
    to_emails: list[str] | None = None
    cc_emails: list[str] | None = None
    sent_at: datetime | None = None
    snippet: str | None = None
    body_text: str | None = None
    labels: list[str] | None = None
    raw: dict[str, Any] | None = None


class Meeting(_Row):
    source: str = "granola"
    source_id: str | None = None
    title: str | None = None
    meeting_at: datetime | None = None
    participant_emails: list[str] | None = None
    summary_md: str | None = None
    transcript_md: str | None = None
    raw: dict[str, Any] | None = None


MeetingFactKind = Literal[
    "decision", "commitment_user", "commitment_them", "open_question", "next_step", "fact"
]


# --- append-only event rows ----------------------------------------------


class TriageDecision(_Row):
    message_id: UUID
    account_id: UUID
    label: TriageLabel
    reason: str | None = None
    confidence: float | None = None
    model: str | None = None
    prompt_version: str | None = None
    trajectory: dict[str, Any] | list[Any] | None = None
    created_at: datetime | None = None


class Draft(_Row):
    thread_id: UUID
    trigger_message_id: UUID | None = None
    kind: DraftKind
    body: str
    rationale: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    trajectory: dict[str, Any] | list[Any] | None = None
    predicted_decision: Prediction | None = None
    prediction_confidence: float | None = None
    created_at: datetime | None = None


class Decision(_Row):
    draft_id: UUID
    label: DecisionLabel
    final_body: str | None = None
    edit_category: EditCategory | None = None
    feedback: str | None = None
    diff: dict[str, Any] | list[Any] | None = None
    judge: dict[str, Any] | None = None  # edit judge verdict (see migration 0003)
    source: DecisionSource = "inbox"
    created_at: datetime | None = None


class Outcome(_Row):
    thread_id: UUID
    draft_id: UUID | None = None
    kind: OutcomeKind
    observed_at: datetime | None = None
    evidence: dict[str, Any] | list[Any] | None = None
    created_at: datetime | None = None


class MeetingFact(_Row):
    meeting_id: UUID
    kind: MeetingFactKind
    text: str
    attributed_to: str | None = None
    due_hint: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    created_at: datetime | None = None


class TriageMiss(_Row):
    message_id: UUID
    detected_via: MissDetection
    created_at: datetime | None = None


class PersonMemory(_Row):
    person_id: UUID
    version: int | None = None  # assigned by the repo: the next version for the person
    page_md: str
    sources: dict[str, Any] = {}
    model: str | None = None
    prompt_version: str | None = None
    created_at: datetime | None = None
