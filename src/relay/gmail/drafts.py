"""Create, list and delete Gmail DRAFTS for an account.

# NO-SEND RULE: this module creates drafts only. `users.messages.send` and
# `users.drafts.send` must never be called anywhere in this repo. The
# `gmail.compose` scope would permit it, so the guarantee is a code rule;
# tests/test_gmail_drafts.py scans src/relay and fails if a `.send(` call appears.

A draft is built as an RFC 2822 message, base64url-encoded, and handed to
`users.drafts.create` with the thread id so Gmail files it in the conversation.
"""

from __future__ import annotations

import base64
from email.message import EmailMessage
from typing import Any

from relay.gmail.client import GmailClient

_THREAD_HEADERS = ["Message-ID", "References"]


def _header(message: dict[str, Any], name: str) -> str | None:
    wanted = name.lower()
    for h in (message.get("payload") or {}).get("headers") or []:
        if h.get("name", "").lower() == wanted and h.get("value"):
            return str(h["value"]).strip()
    return None


def _reply_subject(subject: str) -> str:
    stripped = subject.strip()
    if stripped.lower().startswith("re:"):
        return stripped
    return f"Re: {stripped}"


def build_raw_message(
    to: list[str],
    subject: str,
    body: str,
    cc: list[str] | None = None,
    in_reply_to: str | None = None,
    references: str | None = None,
    is_reply: bool = False,
) -> str:
    """Return the base64url-encoded RFC 2822 message (no network)."""
    msg = EmailMessage()
    msg["To"] = ", ".join(to)
    if cc:
        msg["Cc"] = ", ".join(cc)
    msg["Subject"] = _reply_subject(subject) if is_reply else subject
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = f"{references} {in_reply_to}" if references else in_reply_to
    msg.set_content(body)
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


def create_reply_draft(
    email: str,
    provider_thread_id: str,
    to: list[str],
    subject: str,
    body: str,
    in_reply_to_provider_message_id: str | None = None,
    cc: list[str] | None = None,
    client: Any = None,
) -> str:
    """Create a reply DRAFT in a thread and return the Gmail draft id. Never sends."""
    client = client or GmailClient.for_account(email)
    in_reply_to: str | None = None
    references: str | None = None
    if in_reply_to_provider_message_id:
        parent = client.get_message_metadata(in_reply_to_provider_message_id, _THREAD_HEADERS)
        in_reply_to = _header(parent, "Message-ID")
        references = _header(parent, "References")
    raw = build_raw_message(
        to=to,
        subject=subject,
        body=body,
        cc=cc,
        in_reply_to=in_reply_to,
        references=references,
        is_reply=True,
    )
    draft = client.create_draft(provider_thread_id, raw)
    return str(draft["id"])


def delete_draft(email: str, draft_id: str, client: Any = None) -> None:
    """Delete a draft (cleanup). Removes only the draft; nothing is sent."""
    client = client or GmailClient.for_account(email)
    client.delete_draft(draft_id)


def is_not_found(exc: BaseException) -> bool:
    """True for an HTTP 404 from Gmail (an HttpError, or anything carrying a 404 status)."""
    resp = getattr(exc, "resp", None)
    for status in (getattr(resp, "status", None), getattr(exc, "status_code", None),
                   getattr(exc, "code", None)):  # fmt: skip
        if status == 404:
            return True
    return False


def delete_draft_if_exists(email: str, draft_id: str, client: Any = None) -> bool:
    """Delete a draft; a draft that is already gone (404) is fine. Returns True if deleted.

    Gmail removes a draft itself when the user sends it, so a 404 is the normal outcome
    for a draft the user sent from Gmail. Removes only the draft; nothing is sent.
    """
    client = client or GmailClient.for_account(email)
    try:
        client.delete_draft(draft_id)
    except Exception as exc:  # noqa: BLE001 - only 404 is tolerated, the rest re-raises
        if is_not_found(exc):
            return False
        raise
    return True


def replace_reply_draft(
    email: str,
    old_draft_id: str | None,
    *,
    provider_thread_id: str,
    to: list[str],
    subject: str,
    body: str,
    in_reply_to_provider_message_id: str | None = None,
    cc: list[str] | None = None,
    client: Any = None,
) -> str:
    """Delete the old Gmail draft (a 404 is fine), create a new reply draft, return its id."""
    client = client or GmailClient.for_account(email)
    if old_draft_id:
        delete_draft_if_exists(email, old_draft_id, client=client)
    return create_reply_draft(
        email=email,
        provider_thread_id=provider_thread_id,
        to=to,
        subject=subject,
        body=body,
        in_reply_to_provider_message_id=in_reply_to_provider_message_id,
        cc=cc,
        client=client,
    )


def list_drafts(email: str, client: Any = None) -> list[dict[str, Any]]:
    """Return `[{id, message_id, thread_id, snippet}]` for the account's drafts."""
    client = client or GmailClient.for_account(email)
    out: list[dict[str, Any]] = []
    for stub in client.list_drafts():
        # drafts.list returns only ids; drafts.get supplies the snippet.
        full = client.get_draft(stub["id"])
        message = full.get("message") or stub.get("message") or {}
        out.append(
            {
                "id": stub["id"],
                "message_id": message.get("id"),
                "thread_id": message.get("threadId"),
                "snippet": message.get("snippet", ""),
            }
        )
    return out
