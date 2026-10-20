"""Thin wrapper over the Gmail discovery service for one account."""

from __future__ import annotations

import ssl
import time
from collections.abc import Callable, Iterator
from typing import Any

import httplib2
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from relay.gmail.auth import load_credentials

_RETRIES = 8  # googleapiclient backs off exponentially on 429 and 5xx; 8 tries spans a few minutes


_TRANSPORT_ATTEMPTS = 6
_TRANSPORT_WAIT_SECONDS = 20
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


def _with_transport_retry(call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run an API call, waiting out network drops and rate limits.

    googleapiclient's own ``num_retries`` backs off for a few seconds at most; a
    dropped Wi-Fi link or a sustained quota block outlasts that. This outer loop
    waits ``_TRANSPORT_WAIT_SECONDS`` × attempt between tries, so a sync pauses
    for a few minutes instead of dying mid-run.
    """
    last: Exception | None = None
    for attempt in range(1, _TRANSPORT_ATTEMPTS + 1):
        try:
            return call()
        except HttpError as exc:
            if exc.resp.status not in _RETRYABLE_STATUSES:
                raise
            last = exc
        except (httplib2.ServerNotFoundError, ssl.SSLError, OSError) as exc:
            last = exc
        if attempt < _TRANSPORT_ATTEMPTS:
            time.sleep(_TRANSPORT_WAIT_SECONDS * attempt)
    assert last is not None
    raise last


class GmailClient:
    def __init__(self, service: Any, email: str) -> None:
        self.service = service
        self.email = email

    @classmethod
    def for_account(cls, email: str) -> GmailClient:
        creds = load_credentials(email)
        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        return cls(service, email)

    def list_thread_ids(self, query: str, max_pages: int | None = None) -> Iterator[str]:
        """Yield thread ids matching a Gmail search query, newest first."""
        page_token: str | None = None
        pages = 0
        while True:
            req = (
                self.service.users()
                .threads()
                .list(userId="me", q=query, maxResults=100, pageToken=page_token)
            )
            resp = _with_transport_retry(lambda req=req: req.execute(num_retries=_RETRIES))
            for item in resp.get("threads", []):
                yield item["id"]
            pages += 1
            page_token = resp.get("nextPageToken")
            if not page_token or (max_pages is not None and pages >= max_pages):
                return

    def get_thread(self, thread_id: str) -> dict[str, Any]:
        req = self.service.users().threads().get(userId="me", id=thread_id, format="full")
        return _with_transport_retry(lambda: req.execute(num_retries=_RETRIES))

    def get_profile(self) -> dict[str, Any]:
        """The mailbox profile: emailAddress, messagesTotal, threadsTotal and historyId."""
        req = self.service.users().getProfile(userId="me")
        return _with_transport_retry(lambda: req.execute(num_retries=_RETRIES))

    def list_history(self, start_history_id: str, page_token: str | None = None) -> dict[str, Any]:
        """One page of mailbox changes after `start_history_id`.

        Raises ``HttpError`` with status 404 when the id is too old (Gmail keeps
        roughly a week); the caller falls back to a window search.
        """
        req = (
            self.service.users()
            .history()
            .list(
                userId="me",
                startHistoryId=start_history_id,
                historyTypes=["messageAdded", "labelAdded", "labelRemoved"],
                pageToken=page_token,
            )
        )
        return _with_transport_retry(lambda: req.execute(num_retries=_RETRIES))

    def get_message(self, message_id: str, format: str = "minimal") -> dict[str, Any]:  # noqa: A002
        """Fetch one message; ``minimal`` returns just ids, labels and snippet (cheap)."""
        req = self.service.users().messages().get(userId="me", id=message_id, format=format)
        return _with_transport_retry(lambda: req.execute(num_retries=_RETRIES))

    def get_message_metadata(self, message_id: str, headers: list[str]) -> dict[str, Any]:
        """Fetch one message with only the named headers (format=metadata)."""
        req = (
            self.service.users()
            .messages()
            .get(userId="me", id=message_id, format="metadata", metadataHeaders=headers)
        )
        return _with_transport_retry(lambda: req.execute(num_retries=_RETRIES))

    def create_draft(self, thread_id: str, raw: str) -> dict[str, Any]:
        """Create a Gmail DRAFT in a thread from a base64url RFC 2822 message. Never sends."""
        body = {"message": {"threadId": thread_id, "raw": raw}}
        req = self.service.users().drafts().create(userId="me", body=body)
        return _with_transport_retry(lambda: req.execute(num_retries=_RETRIES))

    def delete_draft(self, draft_id: str) -> dict[str, Any]:
        req = self.service.users().drafts().delete(userId="me", id=draft_id)
        return _with_transport_retry(lambda: req.execute(num_retries=_RETRIES) or {})

    def list_drafts(self) -> list[dict[str, Any]]:
        """Return every draft stub (id and message ref), following pagination."""
        out: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            req = (
                self.service.users()
                .drafts()
                .list(userId="me", maxResults=100, pageToken=page_token)
            )
            resp = _with_transport_retry(lambda req=req: req.execute(num_retries=_RETRIES))
            out.extend(resp.get("drafts", []))
            page_token = resp.get("nextPageToken")
            if not page_token:
                return out

    def get_draft(self, draft_id: str) -> dict[str, Any]:
        req = self.service.users().drafts().get(userId="me", id=draft_id, format="metadata")
        return _with_transport_retry(lambda: req.execute(num_retries=_RETRIES))
