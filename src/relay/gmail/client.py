"""Thin wrapper over the Gmail discovery service for one account."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from googleapiclient.discovery import build

from relay.gmail.auth import load_credentials

_RETRIES = 8  # googleapiclient backs off exponentially on 429 and 5xx; 8 tries spans a few minutes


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
            resp = (
                self.service.users()
                .threads()
                .list(userId="me", q=query, maxResults=100, pageToken=page_token)
                .execute(num_retries=_RETRIES)
            )
            for item in resp.get("threads", []):
                yield item["id"]
            pages += 1
            page_token = resp.get("nextPageToken")
            if not page_token or (max_pages is not None and pages >= max_pages):
                return

    def get_thread(self, thread_id: str) -> dict[str, Any]:
        return (
            self.service.users()
            .threads()
            .get(userId="me", id=thread_id, format="full")
            .execute(num_retries=_RETRIES)
        )
