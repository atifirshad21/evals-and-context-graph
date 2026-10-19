"""Pure functions that turn Gmail API thread payloads into plain data.

Nothing here touches the network or the database. `parse_thread` takes the JSON
returned by `users.threads.get(format='full')` and returns a `ThreadData` plus
one `MessageData` per message; `relay.gmail.sync` maps those onto the `Thread`
and `Message` models once it knows the database ids.
"""

from __future__ import annotations

import base64
import re
from datetime import UTC, datetime
from email.header import decode_header, make_header
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any

from pydantic import BaseModel

from relay.models import Direction

MAX_BODY_CHARS = 20_000


class ThreadData(BaseModel):
    provider_thread_id: str
    subject: str | None = None
    last_message_at: datetime | None = None


class MessageData(BaseModel):
    provider_message_id: str
    direction: Direction
    from_email: str | None = None
    to_emails: list[str] = []
    cc_emails: list[str] = []
    sent_at: datetime | None = None
    snippet: str | None = None
    body_text: str | None = None
    labels: list[str] = []
    raw: dict[str, Any]


# --- headers ----------------------------------------------------------------


def _headers(payload: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"name": h.get("name", ""), "value": h.get("value", "").replace("\x00", "")}
        for h in (payload.get("headers") or [])
    ]


def _header_values(headers: list[dict[str, str]], name: str) -> list[str]:
    wanted = name.lower()
    return [h["value"] for h in headers if h["name"].lower() == wanted]


def _decode_words(value: str) -> str:
    """Decode RFC 2047 encoded words ('=?UTF-8?B?...?=') if present."""
    try:
        return str(make_header(decode_header(value)))
    except Exception:  # noqa: BLE001 - malformed encoded words: keep the raw value
        return value


def parse_addresses(values: list[str]) -> list[str]:
    """Extract lowercase addresses from header values like 'Name <a@b.c>, d@e.f'.

    Order is preserved and duplicates are dropped. Entries without an '@'
    (for example 'undisclosed-recipients:;') are skipped.
    """
    out: list[str] = []
    for _name, addr in getaddresses(values):
        addr = addr.strip().lower()
        if "@" in addr and addr not in out:
            out.append(addr)
    return out


def _parse_sent_at(headers: list[dict[str, str]], internal_date: str | None) -> datetime | None:
    """When the message arrived, preferring Gmail's own receipt time.

    `internalDate` (ms since epoch) is set by Gmail, whereas the Date header is
    chosen by the sender and can be wrong or far in the future. The header is
    only a fallback for when `internalDate` is missing or unusable.
    """
    if internal_date:
        try:
            return datetime.fromtimestamp(int(internal_date) / 1000, tz=UTC)
        except (ValueError, OverflowError, OSError):
            pass
    for value in _header_values(headers, "Date"):
        try:
            parsed = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    return None


# --- bodies -----------------------------------------------------------------


class _TextExtractor(HTMLParser):
    """Minimal HTML to plain text: drops script/style, breaks lines on block tags."""

    _SKIP = {"script", "style", "head", "title"}
    _BREAK = {
        "br", "p", "div", "tr", "table", "ul", "ol", "li", "blockquote",
        "h1", "h2", "h3", "h4", "h5", "h6", "hr", "section", "article",
    }  # fmt: skip

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BREAK:
            self._parts.append("\n")
            if tag == "li":
                self._parts.append("- ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._BREAK:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self._BREAK:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts).replace("\xa0", " ")
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def html_to_text(html: str) -> str:
    extractor = _TextExtractor()
    extractor.feed(html)
    extractor.close()
    return extractor.text()


def _decode_body(part: dict[str, Any]) -> str:
    data = (part.get("body") or {}).get("data")
    if not data:
        return ""
    raw = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
    charset = "utf-8"
    for value in _header_values(_headers(part), "Content-Type"):
        match = re.search(r'charset="?([\w.:-]+)"?', value, re.IGNORECASE)
        if match:
            charset = match.group(1)
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _collect_text(part: dict[str, Any], plain: list[str], html: list[str]) -> None:
    """Walk a (possibly nested) MIME tree gathering inline text/plain and text/html."""
    mime = (part.get("mimeType") or "").lower()
    children = part.get("parts") or []
    if children:
        for child in children:
            _collect_text(child, plain, html)
        return
    if part.get("filename"):  # an attachment, even if it is text
        return
    if mime == "text/plain":
        plain.append(_decode_body(part))
    elif mime == "text/html":
        html.append(_decode_body(part))


def extract_body_text(payload: dict[str, Any]) -> str:
    """Plain-text body: text/plain if any part has it, else stripped text/html."""
    plain: list[str] = []
    html: list[str] = []
    _collect_text(payload, plain, html)
    text = "\n\n".join(p.strip() for p in plain if p.strip())
    if not text:
        text = "\n\n".join(html_to_text(h) for h in html if h.strip())
    # Postgres text columns cannot hold NUL bytes.
    return text.replace("\x00", "")[:MAX_BODY_CHARS]


def collect_mime_types(payload: dict[str, Any]) -> list[str]:
    """Distinct MIME types of every part in the payload tree, top level first.

    Lets callers recognise things the headers cannot show, e.g. a calendar
    invitation (a `text/calendar` part inside a multipart message).
    """
    seen: list[str] = []

    def walk(part: dict[str, Any]) -> None:
        mime = (part.get("mimeType") or "").strip().lower()
        if mime and mime not in seen:
            seen.append(mime)
        for child in part.get("parts") or []:
            walk(child)

    walk(payload)
    return seen


# --- messages and threads ----------------------------------------------------


def is_draft(message: dict[str, Any]) -> bool:
    return "DRAFT" in (message.get("labelIds") or [])


def parse_message(message: dict[str, Any], account_email: str) -> MessageData:
    payload = message.get("payload") or {}
    headers = _headers(payload)
    labels = list(message.get("labelIds") or [])

    from_list = parse_addresses(_header_values(headers, "From"))
    from_email = from_list[0] if from_list else None
    outbound = "SENT" in labels or (
        from_email is not None and from_email == account_email.strip().lower()
    )

    body = extract_body_text(payload)
    return MessageData(
        provider_message_id=message["id"],
        direction="outbound" if outbound else "inbound",
        from_email=from_email,
        to_emails=parse_addresses(_header_values(headers, "To")),
        cc_emails=parse_addresses(_header_values(headers, "Cc")),
        sent_at=_parse_sent_at(headers, message.get("internalDate")),
        snippet=(message.get("snippet") or "").replace("\x00", "") or None,
        body_text=body or None,
        labels=labels,
        # Deliberately small: ids, labels, headers and the MIME type list only,
        # never body parts.
        raw={
            "id": message["id"],
            "threadId": message.get("threadId"),
            "labelIds": labels,
            "historyId": message.get("historyId"),
            "internalDate": message.get("internalDate"),
            "headers": headers,
            "mime_types": collect_mime_types(payload),
        },
    )


def parse_thread(
    payload: dict[str, Any], account_email: str
) -> tuple[ThreadData, list[MessageData]]:
    """Parse a `users.threads.get(format='full')` response.

    Drafts (label `DRAFT`) are skipped entirely: they are unsent, and their From
    is the account itself, so they would otherwise be stored as outbound mail.
    """
    raw_messages = [m for m in (payload.get("messages") or []) if not is_draft(m)]
    messages = [parse_message(m, account_email) for m in raw_messages]

    subject: str | None = None
    for raw_message in raw_messages:
        values = _header_values(_headers(raw_message.get("payload") or {}), "Subject")
        if values and values[0].strip():
            subject = _decode_words(values[0]).strip()
            break

    dates = [m.sent_at for m in messages if m.sent_at is not None]
    thread = ThreadData(
        provider_thread_id=payload["id"],
        subject=subject,
        last_message_at=max(dates) if dates else None,
    )
    return thread, messages
