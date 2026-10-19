"""Pure parsing tests for relay.gmail.parse. No network, no database."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path

from relay.gmail.parse import MAX_BODY_CHARS, html_to_text, parse_addresses, parse_thread

FIXTURES = Path(__file__).parent / "fixtures" / "gmail"
ME = "me@example.test"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def parse_single(name: str, account: str = ME):
    message = load(name)
    thread, messages = parse_thread({"id": message["threadId"], "messages": [message]}, account)
    assert len(messages) == 1
    return thread, messages[0]


def _b64(text: str, enc: str = "utf-8") -> str:
    import base64

    return base64.urlsafe_b64encode(text.encode(enc)).decode().rstrip("=")


def test_plain_text_message():
    thread, m = parse_single("plain_text.json")
    assert thread.provider_thread_id == "t-plain"
    assert thread.subject == "Pricing question"
    assert m.provider_message_id == "m-plain"
    assert m.from_email == "alice@example.test"  # lowercased, name stripped
    assert m.to_emails == [ME]
    assert m.cc_emails == []
    assert m.sent_at == datetime(2024, 3, 4, 9, 0, tzinfo=UTC)
    assert m.sent_at.tzinfo is not None
    assert m.labels == ["INBOX", "UNREAD"]
    assert m.snippet == "Hi Me, quick question about pricing"
    assert m.body_text == "Hi Me,\n\nQuick question about pricing.\n\nThanks,\nAlice"
    assert m.direction == "inbound"
    assert thread.last_message_at == m.sent_at


def test_html_only_is_stripped_to_text():
    _, m = parse_single("multipart_html_only.json")
    assert m.body_text is not None
    assert "Hello & welcome" in m.body_text
    assert "Line two\nLine three" in m.body_text
    assert "- one\n- two" in m.body_text or "- one" in m.body_text
    for junk in ("<", "alert", "color:red", "ignored"):
        assert junk not in m.body_text


def test_nested_multipart_prefers_plain_and_skips_attachments():
    _, m = parse_single("nested_attachment.json")
    assert m.body_text == "Please see the attached contract."
    assert "SECRET" not in (m.body_text or "")
    assert "Bob" not in (m.from_email or "")
    assert m.from_email == "bob@example.test"


def test_sent_message_direction_subject_and_timezone():
    thread, m = parse_single("sent_message.json")
    assert m.direction == "outbound"
    assert m.from_email == ME  # 'ME@example.test' lowercased
    assert m.to_emails == ["carol@example.test"]
    assert thread.subject == "Re: Café meeting"  # RFC 2047 decoded
    assert m.sent_at == datetime(2024, 3, 7, 14, 0, tzinfo=UTC)  # -0500 converted to UTC


def test_outbound_by_from_address_without_sent_label():
    message = load("plain_text.json")
    message["labelIds"] = ["INBOX"]
    message["payload"]["headers"] = [
        h if h["name"] != "From" else {"name": "From", "value": "Me <Me@Example.Test>"}
        for h in message["payload"]["headers"]
    ]
    _, [m] = parse_thread({"id": "t", "messages": [message]}, "ME@example.test")
    assert m.direction == "outbound"


def test_outbound_by_sent_label_even_if_from_differs():
    message = load("plain_text.json")
    message["labelIds"] = ["SENT"]  # e.g. a send-as alias
    _, [m] = parse_thread({"id": "t", "messages": [message]}, ME)
    assert m.direction == "outbound"


def test_multiple_recipients_name_addr_forms():
    _, m = parse_single("multi_recipients.json")
    assert m.from_email == "dana@example.test"
    assert m.to_emails == [ME, "john.smith@example.test", "plain@example.test"]
    # duplicate erin@ is collapsed
    assert m.cc_emails == ["erin@example.test", "frank@example.test"]


def test_parse_addresses_skips_garbage():
    assert parse_addresses(["undisclosed-recipients:;", "A <A@B.C>, ,d@e.f"]) == ["a@b.c", "d@e.f"]
    assert parse_addresses([]) == []


def test_thread_of_three():
    thread, messages = parse_thread(load("thread_three.json"), ME)
    assert thread.provider_thread_id == "t-three"
    assert thread.subject == "Meeting"  # from the first message, not "Re: Meeting"
    assert [m.provider_message_id for m in messages] == ["m-3a", "m-3b", "m-3c"]
    assert [m.direction for m in messages] == ["inbound", "outbound", "inbound"]
    assert thread.last_message_at == datetime(2024, 3, 5, 10, 0, tzinfo=UTC)
    assert messages[1].cc_emails == ["bob@example.test"]
    assert messages[2].to_emails == [ME, "bob@example.test"]


def test_internal_date_is_preferred_over_the_date_header():
    message = load("plain_text.json")
    # A sender can claim any Date; Gmail's internalDate is what we trust.
    message["payload"]["headers"] = [
        h if h["name"] != "Date" else {"name": "Date", "value": "Sun, 01 Jan 2090 00:00:00 +0000"}
        for h in message["payload"]["headers"]
    ]
    thread, [m] = parse_thread({"id": "t", "messages": [message]}, ME)
    assert m.sent_at == datetime.fromtimestamp(1709542800, tz=UTC)
    assert thread.last_message_at == m.sent_at


def test_date_header_is_only_a_fallback_for_missing_internal_date():
    message = load("plain_text.json")
    message.pop("internalDate")
    _, [m] = parse_thread({"id": "t", "messages": [message]}, ME)
    assert m.sent_at == datetime(2024, 3, 4, 9, 0, tzinfo=UTC)

    message["internalDate"] = "not-a-number"  # unusable: fall back too
    _, [m] = parse_thread({"id": "t", "messages": [message]}, ME)
    assert m.sent_at == datetime(2024, 3, 4, 9, 0, tzinfo=UTC)

    message["payload"]["headers"] = [
        h for h in message["payload"]["headers"] if h["name"] != "Date"
    ]
    _, [m] = parse_thread({"id": "t", "messages": [message]}, ME)
    assert m.sent_at is None

    message["payload"]["headers"].append({"name": "Date", "value": "not a date at all"})
    _, [m] = parse_thread({"id": "t", "messages": [message]}, ME)
    assert m.sent_at is None


def test_drafts_are_skipped_entirely():
    thread, messages = parse_thread(load("thread_with_draft.json"), ME)
    assert [m.provider_message_id for m in messages] == ["m-d1"]
    assert messages[0].direction == "inbound"
    # the draft's subject and date do not leak into the thread
    assert thread.subject == "Proposal"
    assert thread.last_message_at == datetime(2024, 3, 4, 9, 0, tzinfo=UTC)

    only_drafts = load("thread_with_draft.json")
    only_drafts["messages"] = only_drafts["messages"][1:]
    thread, messages = parse_thread(only_drafts, ME)
    assert messages == []
    assert thread.subject is None and thread.last_message_at is None


def test_calendar_invite_exposes_mime_types():
    _, m = parse_single("calendar_invite.json")
    assert m.raw["mime_types"] == [
        "multipart/mixed",
        "multipart/alternative",
        "text/plain",
        "text/html",
        "text/calendar",
        "application/ics",
    ]
    assert "text/calendar" in m.raw["mime_types"]
    assert m.body_text == "You have been invited: Intro call"  # the .ics is not body text
    assert "VCALENDAR" not in json.dumps(m.raw)


def test_mime_types_are_distinct_and_cover_single_part_messages():
    _, m = parse_single("plain_text.json")
    assert m.raw["mime_types"] == ["text/plain"]
    _, m = parse_single("nested_attachment.json")
    assert m.raw["mime_types"] == [
        "multipart/mixed",
        "multipart/related",
        "multipart/alternative",
        "text/plain",  # two text/plain parts, listed once
        "text/html",
        "application/pdf",
    ]


def test_body_is_truncated():
    message = load("plain_text.json")
    message["payload"]["body"]["data"] = _b64("x" * (MAX_BODY_CHARS + 5000))
    _, [m] = parse_thread({"id": "t", "messages": [message]}, ME)
    assert m.body_text is not None
    assert len(m.body_text) == MAX_BODY_CHARS


def test_charset_and_nul_handling():
    message = load("plain_text.json")
    message["payload"]["headers"].append(
        {"name": "Content-Type", "value": 'text/plain; charset="iso-8859-1"'}
    )
    message["payload"]["body"]["data"] = _b64("caf\xe9\x00 ok", "iso-8859-1")
    _, [m] = parse_thread({"id": "t", "messages": [message]}, ME)
    assert m.body_text == "café ok"  # latin-1 decoded, NUL removed


def test_message_without_body_has_none():
    message = load("plain_text.json")
    message["payload"]["body"] = {"size": 0}
    _, [m] = parse_thread({"id": "t", "messages": [message]}, ME)
    assert m.body_text is None


def test_raw_keeps_headers_and_ids_but_no_body():
    for name in ("plain_text.json", "nested_attachment.json", "multipart_html_only.json"):
        original = load(name)
        before = copy.deepcopy(original)
        _, m = parse_single(name)
        assert original == before  # parsing does not mutate its input
        assert set(m.raw) == {
            "id", "threadId", "labelIds", "historyId", "internalDate", "headers", "mime_types"
        }  # fmt: skip
        assert m.raw["id"] == original["id"]
        assert m.raw["threadId"] == original["threadId"]
        assert m.raw["labelIds"] == original["labelIds"]
        names = {h["name"] for h in m.raw["headers"]}
        assert {"From", "To", "Subject", "Date"} <= names
        serialized = json.dumps(m.raw)
        for forbidden in ("parts", "payload", "data", "snippet", "body"):
            assert forbidden not in m.raw
        assert m.body_text and m.body_text.splitlines()[0] not in serialized
        assert "SECRET ATTACHMENT TEXT" not in serialized


def test_html_to_text_basics():
    assert html_to_text("<p>a</p><p>b &lt; c</p>") == "a\n\nb < c"
    assert html_to_text("<style>x{}</style>hi<script>1</script>") == "hi"
