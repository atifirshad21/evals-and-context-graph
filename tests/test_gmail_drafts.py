"""Gmail draft creation with a fake client (no network)."""

from __future__ import annotations

import ast
import base64
from email import message_from_bytes, policy
from pathlib import Path

from relay.gmail import drafts

SRC = Path(__file__).parent.parent / "src" / "relay"


class FakeClient:
    def __init__(self, parent=None):
        self.parent = parent or {}
        self.metadata_calls: list[tuple[str, list[str]]] = []
        self.created: list[tuple[str, str]] = []
        self.deleted: list[str] = []

    def get_message_metadata(self, message_id, headers):
        self.metadata_calls.append((message_id, headers))
        return self.parent

    def create_draft(self, thread_id, raw):
        self.created.append((thread_id, raw))
        return {"id": "draft-1", "message": {"id": "m-1", "threadId": thread_id}}

    def delete_draft(self, draft_id):
        self.deleted.append(draft_id)

    def list_drafts(self):
        return [{"id": "d1", "message": {"id": "m1"}}, {"id": "d2", "message": {"id": "m2"}}]

    def get_draft(self, draft_id):
        return {
            "id": draft_id,
            "message": {"id": f"m{draft_id[-1]}", "threadId": f"t{draft_id[-1]}", "snippet": "hi"},
        }


def _parent(message_id="<abc@mail.test>", references=None):
    headers = [{"name": "Message-ID", "value": message_id}]
    if references:
        headers.append({"name": "References", "value": references})
    return {"id": "pm1", "payload": {"headers": headers}}


def _decode(raw):
    return message_from_bytes(base64.urlsafe_b64decode(raw), policy=policy.default)


def _create(client, **kw):
    args = dict(
        email="me@example.test",
        provider_thread_id="thread-9",
        to=["a@example.test", "b@example.test"],
        subject="Lunch",
        body="Sounds good.\n",
        client=client,
    )
    args.update(kw)
    return drafts.create_reply_draft(**args)


def test_raw_payload_has_right_headers_body_and_thread():
    client = FakeClient()
    draft_id = _create(client, cc=["c@example.test"])
    assert draft_id == "draft-1"
    thread_id, raw = client.created[0]
    assert thread_id == "thread-9"
    msg = _decode(raw)
    assert msg["To"] == "a@example.test, b@example.test"
    assert msg["Cc"] == "c@example.test"
    assert msg["Subject"] == "Re: Lunch"
    assert msg.get_content().strip() == "Sounds good."


def test_re_prefix_added_once_only():
    client = FakeClient()
    _create(client, subject="Lunch")
    _create(client, subject="Re: Lunch")
    _create(client, subject="RE: Lunch")
    subjects = [_decode(raw)["Subject"] for _, raw in client.created]
    assert subjects == ["Re: Lunch", "Re: Lunch", "RE: Lunch"]


def test_threading_headers_from_parent_message():
    client = FakeClient(_parent("<abc@mail.test>", "<root@mail.test>"))
    _create(client, in_reply_to_provider_message_id="pm1")
    assert client.metadata_calls == [("pm1", ["Message-ID", "References"])]
    msg = _decode(client.created[0][1])
    assert msg["In-Reply-To"] == "<abc@mail.test>"
    assert msg["References"] == "<root@mail.test> <abc@mail.test>"


def test_references_falls_back_to_parent_id_when_parent_has_none():
    client = FakeClient(_parent("<abc@mail.test>"))
    _create(client, in_reply_to_provider_message_id="pm1")
    msg = _decode(client.created[0][1])
    assert msg["In-Reply-To"] == "<abc@mail.test>"
    assert msg["References"] == "<abc@mail.test>"


def test_no_threading_headers_without_parent_message():
    client = FakeClient()
    _create(client)
    assert client.metadata_calls == []
    msg = _decode(client.created[0][1])
    assert msg["In-Reply-To"] is None
    assert msg["References"] is None
    assert msg["Cc"] is None


def test_delete_draft_calls_client():
    client = FakeClient()
    drafts.delete_draft("me@example.test", "d1", client=client)
    assert client.deleted == ["d1"]


class NotFound(Exception):
    """Looks like googleapiclient's HttpError for a 404: carries `resp.status`."""

    def __init__(self):
        super().__init__("not found")
        self.resp = type("Resp", (), {"status": 404})()


class GoneClient(FakeClient):
    def delete_draft(self, draft_id):
        self.deleted.append(draft_id)
        raise NotFound()


def test_delete_draft_if_exists_tolerates_a_404_only():
    client = GoneClient()
    assert drafts.delete_draft_if_exists("me@example.test", "d1", client=client) is False
    assert client.deleted == ["d1"]

    class Broken(FakeClient):
        def delete_draft(self, draft_id):
            raise RuntimeError("500")

    import pytest

    with pytest.raises(RuntimeError):
        drafts.delete_draft_if_exists("me@example.test", "d1", client=Broken())
    assert drafts.delete_draft_if_exists("me@example.test", "d1", client=FakeClient()) is True


def test_replace_reply_draft_deletes_the_old_one_then_creates_the_new():
    client = FakeClient(_parent("<abc@mail.test>"))
    new_id = drafts.replace_reply_draft(
        "me@example.test",
        "old-1",
        provider_thread_id="thread-9",
        to=["a@example.test"],
        subject="Lunch",
        body="New body.",
        in_reply_to_provider_message_id="pm1",
        client=client,
    )
    assert new_id == "draft-1" and client.deleted == ["old-1"]
    thread_id, raw = client.created[0]
    msg = _decode(raw)
    assert thread_id == "thread-9" and msg.get_content().strip() == "New body."
    assert msg["In-Reply-To"] == "<abc@mail.test>" and msg["Subject"] == "Re: Lunch"


def test_replace_reply_draft_tolerates_a_missing_old_draft():
    client = GoneClient()
    new_id = drafts.replace_reply_draft(
        "me@example.test", "old-1", provider_thread_id="t", to=["a@example.test"],
        subject="Lunch", body="x", client=client,
    )  # fmt: skip
    assert new_id == "draft-1" and client.deleted == ["old-1"] and len(client.created) == 1


def test_list_drafts_shape():
    assert drafts.list_drafts("me@example.test", client=FakeClient()) == [
        {"id": "d1", "message_id": "m1", "thread_id": "t1", "snippet": "hi"},
        {"id": "d2", "message_id": "m2", "thread_id": "t2", "snippet": "hi"},
    ]


def test_gmail_client_uses_draft_endpoints_only():
    """GmailClient hits drafts.create/delete/list/get and messages.get, never send."""
    calls: list[str] = []

    class Req:
        def __init__(self, name):
            self.name = name

        def execute(self, num_retries=0):
            calls.append(self.name)
            return {"drafts": []}

    class Ns:
        def __init__(self, prefix):
            self.prefix = prefix

        def __getattr__(self, name):
            return lambda **kw: Req(f"{self.prefix}.{name}")

    class Service:
        def users(self):
            return self

        def drafts(self):
            return Ns("drafts")

        def messages(self):
            return Ns("messages")

    from relay.gmail.client import GmailClient

    c = GmailClient(Service(), "me@example.test")
    c.create_draft("t", "raw")
    c.delete_draft("d")
    c.list_drafts()
    c.get_draft("d")
    c.get_message_metadata("m", ["Message-ID"])
    assert calls == [
        "drafts.create",
        "drafts.delete",
        "drafts.list",
        "drafts.get",
        "messages.get",
    ]


def test_no_send_calls_anywhere_in_src():
    """`users.messages.send` / `users.drafts.send` must never be called (CLAUDE.md).

    Parses every module with `ast`, so comments, docstrings and string literals
    that merely mention `.send(` are ignored; only real attribute access counts.
    """
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"send", "send_message"}:
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno} .{node.attr}")
    assert not offenders, f"send calls are forbidden: {offenders}"
