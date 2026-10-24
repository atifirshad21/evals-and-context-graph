"""Shared fixtures-as-functions for the drafting tests (stub models, seeded world)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from relay import repo
from relay.drafting.judge import EditVerdict
from relay.drafting.prompts import Checks, DraftOutput, UserClaim
from relay.drafting.rubric import RubricError, RubricVerdict
from relay.models import Account, Decision, Draft, Meeting, Message, Thread

T0 = datetime(2026, 9, 1, 9, 0, tzinfo=UTC)


def day(n: float) -> datetime:
    return T0 + timedelta(days=n)


class StubDraftModel:
    model_name = "stub-draft-model"

    def __init__(self, outputs: list[DraftOutput] | None = None):
        self.outputs = outputs or []
        self.calls: list = []

    def invoke(self, payload):
        self.calls.append(payload)
        if self.outputs:
            return self.outputs[min(len(self.calls), len(self.outputs)) - 1]
        n = len(self.calls)
        return DraftOutput(
            checks=Checks(
                user_claims=[UserClaim(sentence="Thursday works for me.", source_tag="msg-3")],
                style_rules_applied=["Start with the answer or the ask."],
            ),
            body=f"Hi Alice,\n\nThursday works for me. (draft {n})\n\nMe",
            rationale="Used msg-3 (Alice proposes Thursday) and style-1 for the sign-off.",
            context_used=["msg-3", "style-1"],
            predicted_decision="edit",
            prediction_confidence=0.7,
        )


def draft_output(body="Hi Alice,\n\nThursday works for me.\n\nMe", *, claims=(), rules=(), **kw):
    """A DraftOutput with `checks`. `claims` are (sentence, source_tag) pairs."""
    fields = {
        "checks": Checks(
            user_claims=[UserClaim(sentence=s, source_tag=t) for s, t in claims],
            style_rules_applied=list(rules),
        ),
        "body": body,
        "rationale": "Used msg-3.",
        "context_used": ["msg-3"],
        "predicted_decision": "edit",
        "prediction_confidence": 0.7,
    }
    return DraftOutput(**{**fields, **kw})


class StubJudge:
    model_name = "stub-judge"

    def __init__(self, category="missing_context", items=None):
        self.verdict = EditVerdict(
            category=category,
            explanation="The user added the meeting room.",
            missing_items=items if items is not None else ["meeting room"],
        )
        self.calls: list = []

    def invoke(self, payload):
        self.calls.append(payload)
        return self.verdict


def rubric_verdict(**kw) -> RubricVerdict:
    """A passing verdict; override fields to fail dimensions."""
    base = {
        "questions_addressed": True,
        "unanswered_questions": [],
        "unsupported_claims": [],
        "unsupported_commitments": [],
        "length_ok": True,
        "sendable": True,
        "reason": "Fine to send.",
        "voice_match": 5,
        "prose_ok": True,
    }
    return RubricVerdict(**{**base, **kw})


class StubRubric:
    """Rubric stub. `verdict_for(payload)` picks the verdict (default: passing); it may
    return an Exception to raise. Payloads are kept for inspection."""

    model_name = "stub-rubric"

    def __init__(self, verdict_for=None):
        self.verdict_for = verdict_for or (lambda _p: rubric_verdict())
        self.calls: list = []

    def invoke(self, payload):
        self.calls.append(payload)
        out = self.verdict_for(payload)
        if isinstance(out, Exception):
            raise out
        return out


class FailingRubric(StubRubric):
    def __init__(self):
        super().__init__(lambda _p: RubricError("rubric down"))


class StubGmail:
    """Stub for `create_gmail_draft`. Returns "gmail-draft-1" every time, or with
    `numbered` a new id per successful create (gmail-draft-1, -2, ...)."""

    def __init__(self, fail_times: int = 0, numbered: bool = False):
        self.calls: list[dict] = []
        self.fail_times = fail_times
        self.numbered = numbered

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_times:
            raise RuntimeError("gmail is down")
        n = len(self.calls) - self.fail_times
        return f"gmail-draft-{n}" if self.numbered else "gmail-draft-1"


class HttpNotFound(Exception):
    """What Gmail raises for a draft that is already gone (carries a 404 like HttpError)."""

    status_code = 404


class StubGmailDelete:
    """Stub for `delete_gmail_draft`: records calls; ids in `missing` raise a 404."""

    def __init__(self, missing=()):
        self.calls: list[dict] = []
        self.missing = set(missing)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["draft_id"] in self.missing:
            raise HttpNotFound("draft not found")


def add_message(conn, account, thread, mid, direction, sent_at, body, **kw) -> Message:
    other = "alice@example.test"
    defaults = {
        "from_email": other if direction == "inbound" else account.email,
        "to_emails": [account.email] if direction == "inbound" else [other],
        "labels": ["INBOX"] if direction == "inbound" else ["SENT"],
        "snippet": body[:80],
    }
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=account.id,
            provider_message_id=mid,
            direction=direction,
            sent_at=sent_at,
            body_text=body,
            **{**defaults, **kw},
        ),
    )


def add_thread(conn, account, key, subject) -> Thread:
    return repo.upsert_thread(
        conn, Thread(account_id=account.id, provider_thread_id=key, subject=subject)
    )


def seed_world(conn) -> SimpleNamespace:
    """Two accounts and a thread with Alice, plus everything the bundle can draw on.

    Main thread (account `me`): m1 Alice (day 0), m2 user (day 1), a DRAFT (day 1.5),
    a reaction (day 1.6), m3 Alice (day 3). Related thread with Alice in the OTHER
    account, one meeting with Alice, one prior decision, and user's sent mail for style.
    """
    me = repo.upsert_account(conn, Account(email="me@example.test", display_name="Pat Doe"))
    me2 = repo.upsert_account(conn, Account(email="me2@example.test"))
    person = conn.execute(
        "insert into people (name, company) values ('Alice Smith', 'Acme') returning id"
    ).fetchone()[0]
    conn.execute(
        "insert into person_emails (email, person_id) values ('alice@example.test', %s)",
        (person,),
    )

    thread = add_thread(conn, me, "t-main", "Planning sync")
    m1 = add_message(conn, me, thread, "m1", "inbound", day(0), "Can we sync on the plan?")
    m2 = add_message(conn, me, thread, "m2", "outbound", day(1), "Sure, when are you free?")
    draft_msg = add_message(
        conn, me, thread, "m-draft", "outbound", day(1.5), "half-written draft",
        labels=["DRAFT"],
    )  # fmt: skip
    reaction = add_message(conn, me, thread, "m-react", "outbound", day(1.6), "\U0001f44d")
    m3 = add_message(
        conn, me, thread, "m3", "inbound", day(3), "How about Thursday at 3pm for the sync?"
    )

    related = add_thread(conn, me2, "t-related", "Contract renewal")
    r1 = add_message(
        conn, me2, related, "r1", "inbound", day(-10), "Renewal terms attached.",
        to_emails=[me2.email],
    )  # fmt: skip

    meeting = repo.upsert_meeting(
        conn,
        Meeting(
            source_id="g-1",
            title="Q3 planning",
            meeting_at=day(-5),
            participant_emails=["alice@example.test", "me@example.test"],
            summary_md="Agreed to meet in the Orion room. " + "x" * 2_000,
        ),
    )

    past_draft = repo.insert_draft(
        conn,
        Draft(
            thread_id=related.id,
            kind="reply",
            body="old draft",
            predicted_decision="accept",
            prediction_confidence=0.9,
            created_at=day(-9),
        ),
    )
    past_decision = repo.insert_decision(
        conn,
        Decision(
            draft_id=past_draft.id,
            label="edit",
            final_body="old draft, with the price",
            edit_category="missing_context",
            created_at=day(-9),
        ),
    )

    style = []
    for i in range(7):
        style.append(
            add_message(
                conn, me2, add_thread(conn, me2, f"t-style-{i}", f"Style {i}"), f"s{i}",
                "outbound", day(-20 + i), f"Style sample {i}. " + "y" * 600,
                to_emails=["bob@example.test"],
            )
        )  # fmt: skip

    return SimpleNamespace(
        me=me, me2=me2, person=person, thread=thread, related=related, meeting=meeting,
        m1=m1, m2=m2, m3=m3, draft_msg=draft_msg, reaction=reaction, r1=r1,
        past_draft=past_draft, past_decision=past_decision, style=style,
    )  # fmt: skip


def add_feedback(conn, thread, label, feedback, created_at, draft_id=None):
    """A decision with user text on `thread` (a fresh draft unless `draft_id` is given)."""
    if draft_id is None:
        draft_id = repo.insert_draft(
            conn,
            Draft(thread_id=thread.id, kind="reply", body="b", created_at=created_at),
        ).id
    return repo.insert_decision(
        conn,
        Decision(draft_id=draft_id, label=label, feedback=feedback, created_at=created_at),
    )


class StubIntent:
    """Intent model stub: `intent` for every note (or a dict text -> intent), or raises."""

    model_name = "stub-intent"

    def __init__(self, intent="answer", error: Exception | None = None):
        self.intent, self.error = intent, error
        self.calls: list = []

    def invoke(self, payload):
        from relay.preferences import IntentVerdict

        self.calls.append(payload)
        if self.error:
            raise self.error
        note = payload.user.split("<note>\n", 1)[1].rsplit("\n</note>", 1)[0]
        intent = self.intent[note] if isinstance(self.intent, dict) else self.intent
        return IntentVerdict(intent=intent, reason="stub")
