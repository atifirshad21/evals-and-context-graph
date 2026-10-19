"""Rule pre-filter: pure functions, no database."""

from __future__ import annotations

from uuid import uuid4

import pytest

from relay.models import Message
from relay.triage.rules import (
    RULE_AUTOMATED_SENDER,
    RULE_CALENDAR,
    RULE_LIST_UNSUBSCRIBE,
    RULE_PROMO_LABEL,
    RULE_UPDATES_UNKNOWN,
    TriageContext,
    apply_rules,
    arrival_labels,
    subject_of,
)

KNOWN = TriageContext(sender_known=True)
UNKNOWN = TriageContext(sender_known=False)


def msg(**kw) -> Message:
    base = {
        "thread_id": uuid4(),
        "account_id": uuid4(),
        "provider_message_id": "m",
        "direction": "inbound",
        "from_email": "alice@example.test",
        "labels": ["INBOX"],
    }
    return Message(**{**base, **kw})


@pytest.mark.parametrize("label", ["CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL", "CATEGORY_FORUMS"])
def test_rule1_promo_social_forum_labels_are_ignored(label):
    result = apply_rules(msg(labels=["INBOX", label]), UNKNOWN)
    assert result is not None
    assert (result.label, result.rule_id) == ("ignore", RULE_PROMO_LABEL)
    assert label in result.reason


def test_rule1_has_no_known_person_exception():
    result = apply_rules(msg(labels=["CATEGORY_PROMOTIONS"]), KNOWN)
    assert result is not None and result.label == "ignore"


@pytest.mark.parametrize(
    "sender",
    [
        "noreply@shop.test",
        "no-reply@shop.test",
        "NoReply@shop.test",
        "donotreply@shop.test",
        "do-not-reply@shop.test",
        "notifications@github.test",
        "mailer-daemon@mail.test",
        "Shop <noreply@shop.test>",
    ],
)
def test_rule2_automated_sender_is_ignored_unless_known(sender):
    result = apply_rules(msg(from_email=sender), UNKNOWN)
    assert result is not None
    assert (result.label, result.rule_id) == ("ignore", RULE_AUTOMATED_SENDER)
    assert apply_rules(msg(from_email=sender), KNOWN) is None


@pytest.mark.parametrize(
    "raw",
    [
        {"headers": {"List-Unsubscribe": "<mailto:u@x.test>"}},
        {"headers": [{"name": "list-unsubscribe", "value": "<https://x.test/u>"}]},
        {"payload": {"headers": [{"name": "List-Unsubscribe", "value": "<https://x.test/u>"}]}},
    ],
)
def test_rule2_list_unsubscribe_header_is_ignored_unless_known(raw):
    result = apply_rules(msg(raw=raw), UNKNOWN)
    assert result is not None
    assert (result.label, result.rule_id) == ("ignore", RULE_LIST_UNSUBSCRIBE)
    assert apply_rules(msg(raw=raw), KNOWN) is None


@pytest.mark.parametrize(
    "subject",
    [
        "Invitation: Sync @ Tue 3pm",
        "Updated invitation: Sync",
        "Accepted: Sync",
        "Declined: Sync",
        "Tentatively accepted: Sync",
        "invitation: lower case",
    ],
)
def test_rule3_invitation_subjects_notify(subject):
    result = apply_rules(msg(), TriageContext(subject=subject))
    assert result is not None
    assert (result.label, result.rule_id) == ("notify", RULE_CALENDAR)


def test_rule3_subject_can_come_from_raw_headers():
    raw = {"headers": {"Subject": "Invitation: Lunch"}}
    result = apply_rules(msg(raw=raw), UNKNOWN)
    assert result is not None and result.rule_id == RULE_CALENDAR


@pytest.mark.parametrize(
    "mime", ["text/calendar", "text/calendar; method=REQUEST", "application/ics"]
)
def test_rule3_calendar_mime_part_notifies(mime):
    raw = {"mime_types": ["text/plain", "text/html", mime]}
    result = apply_rules(msg(raw=raw), UNKNOWN)
    assert result is not None
    assert (result.label, result.rule_id) == ("notify", RULE_CALENDAR)
    # A known person sending a calendar part is still just calendar traffic.
    known = apply_rules(msg(raw=raw), KNOWN)
    assert known is not None and known.rule_id == RULE_CALENDAR


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"mime_types": ["text/plain", "text/html"]},
        {"mime_types": "text/calendar"},  # not a list
        {"mime_types": None},
        # The old heuristic searched the whole JSON; a mention elsewhere must not count.
        {"snippet": "see the text/calendar attachment", "parts": [{"mimeType": "text/calendar"}]},
    ],
)
def test_rule3_no_calendar_part_when_mime_types_lack_it(raw):
    assert apply_rules(msg(raw=raw), UNKNOWN) is None


def test_rule3_known_sender_invite_subject_is_still_a_notify():
    result = apply_rules(msg(), TriageContext(sender_known=True, subject="Invitation: Sync"))
    assert result is not None
    assert (result.label, result.rule_id) == ("notify", RULE_CALENDAR)


def test_rule3_uses_the_messages_own_subject_not_the_thread_subject():
    ctx = TriageContext(subject="Invitation: Sync @ Tue")
    reply = msg(raw={"headers": {"Subject": "Re: Invitation: Sync @ Tue"}})
    assert apply_rules(reply, ctx) is None
    assert subject_of(reply, ctx) == "Re: Invitation: Sync @ Tue"
    # With no Subject header the thread subject is the fallback.
    assert apply_rules(msg(), ctx) is not None
    # The message's own invitation subject wins over a plain thread subject.
    own = msg(raw={"headers": {"Subject": "Updated invitation: Sync"}})
    assert apply_rules(own, TriageContext(subject="Hello")) is not None


def test_rule3_does_not_match_subject_that_merely_contains_invitation():
    assert apply_rules(msg(), TriageContext(subject="Re: Invitation to speak")) is None


def test_rule4_updates_label_notifies_unknown_sender_only():
    updates = msg(labels=["INBOX", "CATEGORY_UPDATES"])
    result = apply_rules(updates, UNKNOWN)
    assert result is not None
    assert (result.label, result.rule_id) == ("notify", RULE_UPDATES_UNKNOWN)
    assert apply_rules(updates, KNOWN) is None


def test_no_rule_matches_plain_mail():
    assert apply_rules(msg(), TriageContext(subject="Quick question")) is None
    assert apply_rules(msg(labels=None), UNKNOWN) is None


def test_rules_apply_in_order():
    # Rule 1 beats rule 3, rule 2 beats rule 3.
    promo_invite = msg(labels=["CATEGORY_PROMOTIONS"])
    assert apply_rules(promo_invite, TriageContext(subject="Invitation: x")).rule_id == (
        RULE_PROMO_LABEL
    )
    noreply_invite = msg(from_email="noreply@x.test")
    assert apply_rules(noreply_invite, TriageContext(subject="Invitation: x")).rule_id == (
        RULE_AUTOMATED_SENDER
    )
    # Rule 2 beats rule 4.
    updates_noreply = msg(from_email="noreply@x.test", labels=["CATEGORY_UPDATES"])
    assert apply_rules(updates_noreply, UNKNOWN).label == "ignore"


def test_ctx_flags_omit_subject():
    ctx = TriageContext(sender_known=True, prior_outbound_in_thread=2, subject="secret")
    assert ctx.flags() == {
        "sender_known": True,
        "prior_outbound_in_thread": 2,
        "thread_has_known_inbound": False,
    }


def test_arrival_labels_keep_only_labels_present_on_arrival():
    labels = [
        "INBOX",
        "UNREAD",
        "IMPORTANT",
        "STARRED",
        "CATEGORY_UPDATES",
        "Label_12",
        "SENT",
        "DRAFT",
        "SPAM",
        "TRASH",
        "CHAT",
    ]
    assert arrival_labels(labels) == ["INBOX", "CATEGORY_UPDATES", "SENT", "DRAFT", "SPAM", "TRASH"]
    assert arrival_labels(None) == []
    assert arrival_labels([]) == []
