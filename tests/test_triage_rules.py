"""Rule pre-filter: pure functions, no database."""

from __future__ import annotations

from uuid import uuid4

import pytest

from relay.models import Message
from relay.triage.rules import (
    ACTION_PHRASES,
    KNOWN_SENDER_OVERRIDE,
    RULE_AUTOMATED_SENDER,
    RULE_CALENDAR,
    RULE_LIST_UNSUBSCRIBE,
    RULE_PROMO_LABEL,
    RULE_UPDATES_UNKNOWN,
    RULES_VERSION,
    TriageContext,
    action_gate,
    apply_rules,
    arrival_labels,
    has_action_phrase,
    is_automated_sender,
    known_sender_override,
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


@pytest.mark.parametrize("label", ["CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL", "CATEGORY_FORUMS"])
def test_rule1_known_sender_with_bulk_label_falls_through_to_the_model(label):
    # A recruiter the user already wrote to, sent via a sequencing tool Gmail calls promo.
    promo = msg(labels=["INBOX", label])
    assert apply_rules(promo, KNOWN) is None
    assert known_sender_override(promo, KNOWN) == KNOWN_SENDER_OVERRIDE
    assert KNOWN_SENDER_OVERRIDE == "known sender overrides bulk label"


def test_rule1_unknown_sender_with_promo_label_is_still_ignored():
    promo = msg(labels=["INBOX", "CATEGORY_PROMOTIONS"])
    result = apply_rules(promo, UNKNOWN)
    assert result is not None
    assert (result.label, result.rule_id) == ("ignore", RULE_PROMO_LABEL)
    assert known_sender_override(promo, UNKNOWN) is None


def test_known_sender_override_covers_list_unsubscribe_and_ignores_plain_mail():
    raw = {"headers": {"List-Unsubscribe": "<mailto:u@x.test>"}}
    assert known_sender_override(msg(raw=raw), KNOWN) == KNOWN_SENDER_OVERRIDE
    assert known_sender_override(msg(), KNOWN) is None
    assert known_sender_override(msg(labels=["INBOX", "CATEGORY_UPDATES"]), KNOWN) is None


def test_known_sender_with_promo_label_can_still_hit_later_rules():
    # Falling through means the later rules run: a known sender's invite is a notify.
    invite = msg(labels=["CATEGORY_PROMOTIONS"])
    result = apply_rules(invite, TriageContext(sender_known=True, subject="Invitation: Sync"))
    assert result is not None and result.rule_id == RULE_CALENDAR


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
def test_rule2_automated_sender_is_notify_unless_known(sender):
    result = apply_rules(msg(from_email=sender), UNKNOWN)
    assert result is not None
    assert (result.label, result.rule_id) == ("notify", RULE_AUTOMATED_SENDER)
    assert result.gate is None
    assert "automated" in result.reason
    assert apply_rules(msg(from_email=sender), KNOWN) is None


def test_rule2_automated_sender_never_maps_to_ignore():
    # `ignore` is the silent bucket; only bulk-by-construction rules may use it.
    result = apply_rules(msg(from_email="notifications@app.bamboohr.test"), UNKNOWN)
    assert result is not None and result.label != "ignore"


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
        "Online Interview Request",
        "ACTION REQUIRED: verify your account",
        "Action needed on your account",
        "Please respond to the survey",
        "Next steps",
        "Reply by Friday",
    ],
)
def test_gate_automated_sender_with_action_subject_goes_to_model(subject):
    ctx = TriageContext(subject=subject)
    assert apply_rules(msg(from_email="notifications@app.bamboohr.test"), ctx) is None
    # The message's own Subject header is what the gate reads.
    own = msg(from_email="notifications@app.bamboohr.test", raw={"headers": {"Subject": subject}})
    assert apply_rules(own, UNKNOWN) is None


def test_gate_action_phrase_in_first_600_body_chars_only():
    sender = "noreply@shop.test"
    early = msg(from_email=sender, body_text="Hi,\n\nPlease confirm your booking.")
    assert apply_rules(early, UNKNOWN) is None
    late = msg(from_email=sender, body_text="x" * 600 + " please confirm")
    result = apply_rules(late, UNKNOWN)
    assert result is not None and result.rule_id == RULE_AUTOMATED_SENDER


def test_gate_list_unsubscribe_mail_with_action_phrase_goes_to_model():
    raw = {"headers": {"List-Unsubscribe": "<mailto:u@x.test>"}}
    plain = msg(raw=raw, body_text="Check out our sale")
    assert apply_rules(plain, UNKNOWN).rule_id == RULE_LIST_UNSUBSCRIBE
    gated = msg(raw=raw, body_text="An update on your application to Acme.")
    assert apply_rules(gated, UNKNOWN) is None


def test_gate_does_not_touch_promo_label_rule():
    promo = msg(labels=["CATEGORY_PROMOTIONS"], body_text="Interview tips, action required")
    result = apply_rules(promo, TriageContext(subject="Schedule your free trial"))
    assert result is not None
    assert (result.label, result.rule_id) == ("ignore", RULE_PROMO_LABEL)


def test_gate_known_person_with_action_phrase_is_unaffected():
    # Known senders skip rule 2 whether or not the gate is open.
    m = msg(from_email="noreply@shop.test")
    assert apply_rules(m, TriageContext(sender_known=True, subject="Interview request")) is None
    alice = msg(body_text="Can we schedule an interview?")
    assert apply_rules(alice, TriageContext(sender_known=True)) is None


def test_gate_phrase_is_recorded_when_a_later_rule_still_fires():
    ctx = TriageContext(subject="Updated invitation: Interview with Sam")
    result = apply_rules(msg(from_email="noreply@cal.test"), ctx)
    assert result is not None and result.rule_id == RULE_CALENDAR
    assert result.gate == "interview"
    assert 'action phrase "interview"' in result.reason

    # No phrase, no gate.
    quiet = apply_rules(msg(labels=["CATEGORY_UPDATES"]), UNKNOWN)
    assert quiet is not None and quiet.gate is None


@pytest.mark.parametrize("phrase", ACTION_PHRASES)
def test_every_action_phrase_is_detected_case_insensitively(phrase):
    assert has_action_phrase(f"Re: {phrase.upper()} today", None) == phrase
    assert has_action_phrase(None, f"Hello. {phrase.title()}.") == phrase


def test_has_action_phrase_edges():
    assert has_action_phrase("Weekly digest", "Nothing to see") is None
    assert has_action_phrase(None, None) is None
    assert has_action_phrase("Interviews this week", None) == "interview"
    assert has_action_phrase("unrequested", None) is None  # word boundary
    assert has_action_phrase(None, "please   confirm") == "please confirm"


def test_is_automated_sender():
    assert is_automated_sender("Shop <noreply@shop.test>")
    assert is_automated_sender("notifications@app.bamboohr.test")
    assert not is_automated_sender("alice@example.test")
    assert not is_automated_sender(None)


def test_rules_version_bumped():
    assert RULES_VERSION == "triage-rules-v5"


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


def test_rule4_bamboohr_interview_request_goes_to_the_model_and_gate_is_recorded():
    m = msg(
        from_email="notifications@app.bamboohr.test",
        labels=["INBOX", "CATEGORY_UPDATES"],
        body_text="Please pick a time.",
    )
    ctx = TriageContext(subject="Online Interview Request from Acme")
    assert apply_rules(m, ctx) is None
    # Also with a human-looking sender: the gate is what stands rule 4 down.
    human = msg(labels=["INBOX", "CATEGORY_UPDATES"], from_email="hr@acme.test")
    assert apply_rules(human, ctx) is None
    assert action_gate(m, ctx) == "interview"


def test_rule4_phrase_in_body_also_opens_the_gate():
    updates = msg(labels=["INBOX", "CATEGORY_UPDATES"], body_text="Your application was received")
    assert apply_rules(updates, UNKNOWN) is None
    assert action_gate(updates, UNKNOWN) == "your application"


def test_rule4_updates_without_action_phrase_is_still_a_notify():
    m = msg(labels=["INBOX", "CATEGORY_UPDATES"], body_text="Your weekly digest is ready.")
    result = apply_rules(m, TriageContext(subject="Weekly digest"))
    assert result is not None
    assert (result.label, result.rule_id) == ("notify", RULE_UPDATES_UNKNOWN)
    assert result.gate is None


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
    assert apply_rules(updates_noreply, UNKNOWN).rule_id == RULE_AUTOMATED_SENDER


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
