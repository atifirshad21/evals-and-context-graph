"""Closure detection and nudge counting."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from relay import repo
from relay.models import Account
from relay.triage.closed import (
    MAX_NUDGES,
    REJECTION_PATTERNS,
    Mail,
    closure,
    closure_in,
    match_rejection,
    nudge_count,
    nudges_sent,
    tail_outbound_in,
)
from test_triage_followups import add

NOW = datetime.now(UTC)


def ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


@pytest.fixture
def account(conn):
    return repo.upsert_account(conn, Account(email="me@example.test"))


REJECTIONS = [
    "We have decided to move ahead with other candidates.",
    "We are not moving forward with your application.",
    "We will not be moving forward at this time.",
    "We've decided to move forward with other candidates.",
    "We decided not to proceed ahead with another applicant.",
    "We went with other candidates for this one.",
    "The position has been filled.",
    "The position is filled as of Monday.",
    "We are no longer hiring for this role.",
    "We are no longer considering applications.",
    "You were not selected for the next round.",
    "We will not be proceeding with your candidacy.",
    "We won't be moving forward, sorry.",
    "We will pass on your proposal.",
    "We regret to inform you that the role is gone.",
    "This is not a good fit at this time.",
    "It is not a fit at this time.",
    "We decided to go in a different direction.",
    "We decided to go a different direction.",
    "We have filled the role.",
    "We closed the position last week.",
    "We closed the role.",
]


@pytest.mark.parametrize("text", REJECTIONS)
def test_every_rejection_family_matches_a_realistic_message(text):
    assert match_rejection(f"Hi Pat,\n\n{text}\n\nBest,\nAlice") is not None


def test_patterns_are_a_tuple_of_case_insensitive_regexes():
    assert isinstance(REJECTION_PATTERNS, tuple) and len(REJECTION_PATTERNS) > 10
    assert match_rejection("WE REGRET TO INFORM you.") == "REGRET TO INFORM"


@pytest.mark.parametrize(
    "text",
    ["Thursday at 3pm works for me.", "Happy to move forward with the plan.", "Any update?", ""],
)
def test_ordinary_mail_does_not_match(text):
    assert match_rejection(text) is None


def test_closure_returns_the_newest_matching_inbound_message(conn, account):
    add(conn, account, "t1", "in1", "inbound", ago(20), body="We will not be moving forward.")
    newer = add(conn, account, "t1", "in2", "inbound", ago(15), body="We regret to inform you.")
    add(conn, account, "t1", "in3", "inbound", ago(12), body="Thanks for your patience.")
    add(conn, account, "t1", "out1", "outbound", ago(10), body="Understood.")

    found = closure(conn, newer.thread_id)

    assert found is not None
    assert found.message_id == newer.id and found.sent_at == newer.sent_at
    assert found.matched == "regret to inform"


def test_closure_is_none_for_a_thread_without_a_rejection(conn, account):
    m = add(conn, account, "t1", "in1", "inbound", ago(12), body="Can we talk Thursday?")
    add(conn, account, "t1", "out1", "outbound", ago(10), body="Yes.")
    assert closure(conn, m.thread_id) is None


def test_the_users_own_mail_never_closes_a_thread(conn, account):
    m = add(conn, account, "t1", "in1", "inbound", ago(12), body="Can we talk Thursday?")
    add(
        conn,
        account,
        "t1",
        "out1",
        "outbound",
        ago(10),
        body="We have decided to move forward with other candidates.",
    )
    assert closure(conn, m.thread_id) is None


def test_quoted_history_does_not_close_a_thread(conn, account):
    # the counterpart's reply quotes the user's own words underneath
    body = "Sounds good, talk then.\n\nOn Mon, Pat wrote:\n> We will not be moving forward."
    m = add(conn, account, "t1", "in1", "inbound", ago(12), body=body)
    assert closure(conn, m.thread_id) is None
    quoted_line = "Sounds good.\n> We have filled the role."
    m2 = add(conn, account, "t2", "in2", "inbound", ago(12), body=quoted_line)
    assert closure(conn, m2.thread_id) is None


def test_only_the_first_2000_characters_are_read(conn, account):
    body = ("Filler text. " * 200) + "We will not be moving forward."
    m = add(conn, account, "t1", "in1", "inbound", ago(12), body=body)
    assert closure(conn, m.thread_id) is None


def test_closure_respects_as_of(conn, account):
    m = add(conn, account, "t1", "in1", "inbound", ago(20), body="Can we talk?")
    add(conn, account, "t1", "in2", "inbound", ago(10), body="We will not be moving forward.")
    assert closure(conn, m.thread_id, as_of=ago(15)) is None
    assert closure(conn, m.thread_id, as_of=ago(10)) is not None
    assert closure(conn, m.thread_id) is not None


def test_a_draft_does_not_close_a_thread(conn, account):
    m = add(conn, account, "t1", "in1", "inbound", ago(12), body="Can we talk?")
    repo.upsert_message(
        conn,
        m.model_copy(
            update={
                "id": None,
                "provider_message_id": "dr",
                "labels": ["DRAFT"],
                "body_text": "We will not be moving forward.",
            }
        ),
    )
    assert closure(conn, m.thread_id) is None


def test_nudge_count_on_zero_one_and_three_consecutive_outbound(conn, account):
    # the counterpart spoke last: no outbound tail
    a = add(conn, account, "t0", "in0", "inbound", ago(10))
    assert nudge_count(conn, a.thread_id) == 0

    # one outbound after the inbound: the original message, no nudge yet
    b = add(conn, account, "t1", "in1b", "inbound", ago(12))
    add(conn, account, "t1", "out1b", "outbound", ago(10))
    assert nudge_count(conn, b.thread_id) == 1
    assert nudges_sent(1) == 0

    # three: the original and two nudges
    c = add(conn, account, "t3", "in1c", "inbound", ago(20))
    for i, d in enumerate((18, 14, 10), 1):
        add(conn, account, "t3", f"out{i}c", "outbound", ago(d))
    assert nudge_count(conn, c.thread_id) == 3
    assert nudges_sent(3) == MAX_NUDGES


def test_nudge_count_stops_at_the_last_inbound(conn, account):
    a = add(conn, account, "t1", "out1", "outbound", ago(30))
    add(conn, account, "t1", "in1", "inbound", ago(25))
    add(conn, account, "t1", "out2", "outbound", ago(20))
    assert nudge_count(conn, a.thread_id) == 1


def test_a_reaction_or_draft_in_between_is_not_a_nudge(conn, account):
    a = add(conn, account, "t1", "in1", "inbound", ago(20))
    add(conn, account, "t1", "out1", "outbound", ago(18), body="Here is the proposal.")
    add(conn, account, "t1", "re1", "outbound", ago(16), body="\U0001f44d")
    repo.upsert_message(
        conn,
        a.model_copy(
            update={
                "id": None,
                "provider_message_id": "dr",
                "direction": "outbound",
                "labels": ["DRAFT"],
                "body_text": "wip nudge",
                "sent_at": ago(15),
            }
        ),
    )
    add(conn, account, "t1", "out2", "outbound", ago(10), body="Any thoughts?")
    assert nudge_count(conn, a.thread_id) == 2


def test_nudge_count_respects_as_of(conn, account):
    a = add(conn, account, "t1", "in1", "inbound", ago(20))
    for i, d in enumerate((18, 14, 10), 1):
        add(conn, account, "t1", f"out{i}", "outbound", ago(d))
    assert nudge_count(conn, a.thread_id, as_of=ago(15)) == 1
    assert nudge_count(conn, a.thread_id, as_of=ago(11)) == 2
    assert nudge_count(conn, a.thread_id, as_of=ago(25)) == 0


def test_pure_helpers_work_on_mail_lists():
    mail = [
        Mail(None, "inbound", ago(5), "We have filled the role."),
        Mail(None, "outbound", ago(4), "Here is the proposal."),
        Mail(None, "outbound", ago(3), "Any update?"),
    ]
    assert closure_in(mail).matched == "have filled the role"
    assert tail_outbound_in(mail) == 2


# --- precision: decision clauses about the candidacy, nothing looser ------------------------

NOT_REJECTIONS = [
    "Unfortunately, I have another call at 5:15 today. Would 4:45 work?",
    "Unfortunately my calendar is booked for the next few weeks, so let's speak later.",
    "Unfortunately, our partner has a client meeting running longer than expected.",
    "The role is 20+ hours a week, so unfortunately we're not able to represent it as qualifying.",
    "If you haven't scheduled yet, I'd recommend doing so: other candidates are in the process.",
    "If you are not selected for this position, keep an eye on our careers page.",
    "If you're not selected, don't be discouraged.",
    "If you’re not selected, don't be discouraged.",
    "A job shown as 'no longer accepting applications' doesn't always mean it's closed.",
    "Unfortunately the team isn't able to make it today.",
    "Unfortunately we're at capacity and the waitlist is long.",
    "In case we decide to move forward with other candidates, we will tell you.",
]

TRUE_REJECTIONS = [
    "We have decided to move forward with other candidates.",
    "We have decided to move forward with another candidate.",
    "We will move ahead with other candidates.",
    "We will proceed with other candidates.",
    "We plan to pursue other candidates.",
    "We will not be moving forward with your candidacy.",
    "We won't be progressing your application any further.",
    "Unfortunately we will not be moving forward with you in the process.",
    "We decided not to proceed with your candidacy.",
    "We decided not to move forward.",
    "We regret to inform you that we won't be moving forward.",
    "We regret to inform you that we have filled the position.",
    "We have filled the position.",
    "The position has been filled.",
    "Your application wasn't selected for the next round.",
    "We are unable to offer you a position.",
    "We do not have an appropriate position for you.",
    "We do not have an immediate opening that aligns with your background.",
    "We are no longer recruiting for this role and not moving forward on additional applicants.",
    "There are other folks who have presented as a stronger fit.",
]


@pytest.mark.parametrize("text", NOT_REJECTIONS)
def test_scheduling_newsletters_and_boilerplate_are_not_rejections(text):
    assert match_rejection(f"Hi Pat,\n\n{text}\n\nBest,\nAlice") is None


@pytest.mark.parametrize("text", TRUE_REJECTIONS)
def test_true_rejections_match_and_report_the_clause(text):
    found = match_rejection(f"Hi Pat,\n\n{text}\n\nBest,\nAlice")
    assert found is not None
    assert found.lower() in text.lower().replace("’", "'")  # the clause as written


def test_a_guard_only_covers_the_clause_it_precedes():
    text = "If you are interested, call me. We have decided to move forward with other candidates."
    assert match_rejection(text) == "move forward with other candidates"
