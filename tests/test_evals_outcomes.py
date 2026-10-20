"""Outcome linking: replies, meetings, no-reply windows, anchors, idempotency."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import count

import pytest

from relay import repo
from relay.evals import outcomes, scoring
from relay.models import Account, Decision, Draft, Meeting, Message, Thread

ME = "me@example.test"
ALICE = "alice@example.test"
T0 = datetime(2024, 3, 4, 9, 0, tzinfo=UTC)
_ids = count()


@pytest.fixture
def acct(conn):
    return repo.upsert_account(conn, Account(email=ME))


def _thread(conn, acct):
    return repo.upsert_thread(
        conn, Thread(account_id=acct.id, provider_thread_id=f"t-{next(_ids)}", subject="Hi")
    )


def _msg(conn, acct, thread, direction, sent_at, *, body="hello there", raw=None, labels=None):
    mine = direction == "outbound"
    return repo.upsert_message(
        conn,
        Message(
            thread_id=thread.id,
            account_id=acct.id,
            provider_message_id=f"m-{next(_ids)}",
            direction=direction,
            from_email=ME if mine else ALICE,
            to_emails=[ALICE] if mine else [ME],
            sent_at=sent_at,
            body_text=body,
            raw=raw,
            labels=labels,
        ),
    )


def _draft_decision(conn, thread, *, label="accept", source="inbox", created=T0, **draft_kw):
    draft = repo.insert_draft(
        conn, Draft(thread_id=thread.id, kind="reply", body="draft body", **draft_kw)
    )
    decision = repo.insert_decision(
        conn,
        Decision(
            draft_id=draft.id,
            label=label,
            source=source,
            created_at=created,
            edit_category="style_tone" if label == "edit" else None,
        ),
    )
    return draft, decision


def _kinds(conn, draft):
    rows = conn.execute(
        "select kind, observed_at, evidence from outcomes where draft_id = %s order by kind",
        (draft.id,),
    ).fetchall()
    return {r[0]: (r[1], r[2]) for r in rows}


def test_replied_within_three_days(conn, acct):
    thread = _thread(conn, acct)
    draft, _ = _draft_decision(conn, thread)
    reply = _msg(conn, acct, thread, "inbound", T0 + timedelta(days=3))

    report = outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=4))

    got = _kinds(conn, draft)
    assert set(got) == {"replied"}
    observed, evidence = got["replied"]
    assert observed == T0 + timedelta(days=3)
    assert evidence["message_id"] == str(reply.id)
    assert evidence["days"] == pytest.approx(3.0)
    assert report.considered == 1
    assert report.inserted["replied"] == 1
    assert report.pending == 0  # they replied inside both windows


def test_inbound_invitation_subject_is_meeting_booked(conn, acct):
    thread = _thread(conn, acct)
    draft, _ = _draft_decision(conn, thread)
    raw = {"headers": [{"name": "Subject", "value": "Invitation: Intro call @ Tue"}]}
    _msg(conn, acct, thread, "inbound", T0 + timedelta(days=1), raw=raw)

    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=2))

    got = _kinds(conn, draft)
    assert set(got) == {"replied", "meeting_booked"}
    assert got["meeting_booked"][1]["via"] == "subject"


def test_text_calendar_mime_type_is_meeting_booked(conn, acct):
    thread = _thread(conn, acct)
    draft, _ = _draft_decision(conn, thread)
    raw = {"headers": [], "mime_types": ["text/plain", "text/calendar"]}
    _msg(conn, acct, thread, "inbound", T0 + timedelta(days=1), raw=raw)

    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=2))

    assert _kinds(conn, draft)["meeting_booked"][1]["via"] == "mime_type"


def test_meetings_row_with_counterpart_is_meeting_booked(conn, acct):
    thread = _thread(conn, acct)
    draft, _ = _draft_decision(conn, thread)
    _msg(conn, acct, thread, "outbound", T0 - timedelta(hours=1))
    repo.upsert_meeting(
        conn,
        Meeting(
            source_id="g-1",
            title="Intro",
            meeting_at=T0 + timedelta(days=2),
            participant_emails=["Alice@Example.test"],
        ),
    )
    repo.upsert_meeting(
        conn,
        Meeting(
            source_id="g-0",
            title="Before",
            meeting_at=T0 - timedelta(days=2),
            participant_emails=[ALICE],
        ),
    )

    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=3))

    got = _kinds(conn, draft)
    assert "replied" not in got
    observed, evidence = got["meeting_booked"]
    assert observed == T0 + timedelta(days=2)
    assert evidence["source"] == "meeting"
    assert evidence["title"] == "Intro"


def test_no_reply_7d_only_after_eight_days(conn, acct):
    thread = _thread(conn, acct)
    draft, _ = _draft_decision(conn, thread)

    report = outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=8))

    assert set(_kinds(conn, draft)) == {"no_reply_7d"}
    assert report.inserted["no_reply_7d"] == 1
    assert report.inserted["no_reply_14d"] == 0
    assert report.pending == 1


def test_both_no_reply_kinds_after_fifteen_days(conn, acct):
    thread = _thread(conn, acct)
    draft, _ = _draft_decision(conn, thread)

    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=15))

    assert set(_kinds(conn, draft)) == {"no_reply_7d", "no_reply_14d"}


def test_window_not_elapsed_emits_nothing_and_counts_pending(conn, acct):
    thread = _thread(conn, acct)
    draft, _ = _draft_decision(conn, thread)

    report = outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=3))

    assert _kinds(conn, draft) == {}
    assert report.total_inserted == 0
    assert report.pending == 2
    assert "pending" in report.as_text()


def test_reply_on_day_ten_keeps_no_reply_7d_and_adds_replied(conn, acct):
    thread = _thread(conn, acct)
    draft, _ = _draft_decision(conn, thread)

    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=8))
    _msg(conn, acct, thread, "inbound", T0 + timedelta(days=10))
    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=11))

    assert set(_kinds(conn, draft)) == {"no_reply_7d", "replied"}


def test_backfill_anchor_is_the_real_reply_not_decision_time(conn, acct):
    thread = _thread(conn, acct)
    trigger = _msg(conn, acct, thread, "inbound", T0)
    real_reply = _msg(conn, acct, thread, "outbound", T0 + timedelta(days=2))
    # The backfill decision is logged long after the real send.
    draft, _ = _draft_decision(
        conn,
        thread,
        label="edit",
        source="backfill",
        created=T0 + timedelta(days=60),
        trigger_message_id=trigger.id,
        trajectory={"reply_message_id": str(real_reply.id)},
    )
    _msg(conn, acct, thread, "inbound", T0 + timedelta(days=5))  # 3 days after real reply

    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=61))

    got = _kinds(conn, draft)
    assert set(got) == {"replied"}
    assert got["replied"][1]["days"] == pytest.approx(3.0)


def test_backfill_without_reply_id_uses_latest_real_outbound(conn, acct):
    thread = _thread(conn, acct)
    trigger = _msg(conn, acct, thread, "inbound", T0)
    _msg(conn, acct, thread, "outbound", T0 + timedelta(days=1), labels=["DRAFT"])  # draft
    _msg(conn, acct, thread, "outbound", T0 + timedelta(days=2), body="👍")  # reaction
    _msg(conn, acct, thread, "outbound", T0 + timedelta(days=1, hours=1))  # real reply
    draft, _ = _draft_decision(
        conn,
        thread,
        source="backfill",
        created=T0 + timedelta(days=60),
        trigger_message_id=trigger.id,
        trajectory={"backfill": True},
    )
    _msg(conn, acct, thread, "inbound", T0 + timedelta(days=2, hours=1))

    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=61))

    # anchor = day 1 + 1h, so the inbound is 1.0 day after it
    assert _kinds(conn, draft)["replied"][1]["days"] == pytest.approx(1.0)


def test_backfill_without_any_real_reply_is_skipped(conn, acct):
    thread = _thread(conn, acct)
    trigger = _msg(conn, acct, thread, "inbound", T0)
    _draft_decision(conn, thread, source="backfill", trigger_message_id=trigger.id)

    report = outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=60))

    assert report.no_anchor == 1
    assert report.total_inserted == 0


def test_second_run_is_idempotent(conn, acct):
    thread = _thread(conn, acct)
    draft, _ = _draft_decision(conn, thread)
    now = T0 + timedelta(days=15)

    first = outcomes.link_outcomes(conn, ME, now=now)
    second = outcomes.link_outcomes(conn, ME, now=now)

    assert first.total_inserted == 2
    assert second.total_inserted == 0
    assert second.skipped_existing == 2
    assert len(_kinds(conn, draft)) == 2


def test_ignore_and_respond_decisions_produce_nothing(conn, acct):
    for label in ("ignore", "respond"):
        thread = _thread(conn, acct)
        _draft_decision(conn, thread, label=label)

    report = outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=30))

    assert report.considered == 0
    assert conn.execute("select count(*) from outcomes").fetchone()[0] == 0


def test_dry_run_writes_nothing(conn, acct):
    thread = _thread(conn, acct)
    _draft_decision(conn, thread)

    report = outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=15), dry_run=True)

    assert report.inserted["no_reply_7d"] == 1
    assert "would insert" in report.as_text()
    assert conn.execute("select count(*) from outcomes").fetchone()[0] == 0


def test_account_filter_and_unknown_account(conn, acct):
    other = repo.upsert_account(conn, Account(email="other@example.test"))
    thread = _thread(conn, other)
    _draft_decision(conn, thread)

    assert outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=15)).considered == 0
    assert outcomes.link_outcomes(conn, None, now=T0 + timedelta(days=15)).considered == 1
    with pytest.raises(ValueError):
        outcomes.link_outcomes(conn, "nobody@example.test")


def test_scoring_summary_groups_by_label_category_and_prompt(conn, acct):
    def run(label, prompt, replied):
        thread = _thread(conn, acct)
        draft, _ = _draft_decision(conn, thread, label=label, prompt_version=prompt, model="m")
        if replied:
            _msg(conn, acct, thread, "inbound", T0 + timedelta(days=1))
        return draft

    for _ in range(3):
        run("accept", "v1", True)
    run("accept", "v1", False)
    run("edit", "v2", True)
    for _ in range(3):
        run("edit", "v2", False)
    quiet = run("accept", "v1", False)

    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=15))
    # a decision with no outcome at all stays out of the denominators
    thread = _thread(conn, acct)
    _draft_decision(
        conn, thread, label="accept", prompt_version="v1", created=T0 + timedelta(days=14)
    )
    outcomes.link_outcomes(conn, ME, now=T0 + timedelta(days=15))

    rows = scoring.decision_outcomes(conn, ME)
    assert quiet.id in {r["draft_id"] for r in rows}
    sample = next(r for r in rows if r["label"] == "edit")
    assert {"predicted_decision", "edit_category", "model", "prompt_version", "kinds"} <= set(
        sample
    )

    by_label = scoring.reply_rates(rows, "label")
    assert by_label["accept"] == (3, 5)  # 3 replied of 5 linked (the day-14 one is pending)
    assert by_label["edit"] == (1, 4)
    assert scoring.reply_rates(rows, "prompt_version") == {"v1": (3, 5), "v2": (1, 4)}
    edited_only = scoring.reply_rates([r for r in rows if r["label"] == "edit"], "edit_category")
    assert edited_only == {"style_tone": (1, 4)}

    text = scoring.outcome_summary(rows)
    assert "accept" in text and "3/5" in text and "1/4" in text
    assert "style_tone" in text and "v2" in text
    assert "no linked outcomes" in scoring.outcome_summary([])
